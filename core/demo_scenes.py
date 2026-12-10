"""Simulated site captures for the FYP-I demo (no Mac/iPhone build yet).

Each scene is a small construction site in a local east/north frame (metres,
origin at the site centre). A capture is a walk along a path; points are only
kept within LiDAR range of the walk (about 5-6 m), as on a real phone, so the
coverage has natural ragged edges and water gives few returns. The package
has exactly the iOS app's layout (manifest.json, location_fixes.csv,
mesh.ply in the ARKit y-up session frame), so it runs through the real
pipeline: unpack -> clean -> georeference -> DEM -> GeoTIFF.

All captures are labelled "(simulated)" in the device model and notes.
"""
import csv
import io
import json
import math
import zipfile
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

EARTH_R = 6378137.0
SUN = np.array([-0.50, -0.62, 0.60])  # late-morning sun from the south-west, ~37 deg high
SUN = SUN / np.linalg.norm(SUN)

# material colours (RGB) - Lahore alluvial soils and site materials
SOIL = np.array([178, 155, 120.0])
SOIL_FRESH = np.array([134, 108, 80.0])
TOPSOIL = np.array([112, 94, 70.0])
GRASS = np.array([98, 118, 66.0])
DRY_GRASS = np.array([152, 142, 96.0])
TRACK = np.array([150, 130, 102.0])
PCC = np.array([168, 166, 160.0])
CONCRETE = np.array([186, 183, 175.0])
SAND = np.array([210, 186, 140.0])
STONE = np.array([132, 130, 125.0])
BRICK = np.array([156, 78, 56.0])
WATER = np.array([84, 98, 92.0])
ROAD = np.array([84, 82, 80.0])
BACKFILL = np.array([122, 104, 82.0])
STRATA_D = np.array([0.0, 0.22, 0.42, 1.0, 1.25, 1.8, 2.05, 9.0])
STRATA_C = np.array([[104, 86, 64], [104, 86, 64], [152, 124, 92], [150, 122, 90], [176, 154, 114], [172, 150, 110],
                     [122, 106, 88], [118, 102, 86]], float)


# --------------------------------------------------------------------------- primitives

class Waves:
    """Smooth random height/colour field: a sum of plane waves (cheap fBm)."""

    def __init__(self, seed, amp, wl=(1.5, 25.0), n=14):
        rng = np.random.default_rng(seed)
        lam = np.exp(rng.uniform(math.log(wl[0]), math.log(wl[1]), n))
        ang = rng.uniform(0, 2 * math.pi, n)
        self.kx, self.ky = 2 * math.pi / lam * np.cos(ang), 2 * math.pi / lam * np.sin(ang)
        self.ph = rng.uniform(0, 2 * math.pi, n)
        a = lam ** 0.9
        self.a = amp * a / math.sqrt((a ** 2).sum() / 2)

    def __call__(self, e, n):
        out = np.zeros(np.shape(e))
        for kx, ky, ph, a in zip(self.kx, self.ky, self.ph, self.a):
            out += a * np.sin(kx * e + ky * n + ph)
        return out


def local(e, n, ce, cn, ang_deg):
    c, s = math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))
    de, dn = e - ce, n - cn
    return c * de + s * dn, -s * de + c * dn


@dataclass
class Pile:
    """Stockpile at the angle of repose with an irregular footprint."""
    ce: float
    cn: float
    a: float  # semi-axes of the footprint (m)
    b: float
    ang: float
    h: float
    colour: np.ndarray
    flat: float = 0.0  # fraction of the height cut off by a loader
    seed: int = 0

    def height(self, e, n):
        u, v = local(e, n, self.ce, self.cn, self.ang)
        th = np.arctan2(v / self.b, u / self.a)
        rng = np.random.default_rng(self.seed)
        p = rng.uniform(0, 2 * math.pi, 3)
        wob = 1 + 0.08 * np.sin(3 * th + p[0]) + 0.05 * np.sin(5 * th + p[1]) + 0.03 * np.sin(9 * th + p[2])
        r = np.hypot(u / self.a, v / self.b) / wob
        h = self.h * np.clip(1 - r, 0, None) ** 0.92
        if self.flat:
            h = np.minimum(h, self.h * (1 - self.flat))
        return h

    def volume(self, cell=0.05):
        g = np.arange(-max(self.a, self.b) * 1.3, max(self.a, self.b) * 1.3, cell)
        e, n = np.meshgrid(g + self.ce, g + self.cn)
        return float(self.height(e, n).sum() * cell * cell)

    def polygon(self, margin=1.25, k=12):
        t = np.linspace(0, 2 * math.pi, k, endpoint=False)
        u, v = self.a * margin * np.cos(t), self.b * margin * np.sin(t)
        c, s = math.cos(math.radians(self.ang)), math.sin(math.radians(self.ang))
        return np.column_stack([self.ce + c * u - s * v, self.cn + s * u + c * v])


@dataclass
class Pit:
    """Rectangular excavation with battered (sloped) sides and an access ramp."""
    ce: float
    cn: float
    length: float
    width: float
    ang: float
    depth: float
    batter: float = 0.8  # horizontal run per metre of depth
    ramp: tuple = None  # (centre v, width, length) ramp cut into the +u side

    def depth_at(self, e, n):
        u, v = local(e, n, self.ce, self.cn, self.ang)
        d = np.minimum(self.length / 2 - np.abs(u), self.width / 2 - np.abs(v))
        dep = self.depth * np.clip(d / max(self.depth * self.batter, 1e-6), 0, 1)
        if self.ramp:
            rv, rw, rl = self.ramp
            # ramp with battered sides (no vertical faces, which a walking LiDAR scan would leave as holes)
            side = np.clip(np.abs(v - rv) - rw / 2, 0, None) / max(self.batter, 0.3)
            ramp_dep = self.depth * np.clip((self.length / 2 - u) / rl, 0, 1) + side
            dep = np.where(u < self.length / 2 + 0.5, np.minimum(dep, ramp_dep), dep)
        return np.where(d > 0, dep, 0.0)

    def corners(self, margin):
        hl, hw = self.length / 2 + margin, self.width / 2 + margin
        c, s = math.cos(math.radians(self.ang)), math.sin(math.radians(self.ang))
        pts = [(hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw)]
        return np.array([[self.ce + c * u - s * v, self.cn + s * u + c * v] for u, v in pts])


@dataclass
class Box:
    """Solid object on the ground (site office container, loader, pallets, footing pads)."""
    ce: float
    cn: float
    length: float
    width: float
    height: float
    ang: float
    colour: np.ndarray
    roof: np.ndarray = None


@dataclass
class Pipe:
    """Concrete pipe lying on the ground, axis along the local u direction."""
    ce: float
    cn: float
    length: float
    radius: float
    ang: float


def seg_dist(e, n, p0, p1):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    t = np.clip(((e - p0[0]) * d[0] + (n - p0[1]) * d[1]) / (d @ d), 0, 1)
    return np.hypot(e - (p0[0] + t * d[0]), n - (p0[1] + t * d[1])), t


# --------------------------------------------------------------------------- scene

@dataclass
class Scene:
    extent: tuple  # (emin, emax, nmin, nmax)
    path: list  # walk waypoints (e, n)
    seed: int
    slope: tuple = (0.01, -0.006)
    piles: list = field(default_factory=list)
    pits: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    pipes: list = field(default_factory=list)
    trench: dict = None  # p0, p1, width, depth, dug (0-1), backfilled (0-1), windrow_h
    pads: list = field(default_factory=list)  # concrete pads on a pit floor: Box with height above floor
    pcc: tuple = None  # (pit index, fraction of floor along -u covered by blinding concrete)
    water_level: float = None
    tracks: list = field(default_factory=list)  # list of polylines (tyre tracks)
    grass: float = 0.35  # share of undisturbed ground with grass
    strips: list = field(default_factory=list)  # (p0, p1, width, colour) paved/road strips, colour only
    hollows: list = field(default_factory=list)  # Pile shapes dug out of the ground (borrow pits)
    props: list = field(default_factory=list)  # detailed objects (Prop): machines, trees, workers, barriers ...
    rocks: list = field(default_factory=list)  # (ce, cn, radius, count) clusters of loose stones / clods

    def __post_init__(self):
        self.g_long = Waves(self.seed, 0.06, (8, 40))
        self.g_short = Waves(self.seed + 1, 0.012, (0.4, 3))
        self.c_patch = Waves(self.seed + 2, 1.0, (2, 14))
        self.c_fine = Waves(self.seed + 3, 1.0, (0.3, 1.5))
        self.p_rough = Waves(self.seed + 4, 0.03, (0.3, 2.0))

    # ---- geometry
    def ground(self, e, n):
        return self.slope[0] * e + self.slope[1] * n + self.g_long(e, n) + self.g_short(e, n)

    def pile_height(self, e, n):
        h = np.zeros(np.shape(e))
        for p in self.piles:
            h = np.maximum(h, p.height(e, n))
        return h

    def track_depth(self, e, n):
        out = np.zeros(np.shape(e))
        for line in self.tracks:
            for p0, p1 in zip(line[:-1], line[1:]):
                d, _ = seg_dist(e, n, p0, p1)
                for off in (-0.9, 0.9):  # two wheel ruts either side of the centre line
                    out = np.maximum(out, 0.035 * np.clip(1 - np.abs(d - abs(off)) / 0.28, 0, 1))
        return out

    def height(self, e, n, parts=False):
        g = self.ground(e, n) - self.track_depth(e, n)
        cut = np.zeros(np.shape(e))
        for p in self.pits:
            cut = np.maximum(cut, p.depth_at(e, n))
        for h in self.hollows:
            cut = np.maximum(cut, h.height(e, n))
        tr = self.trench
        windrow = np.zeros(np.shape(e))
        if tr:
            d, t = seg_dist(e, n, tr["p0"], tr["p1"])
            dug = (t <= tr["dug"]) & (d < tr["width"] / 2 + 0.35)
            wall = np.clip((tr["width"] / 2 + 0.35 - d) / 0.35, 0, 1) ** 0.6  # steep, slightly battered walls
            tdep = np.where(dug, tr["depth"] * wall, 0.0)
            back = dug & (t <= tr.get("backfilled", 0))
            tdep = np.where(back, -0.12 * wall, tdep)  # backfill mounded slightly above ground
            cut = np.where(back, np.minimum(cut, tdep), np.maximum(cut, tdep))
            # spoil windrow on the -normal side of the trench, over the dug length (not where backfilled)
            off = np.array(tr["p1"]) - np.array(tr["p0"])
            nrm = np.array([off[1], -off[0]]) / np.linalg.norm(off)
            q0 = np.array(tr["p0"]) + nrm * 2.4
            q1 = np.array(tr["p1"]) + nrm * 2.4
            dw, tw = seg_dist(e, n, q0, q1)
            along = (tw <= tr["dug"]) & (tw >= tr.get("backfilled", 0))
            windrow = np.where(along, tr["windrow_h"] * np.clip(1 - dw / 1.6, 0, 1) ** 0.85, 0.0)
        piles = self.pile_height(e, n)
        rough = self.p_rough(e, n) * np.clip(piles, 0, 1)
        z = g - cut + piles + windrow + np.where(piles > 0, rough, 0)
        pad_h = np.zeros(np.shape(e))
        for b in self.pads:
            u, v = local(e, n, b.ce, b.cn, b.ang)
            pad_h = np.where((np.abs(u) < b.length / 2) & (np.abs(v) < b.width / 2), b.height, pad_h)
        z = z + pad_h
        if self.pcc is not None:
            pit = self.pits[self.pcc[0]]
            u, v = local(e, n, pit.ce, pit.cn, pit.ang)
            floor = pit.depth_at(e, n) >= pit.depth - 1e-6
            blind = floor & (u < -pit.length / 2 + pit.length * self.pcc[1])
            z = np.where(blind & (pad_h == 0), z + 0.08, z)
        water = np.zeros(np.shape(e), bool)
        if self.water_level is not None:
            water = z < self.water_level
            z = np.where(water, self.water_level, z)
        if parts:
            return z, dict(cut=cut, piles=piles, windrow=windrow, pad=pad_h, water=water)
        return z

    # ---- colour
    def colour(self, e, n, z, parts, rng):
        patch = self.c_patch(e, n)
        fine = self.c_fine(e, n)
        undisturbed = (parts["cut"] <= 0.02) & (parts["piles"] <= 0.02) & (parts["windrow"] <= 0.02)
        grass_amt = np.clip((patch - (1 - 2 * self.grass)) * 1.1 + 0.25 * fine, 0, 1) * undisturbed
        grass_amt = grass_amt * (rng.random(len(e)) < 0.35 + 0.65 * grass_amt)  # tufts, bare soil between
        green = np.where((patch > 0.9)[:, None], GRASS, DRY_GRASS) * (0.8 + 0.4 * rng.random((len(e), 1)))
        col = SOIL[None] * (1 - grass_amt[:, None]) + green * grass_amt[:, None]
        # excavated faces show the soil layers: dark topsoil, silty clay, sandy silt, moist clay at depth
        d = parts["cut"] + 0.07 * fine
        strata = np.column_stack([np.interp(d, STRATA_D, STRATA_C[:, k]) for k in range(3)])
        col = np.where((parts["cut"] > 0.02)[:, None], strata, col)
        speck = rng.random(len(e))
        col = col * np.where(speck < 0.025, 0.72, np.where(speck > 0.985, 1.18, 1.0))[:, None]  # pebbles, clods
        tr = self.track_depth(e, n)
        col = np.where((tr > 0.01)[:, None], TRACK, col)
        for p0, p1, width, scol in self.strips:
            d, _ = seg_dist(e, n, p0, p1)
            col = np.where((d < width / 2)[:, None], scol * (0.94 + 0.06 * fine[:, None]), col)
        if self.trench and self.trench.get("backfilled"):
            d, t = seg_dist(e, n, self.trench["p0"], self.trench["p1"])
            col = np.where(((t <= self.trench["backfilled"]) & (d < self.trench["width"] / 2 + 0.6))[:, None], BACKFILL, col)
        col = np.where((parts["windrow"] > 0.02)[:, None], SOIL_FRESH * 1.05, col)
        for p in self.piles:  # material of the highest pile at each point
            on = (p.height(e, n) > 0.01) & (p.height(e, n) >= parts["piles"] - 1e-9)
            col = np.where(on[:, None], p.colour, col)
        if self.pcc is not None:
            pit = self.pits[self.pcc[0]]
            u, _ = local(e, n, pit.ce, pit.cn, pit.ang)
            floor = pit.depth_at(e, n) >= pit.depth - 1e-6
            col = np.where((floor & (u < -pit.length / 2 + pit.length * self.pcc[1]))[:, None], PCC, col)
        col = np.where((parts["pad"] > 0)[:, None], CONCRETE, col)
        col = np.where(parts["water"][:, None], WATER, col)
        # sun shading from the surface normal
        d = 0.06
        gx = (self.height(e + d, n) - self.height(e - d, n)) / (2 * d)
        gy = (self.height(e, n + d) - self.height(e, n - d)) / (2 * d)
        nrm = np.column_stack([-gx, -gy, np.ones_like(gx)])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        shade = 0.52 + 0.55 * np.clip(nrm @ SUN, 0, 1)
        # bucket-teeth scrape marks down steep cut faces
        steep = (parts["cut"] > 0.05) & (nrm[:, 2] < 0.9)
        shade = shade * np.where(steep, 1 + 0.07 * np.sin((e * 0.71 + n * 0.71) * 2 * math.pi / 0.42), 1.0)
        shade = np.where(parts["water"], 0.9, shade)
        col = col * shade[:, None] * (1 + 0.06 * patch[:, None] + 0.05 * fine[:, None])
        return np.clip(col + rng.normal(0, 6, col.shape), 0, 255)

    # ---- solid objects
    def object_points(self, rng, density=900):
        """Points on objects, their colours, and a mask of points on solid objects (which hide the ground)."""
        pts, cols, solid = [], [], []
        for prop in self.props:
            z0 = float(self.height(np.array([prop.ce]), np.array([prop.cn]))[0])
            p, c = prop.sample(rng, density, z0)
            pts.append(p)
            cols.append(c)
            solid.append(np.full(len(p), prop.solid))
        for ce, cn, radius, count in self.rocks:
            for _ in range(count):
                a, r = rng.uniform(0, 2 * math.pi), radius * math.sqrt(rng.random())
                re, rn = ce + r * math.cos(a), cn + r * math.sin(a)
                z0 = float(self.height(np.array([re]), np.array([rn]))[0])
                size = rng.uniform(0.06, 0.22)
                tone = rng.choice([0, 1])
                base = np.array([128, 122, 112.0]) if tone else SOIL_FRESH * 1.1
                p, c = sample_ellipsoid(rng, np.array([re, rn, z0]), np.array([size, size * rng.uniform(0.7, 1.2), size * 0.6]),
                                        base, density, upper_only=True, noise=0.15)
                pts.append(p)
                cols.append(c)
                solid.append(np.zeros(len(p), bool))
        for b in self.boxes:
            z0 = float(self.height(np.array([b.ce]), np.array([b.cn]))[0])
            R = Rz(b.ang)
            if b.roof is not None:
                pattern = container_pattern
            elif np.allclose(b.colour, BRICK) or np.allclose(b.colour, BRICK * 0.92):
                pattern = brick_pattern
            else:
                pattern = None
            p, c = sample_box(rng, (b.ce, b.cn, z0 + b.height / 2), R, (b.length, b.width, b.height), b.colour, density,
                              top=b.roof, pattern=pattern)
            pts.append(p)
            cols.append(c)
            solid.append(np.ones(len(p), bool))
        for p in self.pipes:
            z0 = float(self.ground(np.array([p.ce]), np.array([p.cn]))[0])
            m = int(p.length * math.pi * p.radius * density * 1.3)
            u = rng.uniform(-p.length / 2, p.length / 2, m)
            th = rng.uniform(-0.35 * math.pi, 1.35 * math.pi, m)
            v, w = p.radius * np.cos(th), p.radius * np.sin(th) + p.radius
            c, s = math.cos(math.radians(p.ang)), math.sin(math.radians(p.ang))
            e, n = p.ce + c * u - s * v, p.cn + s * u + c * v
            nz = np.sin(th)
            shade = 0.55 + 0.45 * np.clip(0.7 * nz + 0.3 * np.cos(th), 0, 1)
            pts.append(np.column_stack([e, n, z0 + w]))
            cols.append(np.clip(PCC[None] * shade[:, None] + rng.normal(0, 5, (m, 3)), 0, 255))
            solid.append(np.ones(m, bool))
        if not pts:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, bool)
        return np.vstack(pts), np.vstack(cols), np.concatenate(solid)


# --------------------------------------------------------------------------- detailed props

def _shade(nrm, rng):
    lam = np.clip(nrm @ SUN, 0, 1)
    sky = 0.5 + 0.5 * np.clip(nrm[:, 2], -1, 1)  # surfaces facing down get less sky light
    return 0.32 + 0.22 * sky + 0.55 * lam + rng.normal(0, 0.015, len(lam))


def _finish(rng, pts, base, nrm, mult=None):
    col = np.broadcast_to(np.asarray(base, float), (len(pts), 3)).copy()
    if mult is not None:
        col *= np.asarray(mult, float).reshape(len(pts), -1)
    col *= _shade(nrm, rng)[:, None]
    return pts, np.clip(col + rng.normal(0, 4, col.shape), 0, 255)


def sample_box(rng, centre, R, size, colour, density, top=None, skip=("-z",), pattern=None):
    """Points on the faces of an oriented box. pattern(a, face) -> colour multiplier (n,) or (n,3)."""
    centre, size = np.asarray(centre, float), np.asarray(size, float)
    pts, cols = [], []
    for k, ax in enumerate("xyz"):
        for sgn in (1, -1):
            face = ("+" if sgn > 0 else "-") + ax
            if face in skip:
                continue
            i, j = [q for q in range(3) if q != k]
            m = rng.poisson(size[i] * size[j] * density)
            if m == 0:
                continue
            a = np.empty((m, 3))
            a[:, k] = sgn * size[k] / 2
            a[:, i] = rng.uniform(-size[i] / 2, size[i] / 2, m)
            a[:, j] = rng.uniform(-size[j] / 2, size[j] / 2, m)
            nrm = np.tile(R[:, k] * sgn, (m, 1))
            base = top if (face == "+z" and top is not None) else colour
            mult = pattern(a, face) if pattern else None
            p, c = _finish(rng, centre + a @ R.T, base, nrm, mult)
            pts.append(p)
            cols.append(c)
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.vstack(pts), np.vstack(cols)


def sample_cylinder(rng, p0, p1, r, colour, density, caps=True, pattern=None):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    ax = d / L
    e1 = np.cross(ax, [0, 0, 1.0] if abs(ax[2]) < 0.9 else [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    m = max(rng.poisson(2 * math.pi * r * L * density), 1)
    t, th = rng.random(m), rng.uniform(0, 2 * math.pi, m)
    radial = np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2)
    pts, nrm = p0 + np.outer(t * L, ax) + r * radial, radial
    mult = pattern(t * L, th) if pattern else None
    out = [_finish(rng, pts, colour, nrm, mult)]
    if caps:
        mc = rng.poisson(math.pi * r * r * density)
        if mc:
            rr, th = r * np.sqrt(rng.random(mc)), rng.uniform(0, 2 * math.pi, mc)
            disc = np.outer(rr * np.cos(th), e1) + np.outer(rr * np.sin(th), e2)
            out.append(_finish(rng, p1 + disc, np.asarray(colour) * 0.9, np.tile(ax, (mc, 1))))
    return np.vstack([o[0] for o in out]), np.vstack([o[1] for o in out])


def sample_ellipsoid(rng, c, radii, colour, density, noise=0.0, upper_only=False, jitter_col=0.0):
    radii = np.asarray(radii, float)
    p = (4 * math.pi * ((radii[0] * radii[1]) ** 1.6 + (radii[0] * radii[2]) ** 1.6 + (radii[1] * radii[2]) ** 1.6) / 3) ** (1 / 1.6)
    m = max(rng.poisson(p * density * (0.5 if upper_only else 1)), 1)
    u = rng.normal(size=(m, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    if upper_only:
        u[:, 2] = np.abs(u[:, 2])
    scale = 1 + noise * (rng.random(m) - 0.5) * 2
    pts = np.asarray(c, float) + u * radii * scale[:, None]
    nrm = u / radii
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    mult = 1 + jitter_col * rng.normal(size=(m, 1)) if jitter_col else None
    return _finish(rng, pts, colour, nrm, mult)


def Rz(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def Ry(a):  # positive a lifts the +x end
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


@dataclass
class Prop:
    """Object made of primitives in a local frame (u forward, v left, w up), placed on the surface."""
    ce: float
    cn: float
    yaw: float
    prims: list  # ("box", centre, R, size, colour, kw) | ("cyl", p0, p1, r, colour, kw) | ("ell", c, radii, colour, kw)
    dens: float = 1.0  # density multiplier
    solid: bool = True  # hides the ground beneath it from the scanner (machines); trees and people do not

    def sample(self, rng, density, z0):
        R0, o = Rz(self.yaw), np.array([self.ce, self.cn, z0])
        pts, cols = [], []
        for pr in self.prims:
            kind, kw = pr[0], dict(pr[-1])
            dn = density * self.dens * kw.pop("dens", 1.0)
            if kind == "box":
                _, c, R, size, colour, _ = pr
                p, col = sample_box(rng, o + R0 @ np.asarray(c, float), R0 @ R, size, np.asarray(colour, float), dn, **kw)
            elif kind == "cyl":
                _, p0, p1, r, colour, _ = pr
                p, col = sample_cylinder(rng, o + R0 @ np.asarray(p0, float), o + R0 @ np.asarray(p1, float), r,
                                         np.asarray(colour, float), dn, **kw)
            else:
                _, c, radii, colour, _ = pr
                p, col = sample_ellipsoid(rng, o + R0 @ np.asarray(c, float), radii, np.asarray(colour, float), dn, **kw)
            pts.append(p)
            cols.append(col)
        return np.vstack(pts), np.vstack(cols)


I3 = np.eye(3)
YELLOW = [224, 168, 30]
DARK = [46, 46, 48]
GLASS = [44, 58, 66]
STEEL = [150, 152, 156]
CHROME = [196, 198, 202]
TYRE = [32, 32, 33]


def _stripes(period, axis, lo=0.82):
    return lambda a, face: np.where((a[:, axis] / period) % 1 < 0.5, 1.0, lo)


def excavator(ce, cn, yaw, swing=0.0, boom=38.0, arm=-62.0, bucket=-105.0):
    """Tracked excavator (~20 t class), generic yellow livery."""
    Rs = Rz(swing)
    S = lambda v: Rs @ np.asarray(v, float)
    prims = [
        ("box", (0, 1.15, 0.42), I3, (4.3, 0.62, 0.84), DARK, {"pattern": _stripes(0.19, 0, 0.7)}),
        ("box", (0, -1.15, 0.42), I3, (4.3, 0.62, 0.84), DARK, {"pattern": _stripes(0.19, 0, 0.7)}),
        ("box", (0, 0, 0.75), I3, (2.4, 1.7, 0.5), DARK, {}),
        ("cyl", (0, 0, 1.0), (0, 0, 1.15), 0.75, DARK, {}),
        ("box", S((-0.35, 0, 1.65)), Rs, (3.2, 2.5, 0.95), YELLOW, {}),
        ("box", S((-2.05, 0, 1.6)), Rs, (0.55, 2.5, 1.05), np.array(YELLOW) * 0.9, {}),
        ("box", S((-1.05, -0.45, 2.25)), Rs, (1.7, 1.45, 0.25), YELLOW, {}),
        ("box", S((0.75, 0.72, 2.75)), Rs, (1.05, 0.95, 1.25), GLASS, {"top": YELLOW,
                                                                       "pattern": lambda a, f: np.where(np.abs(a[:, 2]) > 0.5, 2.6, 1.0)}),
        ("cyl", S((-1.3, -0.9, 2.35)), S((-1.3, -0.9, 3.0)), 0.06, DARK, {}),
    ]
    pivot = S((1.05, -0.3, 1.9))
    d1 = S((math.cos(math.radians(boom)), 0, math.sin(math.radians(boom))))
    tip1 = pivot + d1 * 5.2
    prims.append(("box", pivot + d1 * 2.6, Rs @ Ry(boom), (5.2, 0.5, 0.62), YELLOW, {}))
    prims.append(("cyl", S((1.2, -0.3, 1.25)), pivot + d1 * 2.4 - S((0, 0, 0.35)), 0.09, CHROME, {}))
    d2 = S((math.cos(math.radians(arm)), 0, math.sin(math.radians(arm))))
    tip2 = tip1 + d2 * 2.9
    prims.append(("box", tip1 + d2 * 1.45, Rs @ Ry(arm), (2.9, 0.38, 0.48), YELLOW, {}))
    prims.append(("cyl", tip1 - d1 * 1.6 + S((0, 0, 0.42)), tip1 + S((0, 0, 0.45)), 0.08, CHROME, {}))
    d3 = S((math.cos(math.radians(bucket)), 0, math.sin(math.radians(bucket))))
    prims.append(("box", tip2 + d3 * 0.45, Rs @ Ry(bucket), (0.9, 1.05, 0.75), np.array(DARK) * 1.3, {}))
    return Prop(ce, cn, yaw, prims)


def wheel_loader(ce, cn, yaw, lift=-8.0):
    wheel = lambda u, v: ("cyl", (u, v - 0.28, 0.78), (u, v + 0.28, 0.78), 0.78, TYRE, {})
    prims = [
        ("box", (-1.9, 0, 1.45), I3, (2.4, 2.0, 1.25), YELLOW, {}),
        ("box", (-0.35, 0, 1.2), I3, (1.4, 1.7, 0.8), YELLOW, {}),
        ("box", (-0.45, 0, 2.45), I3, (1.25, 1.35, 1.35), GLASS, {"top": YELLOW,
                                                                  "pattern": lambda a, f: np.where(np.abs(a[:, 2]) > 0.55, 2.6, 1.0)}),
        ("box", (1.0, 0, 1.0), I3, (1.4, 1.1, 0.6), YELLOW, {}),
        ("box", (-3.2, 0, 1.7), I3, (0.3, 2.1, 1.0), np.array(YELLOW) * 0.85, {}),
        ("cyl", (-2.6, 0.6, 2.05), (-2.6, 0.6, 2.75), 0.07, DARK, {}),
        wheel(-1.9, 1.1), wheel(-1.9, -1.1), wheel(1.15, 1.1), wheel(1.15, -1.1),
    ]
    for v in (0.62, -0.62):
        a0 = np.array([0.4, v, 1.6])
        d = np.array([math.cos(math.radians(lift)), 0, math.sin(math.radians(lift))])
        prims.append(("box", a0 + d * 1.3, Ry(lift), (2.6, 0.22, 0.42), YELLOW, {}))
    prims.append(("box", (3.2, 0, 0.7), I3, (0.95, 2.7, 0.85), np.array(DARK) * 1.4, {"skip": ("-z", "+z")}))
    prims.append(("box", (2.8, 0, 0.3), I3, (0.95, 2.7, 0.06), np.array(DARK) * 1.4, {}))
    return Prop(ce, cn, yaw, prims)


def dump_truck(ce, cn, yaw, cab=(176, 38, 34), loaded=True):
    wheel = lambda u, v: ("cyl", (u, v - 0.2, 0.52), (u, v + 0.2, 0.52), 0.52, TYRE, {})
    prims = [
        ("box", (3.05, 0, 1.85), I3, (1.7, 2.4, 1.9), cab, {"pattern": lambda a, f: np.where(
            (f in ("+x", "+y", "-y")) & (a[:, 2] > 0.15), 0.38, 1.0)}),
        ("box", (3.9, 0, 1.1), I3, (0.1, 2.3, 0.5), STEEL, {}),
        ("box", (0, 0, 0.95), I3, (6.6, 1.0, 0.35), DARK, {}),
        ("box", (-0.9, 0, 1.35), I3, (4.4, 2.4, 0.1), [92, 102, 116], {}),
        ("box", (-0.9, 1.2, 1.9), I3, (4.4, 0.08, 1.1), [92, 102, 116], {"pattern": _stripes(0.55, 0, 0.88)}),
        ("box", (-0.9, -1.2, 1.9), I3, (4.4, 0.08, 1.1), [92, 102, 116], {"pattern": _stripes(0.55, 0, 0.88)}),
        ("box", (1.3, 0, 2.0), I3, (0.08, 2.4, 1.3), [92, 102, 116], {}),
        ("box", (-3.1, 0, 1.9), I3, (0.08, 2.4, 1.1), [92, 102, 116], {}),
        wheel(2.7, 1.05), wheel(2.7, -1.05), wheel(-0.9, 1.05), wheel(-0.9, -1.05), wheel(-2.1, 1.05), wheel(-2.1, -1.05),
    ]
    if loaded:
        prims.append(("ell", (-0.9, 0, 2.2), (2.0, 1.05, 0.55), SOIL_FRESH * 1.05, {"upper_only": True, "noise": 0.1}))
    return Prop(ce, cn, yaw, prims)


def tree(ce, cn, h=7.0, r=2.6, seed=0):
    """Neem / shisham style tree: trunk, a few limbs and a lumpy canopy."""
    rng = np.random.default_rng(seed)
    lean = rng.normal(0, 0.12, 2)
    top = np.array([lean[0] * h * 0.3, lean[1] * h * 0.3, h * 0.55])
    prims = [("cyl", (0, 0, 0), top, 0.17 + 0.02 * h / 7, [96, 82, 68], {"caps": False})]
    for _ in range(3):
        a = rng.uniform(0, 2 * math.pi)
        end = top + np.array([math.cos(a) * r * 0.6, math.sin(a) * r * 0.6, h * 0.18])
        prims.append(("cyl", top - np.array([0, 0, 0.4]), end, 0.07, [90, 78, 64], {"caps": False}))
    for _ in range(rng.integers(6, 10)):
        a, rr = rng.uniform(0, 2 * math.pi), r * rng.uniform(0.1, 0.65)
        c = np.array([math.cos(a) * rr, math.sin(a) * rr, h * rng.uniform(0.68, 0.86)]) + np.array([*lean * h * 0.3, 0])
        rad = r * rng.uniform(0.45, 0.7)
        green = np.array([rng.uniform(62, 92), rng.uniform(92, 122), rng.uniform(40, 58)])
        prims.append(("ell", c, (rad, rad * rng.uniform(0.85, 1.15), rad * 0.72), green,
                      {"noise": 0.28, "jitter_col": 0.12, "dens": 0.45}))
    return Prop(ce, cn, rng.uniform(0, 360), prims, solid=False)


def worker(ce, cn, yaw, vest=(236, 118, 30), helmet=(236, 200, 40), pose=0.0):
    navy, skin = [44, 52, 72], [150, 108, 82]
    prims = [
        ("cyl", (0, 0.1, 0), (0.05 * pose, 0.1, 0.86), 0.075, navy, {}),
        ("cyl", (0, -0.1, 0), (-0.05 * pose, -0.1, 0.86), 0.075, navy, {}),
        ("box", (0, 0, 1.17), I3, (0.26, 0.42, 0.62), vest, {}),
        ("cyl", (0, 0.25, 1.45), (0.12 + 0.2 * pose, 0.28, 0.95), 0.05, vest, {}),
        ("cyl", (0, -0.25, 1.45), (0.12, -0.28, 0.95), 0.05, vest, {}),
        ("ell", (0, 0, 1.6), (0.095, 0.09, 0.115), skin, {}),
        ("ell", (0, 0, 1.68), (0.14, 0.13, 0.1), helmet, {"upper_only": True}),
    ]
    return Prop(ce, cn, yaw, prims, dens=2.5, solid=False)


def peg(ce, cn):
    return Prop(ce, cn, 0, [("cyl", (0, 0, 0), (0, 0, 0.5), 0.025, [196, 160, 110], {}),
                            ("cyl", (0, 0, 0.5), (0, 0, 0.62), 0.03, [210, 40, 40], {})], dens=6, solid=False)


def total_station(ce, cn, yaw=0.0):
    legs = [("cyl", (0.38 * math.cos(a), 0.38 * math.sin(a), 0), (0, 0, 1.35), 0.018, [196, 158, 60], {"caps": False})
            for a in np.radians([0, 120, 240])]
    return Prop(ce, cn, yaw, legs + [("box", (0, 0, 1.5), I3, (0.2, 0.18, 0.26), [222, 186, 40], {}),
                                     ("cyl", (0.02, 0, 1.56), (0.16, 0, 1.56), 0.04, DARK, {})], dens=6, solid=False)


def water_tank(ce, cn, z_on=2.6):
    return Prop(ce, cn, 0, [("cyl", (0, 0, z_on), (0, 0, z_on + 1.05), 0.55, [36, 38, 40],
                             {"pattern": lambda t, th: np.where((t / 0.2) % 1 < 0.15, 0.8, 1.0)})])


def barrier(points, closed=True, spacing=2.4, height=1.05):
    """Steel posts with red/white warning tape, along a polyline (world e/n)."""
    pts = [np.asarray(p, float) for p in points] + ([np.asarray(points[0], float)] if closed else [])
    props = []
    for a, b in zip(pts[:-1], pts[1:]):
        L = float(np.linalg.norm(b - a))
        yaw = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        k = max(1, int(round(L / spacing)))
        for i in range(k):
            pa = a + (b - a) * i / k
            seg = L / k
            band = lambda t, th: np.where((t / 0.2).astype(int) % 2 == 0, 1.0, 0.25)
            props.append(Prop(pa[0], pa[1], yaw, [
                ("cyl", (0, 0, 0), (0, 0, height), 0.022, [214, 60, 52], {"pattern": band}),
                ("box", (seg / 2, 0, height - 0.06), I3, (seg, 0.006, 0.075), [226, 222, 214],
                 {"skip": ("-z", "+z", "+x", "-x"), "pattern": lambda q, f: np.where(
                     (((q[:, 0] + 50) / 0.3).astype(int) % 2 == 0)[:, None], 1.0, np.array([[0.95, 0.3, 0.27]]))}),
            ], dens=5, solid=False))
    return props


def rebar_starters(ce, cn, yaw, n=3, spacing=0.45, h=0.9):
    off = (np.arange(n) - (n - 1) / 2) * spacing
    prims = [("cyl", (u, v, 0), (u, v, h), 0.014, [126, 74, 48], {}) for u in off for v in off]
    return Prop(ce, cn, yaw, prims, dens=8, solid=False)


def brick_pattern(a, face):
    # running-bond stacked bricks: per-brick tint, darker gaps
    u, w = a[:, 0] + 50, a[:, 2] + 50
    row = np.floor(w / 0.075)
    col = np.floor((u + (row % 2) * 0.115 + a[:, 1]) / 0.23)
    h = np.sin(row * 12.9898 + col * 78.233) * 43758.5453
    tint = 0.86 + 0.24 * (h - np.floor(h))
    gap = ((w / 0.075) % 1 < 0.12) | (((u + (row % 2) * 0.115 + a[:, 1]) / 0.23) % 1 < 0.05)
    return np.where(gap, 0.62, tint)


def container_pattern(a, face):
    mult = 1 + 0.07 * np.sin((a[:, 0] + a[:, 1]) * 2 * math.pi / 0.3)
    if face == "-y":  # front: door and two windows
        door = (a[:, 0] > -2.4) & (a[:, 0] < -1.5) & (a[:, 2] < 0.75)
        win = ((np.abs(a[:, 0] - 0.2) < 0.6) | (np.abs(a[:, 0] - 1.9) < 0.6)) & (np.abs(a[:, 2] - 0.15) < 0.4)
        mult = np.where(door, 0.42, np.where(win, 0.3, mult))
    return mult


# --------------------------------------------------------------------------- capture

def resample(waypoints, step):
    w = np.asarray(waypoints, float)
    seg = np.hypot(*np.diff(w, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.arange(0, s[-1], step)
    return np.column_stack([np.interp(t, s, w[:, 0]), np.interp(t, s, w[:, 1])]), float(s[-1])


@dataclass
class Capture:
    package: bytes
    path_length_m: float
    start: tuple  # world (e, n, z) of the AR session origin
    yaw_deg: float
    cam_session: np.ndarray  # Nx3 ARKit session coords of the camera at each fix
    fixes: list  # dicts latitude/longitude/...
    points: int


def capture(scene, site_lat, site_lon, when, title, notes, device, seed, yaw_deg, density=780, lidar_range=5.6,
            max_points=None):
    rng = np.random.default_rng(seed)
    walk, length = resample(scene.path, 0.25)
    # candidate surface samples over the site
    emin, emax, nmin, nmax = scene.extent
    m = int((emax - emin) * (nmax - nmin) * density * 1.15)
    e, n = rng.uniform(emin, emax, m), rng.uniform(nmin, nmax, m)
    dist, _ = cKDTree(walk).query(np.column_stack([e, n]), workers=-1)
    keep = rng.random(m) < np.clip((lidar_range - dist) / 1.8, 0, 1)
    e, n = e[keep], n[keep]
    z, parts = scene.height(e, n, parts=True)
    water_drop = parts["water"] & (rng.random(len(e)) > 0.12)  # LiDAR gets few returns from water
    e, n, z = e[~water_drop], n[~water_drop], z[~water_drop]
    parts = {k: v[~water_drop] for k, v in parts.items()}
    rgb = scene.colour(e, n, z, parts, rng)
    xyz = np.column_stack([e, n, z + rng.normal(0, 0.006, len(z))])

    opts, ocol, osolid = scene.object_points(rng, density * 1.15)
    if osolid.any():  # the scanner cannot see the ground beneath machines, containers, pipes
        cell = 0.12
        sp = opts[osolid]
        key = lambda x, y: (np.floor(x / cell).astype(np.int64) * 1000003 + np.floor(y / cell).astype(np.int64))
        ks = key(sp[:, 0], sp[:, 1])
        order = np.argsort(ks)
        uk, first = np.unique(ks[order], return_index=True)
        zmax = np.maximum.reduceat(sp[order, 2], first)
        kg = key(xyz[:, 0], xyz[:, 1])
        pos = np.clip(np.searchsorted(uk, kg), 0, len(uk) - 1)
        hidden = (uk[pos] == kg) & (zmax[pos] > xyz[:, 2] + 0.25)
        xyz, rgb = xyz[~hidden], rgb[~hidden]
    n_ground = len(xyz)
    if len(opts):
        od, _ = cKDTree(walk).query(opts[:, :2], workers=-1)
        ok = rng.random(len(opts)) < np.clip((lidar_range + 2 - od) / 2.0, 0, 1)
        xyz, rgb = np.vstack([xyz, opts[ok]]), np.vstack([rgb, ocol[ok]])

    xyz, rgb = xyz.copy(), rgb * light(scene, xyz, n_ground, rng)[:, None]

    if max_points and len(xyz) > max_points:
        pick = rng.choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[pick], rgb[pick]
    # flying-pixel outliers, as on real phone LiDAR
    k = max(1, len(xyz) // 600)
    idx = rng.choice(len(xyz), k, replace=False)
    xyz[idx, 2] += rng.uniform(0.25, 1.8, k)

    # camera path: one fix per ~1 m of walking, phone 1.4 m above the ground
    fixes_en, _ = resample(scene.path, 1.0)
    cz = scene.height(fixes_en[:, 0], fixes_en[:, 1]) + 1.4
    start = (float(fixes_en[0, 0]), float(fixes_en[0, 1]), float(cz[0]))
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)

    def to_session(p):
        de, dn = p[:, 0] - start[0], p[:, 1] - start[1]
        se, sn = c * de + s * dn, -s * de + c * dn
        return np.column_stack([se, p[:, 2] - start[2], -sn])  # ARKit: x right, y up, z back

    cam = to_session(np.column_stack([fixes_en, cz]))
    # phone GPS: slowly drifting error (AR(1)), 1-2.5 m
    nf = len(fixes_en)
    drift = np.zeros((nf, 2))
    sigma = rng.uniform(1.1, 1.9)
    drift[0] = rng.normal(0, sigma, 2)
    for i in range(1, nf):
        drift[i] = 0.92 * drift[i - 1] + rng.normal(0, sigma * math.sqrt(1 - 0.92 ** 2), 2)
    ge, gn = fixes_en[:, 0] + drift[:, 0], fixes_en[:, 1] + drift[:, 1]
    lat = site_lat + np.degrees(gn / EARTH_R)
    lon = site_lon + np.degrees(ge / (EARTH_R * math.cos(math.radians(site_lat))))
    acc = np.clip(rng.normal(4.2, 0.9, nf), 2.8, 8.5)
    alt = 212.0 + cz + rng.normal(0, 1.8, nf)

    fixes, buf = [], io.StringIO()
    w = csv.writer(buf)
    w.writerow(["timestamp", "latitude", "longitude", "altitude", "horizontal_accuracy", "cam_x", "cam_y", "cam_z"])
    t = 0.0
    for i in range(nf):
        if i:
            t += 1.0 / rng.uniform(0.7, 1.0)  # walking ~0.85 m/s
        ts = (when + __import__("datetime").timedelta(seconds=t)).isoformat()
        w.writerow([ts, f"{lat[i]:.8f}", f"{lon[i]:.8f}", f"{alt[i]:.2f}", f"{acc[i]:.2f}",
                    f"{cam[i, 0]:.3f}", f"{cam[i, 1]:.3f}", f"{cam[i, 2]:.3f}"])
        fixes.append({"latitude": float(lat[i]), "longitude": float(lon[i]), "altitude": float(alt[i]),
                      "horizontal_accuracy": float(acc[i]), "recorded_at": ts})

    ply = write_ply(to_session(xyz), np.clip(rgb, 0, 255).astype(np.uint8))
    manifest = {
        "format": "terraforge-session/1", "title": title, "notes": notes, "captured_at": when.isoformat(),
        "device_model": device, "up_axis": "y", "scan_file": "mesh.ply", "path_length_m": round(length, 1),
        "gps_fixes": nf, "photos": 0, "duration_s": round(t, 1),
    }
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        zf.writestr("location_fixes.csv", buf.getvalue())
        zf.writestr("mesh.ply", ply)
    return Capture(zbuf.getvalue(), length, start, yaw_deg, cam, fixes, len(xyz))


def light(scene, xyz, n_ground, rng, cell=0.12):
    """Baked lighting: cast shadows from the sun over a height raster (terrain + objects) and ambient occlusion."""
    emin, emax, nmin, nmax = scene.extent
    pad = 3.0
    nx, ny = int((emax - emin + 2 * pad) / cell) + 1, int((nmax - nmin + 2 * pad) / cell) + 1
    ge, gn = np.meshgrid(emin - pad + cell * np.arange(nx), nmin - pad + cell * np.arange(ny))
    H = scene.height(ge.ravel(), gn.ravel()).reshape(ny, nx)
    ix = np.clip(((xyz[:, 0] - emin + pad) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((xyz[:, 1] - nmin + pad) / cell).astype(int), 0, ny - 1)
    obj = np.arange(len(xyz)) >= n_ground
    np.maximum.at(H, (iy[obj], ix[obj]), xyz[obj, 2])

    # march towards the sun; small per-point jitter of the sun direction gives soft shadow edges
    az = math.atan2(SUN[1], SUN[0]) + rng.normal(0, 0.025, len(xyz))
    hz = math.hypot(SUN[0], SUN[1])
    de, dn, dz = np.cos(az) * hz, np.sin(az) * hz, SUN[2]
    lit = np.ones(len(xyz), bool)
    start = np.where(obj, 0.25, 0.1)
    for st in np.concatenate([np.arange(0.0, 3.0, 0.12), np.arange(3.0, 14.0, 0.3)]):
        t = start + st
        jx = ((xyz[:, 0] + de * t - emin + pad) / cell).astype(int)
        jy = ((xyz[:, 1] + dn * t - nmin + pad) / cell).astype(int)
        inside = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
        hit = inside & (H[np.clip(jy, 0, ny - 1), np.clip(jx, 0, nx - 1)] > xyz[:, 2] + dz * t + 0.04)
        lit &= ~hit
    shadow = np.where(lit, 1.0, 0.6)

    # ambient occlusion: points lower than their surroundings (pit corners, next to walls and machines) get less sky
    mean = uniform_filter(H, size=int(1.4 / cell))
    lower = np.clip((mean[iy, ix] - xyz[:, 2]) / 0.8, 0, 1)
    ao = 1 - 0.28 * lower
    return shadow * np.where(obj, 1 - 0.12 * lower, ao)


def write_ply(xyz, rgb):
    header = (
        "ply\nformat binary_little_endian 1.0\ncomment TerraForge capture (ARKit world frame, y-up)\n"
        f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    ).encode()
    rec = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz.T
    rec["r"], rec["g"], rec["b"] = rgb.T
    return header + rec.tobytes()
