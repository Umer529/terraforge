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
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
from PIL import Image

# Photo-scanned CC0 textures from Poly Haven (https://polyhaven.com, public domain), downsized to
# ~8 mm/pixel. They give surfaces the colour detail of real camera images instead of flat colours.
TEX_DIR = Path(__file__).resolve().parent / "demo_assets" / "textures"
_TEX = {}


def _texture(name):
    if name not in _TEX:
        img = np.asarray(Image.open(TEX_DIR / f"{name}.jpg").convert("RGB"), np.float32)
        size = json.loads((TEX_DIR / "textures.json").read_text())[name]["size_m"]
        _TEX[name] = (img, size, img.reshape(-1, 3).mean(0))
    return _TEX[name]


def tex(name, u, v, scale=1.0):
    """Photo colour of a texture at surface coordinates (u, v) in metres, tiled at its real-world size."""
    img, size, _ = _texture(name)
    h, w = img.shape[:2]
    x = (np.floor(np.asarray(u) / (size * scale) * w) % w).astype(np.int64)
    y = (np.floor(np.asarray(v) / (size * scale) * h) % h).astype(np.int64)
    return img[y, x]


def tex_mix(name, u, v, blend):
    """Two differently rotated/scaled lookups blended by a noise field, so tiling does not repeat visibly."""
    a = tex(name, u, v)
    b = tex(name, 0.71 * u - 0.70 * v + 13.1, 0.70 * u + 0.71 * v + 7.3, 1.7)
    w = np.clip(np.asarray(blend), 0, 1)[:, None]
    return a * (1 - w) + b * w


def tex_detail(name, u, v, blend=None):
    """Texture divided by its mean colour: multiplies a base colour with real surface detail."""
    t = tex_mix(name, u, v, blend) if blend is not None else tex(name, u, v)
    return t / _texture(name)[2]


PILE_TEXTURES = {"sand": "sand_01", "stone": "gravel_stones", "brick": "brick_gravel", "topsoil": "brown_mud_02"}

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
    texture: str = None  # Poly Haven texture used as the photo colour; None = soil detail on `colour`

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
        blend = 0.5 + 0.5 * self.c_patch(e * 1.7 + 40, n * 1.7 - 25)
        undisturbed = (parts["cut"] <= 0.02) & (parts["piles"] <= 0.02) & (parts["windrow"] <= 0.02)

        # undisturbed ground: dusty alluvial soil with stones, darker dry-mud patches, dry and green grass
        soil = tex_mix("dry_ground_rocks", e, n, blend) * np.array([0.92, 0.95, 1.02])
        soil = soil * (1 - 0.35 * np.clip(patch, 0, 1)[:, None]) + tex_mix("brown_mud_dry", e, n, blend) * 0.35 * np.clip(patch, 0, 1)[:, None]
        grass_amt = np.clip((patch - (1 - 2 * self.grass)) * 1.1 + 0.25 * fine, 0, 1) * undisturbed
        green = np.where((patch > 0.85)[:, None], tex_mix("leafy_grass", e, n, blend), tex_mix("grass_path_2", e, n, blend))
        col = soil * (1 - grass_amt[:, None]) + green * grass_amt[:, None]

        # excavated faces: soil layers (dark topsoil, silty clay, sandy silt, moist clay) with real soil detail
        d = parts["cut"] + 0.07 * fine
        strata = np.column_stack([np.interp(d, STRATA_D, STRATA_C[:, k]) for k in range(3)])
        cut_tex = np.where((parts["cut"] > 1.0)[:, None], tex_detail("dry_mud_field_001", e, n, blend),
                           tex_detail("brown_mud_dry", e, n, blend))
        col = np.where((parts["cut"] > 0.02)[:, None], strata * cut_tex, col)

        tr = self.track_depth(e, n)
        col = np.where((tr > 0.01)[:, None], TRACK * tex_detail("gravel_road", e, n, blend), col)
        for p0, p1, width, scol in self.strips:
            dd, _ = seg_dist(e, n, p0, p1)
            col = np.where((dd < width / 2)[:, None], scol * tex_detail("gravel_road", e, n, blend) * 1.1, col)
        if self.trench and self.trench.get("backfilled"):
            dd, t = seg_dist(e, n, self.trench["p0"], self.trench["p1"])
            col = np.where(((t <= self.trench["backfilled"]) & (dd < self.trench["width"] / 2 + 0.6))[:, None],
                           BACKFILL * tex_detail("brown_mud_02", e, n, blend), col)
        col = np.where((parts["windrow"] > 0.02)[:, None], SOIL_FRESH * 1.08 * tex_detail("brown_mud_dry", e, n, blend), col)
        for p in self.piles:  # material of the highest pile at each point
            on = (p.height(e, n) > 0.01) & (p.height(e, n) >= parts["piles"] - 1e-9)
            if not on.any():
                continue
            if p.texture:
                pc = tex_mix(p.texture, e, n, blend)
            else:
                pc = p.colour * tex_detail("dry_ground_rocks", e, n, blend)
            col = np.where(on[:, None], pc, col)
        if self.pcc is not None:
            pit = self.pits[self.pcc[0]]
            u, _ = local(e, n, pit.ce, pit.cn, pit.ang)
            floor = pit.depth_at(e, n) >= pit.depth - 1e-6
            col = np.where((floor & (u < -pit.length / 2 + pit.length * self.pcc[1]))[:, None],
                           tex_mix("concrete_floor_01", e, n, blend), col)
        col = np.where((parts["pad"] > 0)[:, None], tex("dirty_concrete", e, n) * 1.05, col)
        col = np.where(parts["water"][:, None], WATER * (0.95 + 0.1 * fine[:, None]), col)

        # sun shading from the surface normal
        d = 0.06
        gx = (self.height(e + d, n) - self.height(e - d, n)) / (2 * d)
        gy = (self.height(e, n + d) - self.height(e, n - d)) / (2 * d)
        nrm = np.column_stack([-gx, -gy, np.ones_like(gx)])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        shade = 0.55 + 0.5 * np.clip(nrm @ SUN, 0, 1)
        shade = np.where(parts["water"], 0.9, shade)
        return np.clip(col * shade[:, None] + rng.normal(0, 3, col.shape), 0, 255)

    # ---- solid objects
    def object_points(self, rng, density=900):
        """Points on objects, their colours, and a mask of points on solid objects (which hide the ground)."""
        pts, cols, solid, nrms, both = [], [], [], [], []
        for prop in self.props:
            z0 = float(self.height(np.array([prop.ce]), np.array([prop.cn]))[0])
            p, c, nm, ts = prop.sample(rng, density, z0)
            pts.append(p)
            cols.append(c)
            nrms.append(nm)
            both.append(ts)
            solid.append(np.full(len(p), prop.solid))
        for ce, cn, radius, count in self.rocks:
            for _ in range(count):
                a, r = rng.uniform(0, 2 * math.pi), radius * math.sqrt(rng.random())
                re, rn = ce + r * math.cos(a), cn + r * math.sin(a)
                z0 = float(self.height(np.array([re]), np.array([rn]))[0])
                size = rng.uniform(0.06, 0.22)
                tone = rng.choice([0, 1])
                base = np.array([128, 122, 112.0]) if tone else SOIL_FRESH * 1.1
                p, c, nm = sample_ellipsoid(rng, np.array([re, rn, z0]), np.array([size, size * rng.uniform(0.7, 1.2), size * 0.6]),
                                            base, density, upper_only=True, noise=0.15, texture=("dry_ground_rocks", 0.8))
                pts.append(p)
                cols.append(c)
                nrms.append(nm)
                both.append(np.zeros(len(p), bool))
                solid.append(np.zeros(len(p), bool))
        for b in self.boxes:
            z0 = float(self.height(np.array([b.ce]), np.array([b.cn]))[0])
            R = Rz(b.ang)
            texture = top_texture = None
            if b.roof is not None:  # site office cabin: corrugated painted steel, door and windows
                pattern, texture, top_texture = container_pattern, ("painted_metal_shutter", 0.9), ("rusty_painted_metal", 0.5)
            elif np.allclose(b.colour, BRICK) or np.allclose(b.colour, BRICK * 0.92):
                pattern, texture = None, ("red_bricks_02", "photo")
            else:
                pattern, texture = None, ("dirty_concrete", 0.6)
            p, c, nm = sample_box(rng, (b.ce, b.cn, z0 + b.height / 2), R, (b.length, b.width, b.height), b.colour, density,
                                  top=b.roof, pattern=pattern, texture=texture, top_texture=top_texture)
            pts.append(p)
            cols.append(c)
            nrms.append(nm)
            both.append(np.zeros(len(p), bool))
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
            detail = tex("concrete", u, th * p.radius).mean(1) / _texture("concrete")[2].mean()
            cols.append(np.clip(PCC[None] * (shade * (0.4 + 0.6 * detail))[:, None] + rng.normal(0, 3, (m, 3)), 0, 255))
            nrms.append(np.column_stack([-s * np.cos(th), c * np.cos(th), np.sin(th)]))
            both.append(np.ones(m, bool))  # pipes are open: the inside is visible too
            solid.append(np.ones(m, bool))
        if not pts:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, bool), np.zeros((0, 3)), np.zeros(0, bool)
        return np.vstack(pts), np.vstack(cols), np.concatenate(solid), np.vstack(nrms), np.concatenate(both)


# --------------------------------------------------------------------------- detailed props

def _shade(nrm, rng):
    lam = np.clip(nrm @ SUN, 0, 1)
    sky = 0.5 + 0.5 * np.clip(nrm[:, 2], -1, 1)  # surfaces facing down get less sky light
    return 0.32 + 0.22 * sky + 0.55 * lam + rng.normal(0, 0.015, len(lam))


def _finish(rng, pts, base, nrm, mult=None, tex_uv=None, texture=None):
    """texture = (name, strength): strength "photo" uses the photo colour itself, a number blends in its detail."""
    col = np.broadcast_to(np.asarray(base, float), (len(pts), 3)).copy()
    if mult is not None:
        col *= np.asarray(mult, float).reshape(len(pts), -1)
    if texture is not None:
        name, strength = texture[:2]
        t = tex(name, tex_uv[0], tex_uv[1]) * (texture[2] if len(texture) > 2 else 1.0)
        if strength == "photo":
            col = t * (col / np.asarray(base, float).clip(1)) if mult is not None else t.copy()
        else:
            lum = t.mean(1, keepdims=True) / _texture(name)[2].mean()
            col *= 1 + strength * (lum - 1)
    col *= _shade(nrm, rng)[:, None]
    return pts, np.clip(col + rng.normal(0, 4, col.shape), 0, 255), nrm


def sample_box(rng, centre, R, size, colour, density, top=None, skip=("-z",), pattern=None, texture=None, top_texture=None):
    """Points on the faces of an oriented box. pattern(a, face) -> colour multiplier (n,) or (n,3)."""
    centre, size = np.asarray(centre, float), np.asarray(size, float)
    pts, cols, nrms = [], [], []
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
            tx = top_texture if (face == "+z" and top_texture is not None) else texture
            p, c, nm = _finish(rng, centre + a @ R.T, base, nrm, mult, (a[:, i] + 7.3 * k, a[:, j] + 3.1 * sgn), tx)
            pts.append(p)
            cols.append(c)
            nrms.append(nm)
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))
    return np.vstack(pts), np.vstack(cols), np.vstack(nrms)


def sample_cylinder(rng, p0, p1, r, colour, density, caps=True, pattern=None, texture=None):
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
    out = [_finish(rng, pts, colour, nrm, mult, (th * r, t * L), texture)]
    if caps:
        mc = rng.poisson(math.pi * r * r * density)
        if mc:
            rr, th = r * np.sqrt(rng.random(mc)), rng.uniform(0, 2 * math.pi, mc)
            disc = np.outer(rr * np.cos(th), e1) + np.outer(rr * np.sin(th), e2)
            out.append(_finish(rng, p1 + disc, np.asarray(colour) * 0.9, np.tile(ax, (mc, 1))))
    return np.vstack([o[0] for o in out]), np.vstack([o[1] for o in out]), np.vstack([o[2] for o in out])


def sample_ellipsoid(rng, c, radii, colour, density, noise=0.0, upper_only=False, jitter_col=0.0, texture=None):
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
    return _finish(rng, pts, colour, nrm, mult, (pts[:, 0] + pts[:, 2] * 0.7, pts[:, 1] - pts[:, 2] * 0.7), texture)


def _shade_like(cols):
    """Rough shading factor of already-lit colours, so mud blended in keeps the light and shadow."""
    lum = cols.mean(1, keepdims=True)
    return np.clip(lum / max(float(np.median(lum)), 1.0), 0.4, 1.4)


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
    mud: float = 0.0  # height (m) of dried mud splashed up from the ground (machines, trucks)
    grime: bool = False  # weathered paint texture on every part without its own texture
    two_sided: bool = False  # thin or porous (tape, foliage): seen from both sides by the scanner
    dz: float = 0.0  # height above the ground (people on a slab, roof)

    def sample(self, rng, density, z0):
        z0 = z0 + self.dz
        R0, o = Rz(self.yaw), np.array([self.ce, self.cn, z0])
        pts, cols, nrms = [], [], []
        for pr in self.prims:
            kind, kw = pr[0], dict(pr[-1])
            dn = density * self.dens * kw.pop("dens", 1.0)
            if self.grime and "texture" not in kw:
                kw["texture"] = GRIME
            if kind == "box":
                _, c, R, size, colour, _ = pr
                p, col, nm = sample_box(rng, o + R0 @ np.asarray(c, float), R0 @ R, size, np.asarray(colour, float), dn, **kw)
            elif kind == "cyl":
                _, p0, p1, r, colour, _ = pr
                p, col, nm = sample_cylinder(rng, o + R0 @ np.asarray(p0, float), o + R0 @ np.asarray(p1, float), r,
                                         np.asarray(colour, float), dn, **kw)
            else:
                _, c, radii, colour, _ = pr
                p, col, nm = sample_ellipsoid(rng, o + R0 @ np.asarray(c, float), radii, np.asarray(colour, float), dn, **kw)
            pts.append(p)
            cols.append(col)
            nrms.append(nm)
        pts, cols, nrms = np.vstack(pts), np.vstack(cols), np.vstack(nrms)
        if self.mud:
            w = np.clip(1 - (pts[:, 2] - z0) / self.mud, 0, 1) ** 1.4
            w = w * (0.55 + 0.45 * rng.random(len(w)))
            dust = SOIL * 0.82 * tex_detail("brown_mud_dry", pts[:, 0] + pts[:, 2], pts[:, 1] - pts[:, 2])
            cols = cols * (1 - w[:, None]) + dust * w[:, None] * _shade_like(cols)
        return pts, cols, nrms, np.full(len(pts), self.two_sided)


MODEL_DIR = Path(__file__).resolve().parent / "demo_assets" / "models"
_MODELS = {}


@dataclass
class ModelProp:
    """A photo-textured CC0 model (tree, barrier, cement bags ...) as pre-sampled coloured points."""
    name: str
    ce: float
    cn: float
    yaw: float = 0.0
    scale: float = 1.0
    solid: bool = False
    keep: float = 0.85  # share of the model's surface the phone captures
    dz: float = 0.0  # height above the ground (stacked items)

    def sample(self, rng, density, z0):
        if self.name not in _MODELS:
            d = np.load(MODEL_DIR / f"{self.name}.npz")
            _MODELS[self.name] = (d["xyz"].astype(np.float64), d["rgb"].astype(np.float64),
                                  d["nrm"].astype(np.float64) / 127.0, d["two_sided"])
        xyz, rgb, nrm, both = _MODELS[self.name]
        frac = min(1.0, density / 900.0) * self.keep * min(1.0, self.scale ** 2)
        pick = rng.random(len(xyz)) < frac
        R = Rz(self.yaw)
        p = (xyz[pick] * self.scale) @ R.T + np.array([self.ce, self.cn, z0 + self.dz])
        nm = nrm[pick] @ R.T
        nm /= np.linalg.norm(nm, axis=1, keepdims=True).clip(1e-6)
        ts = both[pick]
        lit = np.where(ts, np.abs(nm @ SUN), np.clip(nm @ SUN, 0, 1))
        sky = 0.5 + 0.5 * np.where(ts, np.abs(nm[:, 2]), nm[:, 2])
        shade = 0.34 + 0.22 * sky + 0.5 * lit
        col = np.clip(rgb[pick] * shade[:, None] * 1.08 + rng.normal(0, 3, (len(p), 3)), 0, 255)
        p = p + rng.normal(0, 0.006, p.shape)
        return p, col, nm, ts


def _model_height(name):
    return json.loads((MODEL_DIR / "models.json").read_text())[name]["size_m"][2]


def model_tree(ce, cn, h=7.0, r=None, seed=0):
    """Real tree model (jacaranda / broadleaf), scaled to height h."""
    name = ["jacaranda_tree", "island_tree_01", "island_tree_02"][seed % 3]
    return ModelProp(name, ce, cn, yaw=(seed * 67) % 360, scale=h / _model_height(name), keep=0.7)


def cement_stack(ce, cn, yaw, rows=3, cols=4, layers=5):
    """Stacked 50 kg cement bags."""
    R = Rz(yaw)
    out = []
    for k in range(layers):
        for i in range(rows):
            for j in range(cols):
                off = R @ np.array([(i - (rows - 1) / 2) * 0.72, (j - (cols - 1) / 2) * 0.47, 0])
                out.append(ModelProp("cement_bag", ce + off[0], cn + off[1], yaw + 90 + (k % 2) * 2, keep=0.8, dz=0.17 * k))
    return out


def barrier_line(p0, p1, name="concrete_road_barrier"):
    """Row of precast concrete jersey barriers between two points."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    yaw = math.degrees(math.atan2(*(p1 - p0)[::-1]))
    n = max(1, int(L / 1.6))
    return [ModelProp(name, *(p0 + (p1 - p0) * (k + 0.5) / n), yaw=yaw + (k % 2) * 1.5, keep=0.8, solid=True) for k in range(n)]


I3 = np.eye(3)
YELLOW = [206, 160, 44]  # weathered construction-machine yellow
GRIME = ("rusty_painted_metal", 0.55)  # streaks, chips and dirt on painted steel
DARK = [46, 46, 48]
GLASS = [44, 58, 66]
STEEL = [150, 152, 156]
CHROME = [196, 198, 202]
TYRE = [32, 32, 33]


def _stripes(period, axis, lo=0.82):
    return lambda a, face: np.where((a[:, axis] / period) % 1 < 0.5, 1.0, lo)



def _cab_pattern(size):
    hx, hy, hz = np.asarray(size) / 2

    def pat(a, face):
        if face in ("+z", "-z"):
            return np.ones((len(a), 3))
        i = 1 if face in ("+x", "-x") else 0
        edge = (np.abs(a[:, i]) > (hy if i else hx) - 0.07) | (a[:, 2] > hz - 0.08) | (a[:, 2] < -hz + 0.35)
        refl = 1 + 0.9 * np.clip((a[:, 2] + 0.2 * a[:, i]) / hz, 0, 1)
        glass = np.column_stack([0.25 * refl, 0.3 * refl, 0.34 * refl])
        return np.where(edge[:, None], 1.0, glass)
    return pat


def _wheel(u, v, r, width, out_sign, rim=(150, 150, 146)):
    """Tyre with tread, plus the steel rim visible on the outside."""
    tread = lambda t, th: np.where((th * r / 0.11) % 1 < 0.45, 0.75, 1.0)
    return [("cyl", (u, v - width / 2, r), (u, v + width / 2, r), r, TYRE, {"pattern": tread, "texture": None}),
            ("cyl", (u, v + out_sign * width / 2, r), (u, v + out_sign * (width / 2 + 0.015), r), r * 0.58, rim, {})]


def excavator(ce, cn, yaw, swing=0.0, boom=38.0, arm=-62.0, bucket=-105.0):
    """Tracked hydraulic excavator (~20 t class), generic yellow livery, weathered."""
    Rs = Rz(swing)
    S = lambda v: Rs @ np.asarray(v, float)
    grouser = _stripes(0.17, 0, 0.62)
    shoes = lambda t, th: np.where((th * 0.43 / 0.17) % 1 < 0.5, 1.0, 0.62)
    prims = []
    for side in (1, -1):
        v = 1.12 * side
        prims += [("box", (0, v, 0.45), I3, (3.5, 0.6, 0.62), DARK, {"pattern": grouser, "texture": ("rusty_painted_metal", 0.3)}),
                  ("cyl", (1.78, v - 0.3, 0.42), (1.78, v + 0.3, 0.42), 0.42, DARK, {"pattern": shoes}),
                  ("cyl", (-1.78, v - 0.3, 0.44), (-1.78, v + 0.3, 0.44), 0.44, DARK, {"pattern": shoes}),
                  ("box", (0, v + 0.31 * side, 0.45), I3, (3.0, 0.04, 0.32), np.array(DARK) * 1.35, {})]
        for k in range(5):
            prims.append(("cyl", (-1.2 + 0.6 * k, v + 0.31 * side, 0.2), (-1.2 + 0.6 * k, v + 0.34 * side, 0.2), 0.1, [70, 70, 70], {}))
    prims += [("box", (0, 0, 0.62), I3, (2.4, 1.6, 0.42), DARK, {}),
              ("cyl", (0, 0, 0.85), (0, 0, 1.0), 0.8, DARK, {})]
    # upper structure
    prims += [
        ("box", S((-0.2, 0, 1.13)), Rs, (3.1, 2.5, 0.26), YELLOW, {}),
        ("box", S((-1.05, 0, 1.68)), Rs, (1.5, 2.5, 0.85), YELLOW, {"top_texture": ("painted_metal_shutter", 0.6)}),
        ("box", S((-1.95, 0, 1.6)), Rs, (0.45, 2.5, 1.0), np.array(YELLOW) * 0.92, {}),
        ("cyl", S((-2.15, -1.25, 1.62)), S((-2.15, 1.25, 1.62)), 0.47, np.array(YELLOW) * 0.92, {}),
        ("box", S((0.55, -0.78, 1.62)), Rs, (1.35, 0.92, 0.72), YELLOW, {}),
        ("cyl", S((-0.6, -0.75, 2.1)), S((-0.6, -0.75, 2.75)), 0.065, [40, 40, 40], {}),
    ]
    cab_size = (1.05, 0.98, 1.55)
    prims += [("box", S((0.55, 0.72, 2.05)), Rs, cab_size, YELLOW, {"pattern": _cab_pattern(cab_size), "top": YELLOW}),
              ("box", S((0.55, 0.72, 2.86)), Rs, (1.12, 1.04, 0.07), YELLOW, {})]
    for u in (-1.75, -0.3):  # handrail posts and rail on the engine hood
        prims.append(("cyl", S((u, -1.15, 2.1)), S((u, -1.15, 2.5)), 0.022, YELLOW, {}))
    prims.append(("cyl", S((-1.75, -1.15, 2.5)), S((-0.3, -1.15, 2.5)), 0.022, YELLOW, {}))
    # boom (bent, tapered), arm, bucket and hydraulic cylinders
    pivot = S((1.0, -0.2, 1.45))
    a1, a2 = boom + 18, boom - 22
    d1 = S((math.cos(math.radians(a1)), 0, math.sin(math.radians(a1))))
    knee = pivot + d1 * 2.9
    d2 = S((math.cos(math.radians(a2)), 0, math.sin(math.radians(a2))))
    tip1 = knee + d2 * 2.7
    prims += [("box", pivot + d1 * 1.45, Rs @ Ry(a1), (2.95, 0.55, 0.72), YELLOW, {}),
              ("box", knee + d2 * 1.35, Rs @ Ry(a2), (2.8, 0.5, 0.58), YELLOW, {})]
    for off in (0.36, -0.36):
        base = S((1.25, -0.2 + off, 1.25))
        prims.append(("cyl", base, pivot + d1 * 2.0 + S((0, off, -0.25)), 0.08, CHROME, {}))
        prims.append(("cyl", base, base + (pivot + d1 * 2.0 - base) * 0.45, 0.11, YELLOW, {}))
    d3 = S((math.cos(math.radians(arm)), 0, math.sin(math.radians(arm))))
    tip2 = tip1 + d3 * 2.9
    prims += [("box", tip1 + d3 * 1.45, Rs @ Ry(arm), (3.0, 0.42, 0.5), YELLOW, {}),
              ("cyl", knee + S((0, 0, 0.42)), tip1 + S((0, 0, 0.45)), 0.075, CHROME, {}),
              ("cyl", knee + S((0, 0, 0.42)), knee + (tip1 - knee) * 0.5 + S((0, 0, 0.44)), 0.1, YELLOW, {})]
    d4 = S((math.cos(math.radians(bucket)), 0, math.sin(math.radians(bucket))))
    bc = tip2 + d4 * 0.5
    prims += [("box", bc, Rs @ Ry(bucket), (0.95, 1.1, 0.55), np.array(DARK) * 1.6, {"texture": ("rusty_painted_metal", 0.7)}),
              ("cyl", bc - S((0, 0.55, 0)) - d4 * 0.25, bc + S((0, 0.55, 0)) - d4 * 0.25, 0.3, np.array(DARK) * 1.6, {"texture": ("rusty_painted_metal", 0.7)})]
    for k in range(5):
        prims.append(("box", tip2 + d4 * 1.0 + S((0, -0.44 + 0.22 * k, 0)), Rs @ Ry(bucket), (0.16, 0.07, 0.05), [90, 88, 84], {}))
    return Prop(ce, cn, yaw, prims, mud=0.9, grime=True)


def wheel_loader(ce, cn, yaw, lift=-8.0):
    """Articulated wheel loader (~3 m3 bucket)."""
    cab_size = (1.25, 1.35, 1.4)
    prims = [
        ("box", (-1.95, 0, 1.45), I3, (2.3, 1.95, 1.15), YELLOW, {"top_texture": ("painted_metal_shutter", 0.6)}),
        ("box", (-3.15, 0, 1.4), I3, (0.15, 1.95, 1.0), [40, 40, 40], {"pattern": _stripes(0.06, 2, 0.4)}),
        ("box", (-0.4, 0, 1.15), I3, (1.4, 1.6, 0.7), YELLOW, {}),
        ("box", (-0.45, 0, 2.2), I3, cab_size, YELLOW, {"pattern": _cab_pattern(cab_size), "top": YELLOW}),
        ("box", (-0.45, 0, 2.95), I3, (1.4, 1.5, 0.08), YELLOW, {}),
        ("box", (1.05, 0, 0.95), I3, (1.3, 1.05, 0.55), YELLOW, {}),
        ("cyl", (-2.5, 0.55, 2.0), (-2.5, 0.55, 2.75), 0.065, [40, 40, 40], {}),
        ("box", (-1.95, 1.05, 1.0), I3, (1.4, 0.12, 0.5), [40, 40, 40], {}),
        ("box", (-1.95, -1.05, 1.0), I3, (1.4, 0.12, 0.5), [40, 40, 40], {}),
    ]
    for u in (-1.9, 1.2):
        prims += _wheel(u, 1.08, 0.78, 0.6, 1) + _wheel(u, -1.08, 0.78, 0.6, -1)
    for v in (0.6, -0.6):
        a0 = np.array([0.4, v, 1.55])
        d = np.array([math.cos(math.radians(lift)), 0, math.sin(math.radians(lift))])
        prims.append(("box", a0 + d * 1.35, Ry(lift), (2.7, 0.2, 0.45), YELLOW, {}))
        prims.append(("cyl", (0.6, v * 0.6, 1.05), a0 + d * 1.6 + np.array([0, 0, -0.2]), 0.07, CHROME, {}))
    bucket = {"texture": ("rusty_painted_metal", 0.8)}
    prims += [("box", (3.3, 0, 0.55), I3, (0.06, 2.75, 0.95), np.array(DARK) * 1.5, bucket),
              ("box", (2.95, 0, 0.1), I3, (0.75, 2.75, 0.06), np.array(DARK) * 1.5, bucket),
              ("cyl", (2.75, -1.37, 0.55), (2.75, 1.37, 0.55), 0.45, np.array(DARK) * 1.5, bucket),
              ("box", (2.95, 1.37, 0.5), I3, (0.75, 0.05, 0.8), np.array(DARK) * 1.5, bucket),
              ("box", (2.95, -1.37, 0.5), I3, (0.75, 0.05, 0.8), np.array(DARK) * 1.5, bucket)]
    return Prop(ce, cn, yaw, prims, mud=1.0, grime=True)


def dump_truck(ce, cn, yaw, cab=(176, 38, 34), loaded=True):
    """Two-axle-rear tipper (10-wheeler) as used on Pakistani sites, weathered."""
    cab = np.asarray(cab, float)
    body = np.array([96, 104, 112.0])
    cab_size = (1.75, 2.35, 1.55)

    def cab_pat(a, face):
        out = np.ones((len(a), 3))
        if face == "+x":
            glass = (a[:, 2] > 0.05) & (np.abs(a[:, 1]) < 1.05) & (a[:, 2] < 0.68)
            grille = (a[:, 2] < -0.3) & (np.abs(a[:, 1]) < 0.75)
            lights = (a[:, 2] < -0.45) & (np.abs(a[:, 1]) > 0.85)
            out = np.where(glass[:, None], [0.22, 0.27, 0.3], out)
            out = np.where(grille[:, None], np.where(((a[:, 2] * 25) % 1 < 0.5)[:, None], 0.25, 0.45), out)
            out = np.where(lights[:, None], 1.9, out)
        elif face in ("+y", "-y"):
            win = (a[:, 2] > 0.1) & (a[:, 0] > 0.0) & (a[:, 2] < 0.65)
            out = np.where(win[:, None], [0.22, 0.27, 0.3], out)
        return out

    prims = [
        ("box", (3.1, 0, 1.95), I3, cab_size, cab, {"pattern": cab_pat}),
        ("box", (3.1, 0, 2.77), I3, (1.65, 2.25, 0.1), cab * 0.95, {}),
        ("box", (4.05, 0, 0.72), I3, (0.22, 2.45, 0.35), [60, 60, 62], {}),
        ("box", (4.02, 1.32, 2.15), I3, (0.05, 0.18, 0.32), [30, 30, 30], {}),
        ("box", (4.02, -1.32, 2.15), I3, (0.05, 0.18, 0.32), [30, 30, 30], {}),
        ("box", (0.2, 0.42, 0.95), I3, (7.2, 0.18, 0.3), DARK, {}),
        ("box", (0.2, -0.42, 0.95), I3, (7.2, 0.18, 0.3), DARK, {}),
        ("cyl", (1.6, -1.0, 0.85), (0.7, -1.0, 0.85), 0.27, [150, 150, 150], {}),
        ("box", (-0.9, 0, 1.38), I3, (4.6, 2.45, 0.12), body, {}),
        ("box", (-0.9, 1.22, 1.95), I3, (4.6, 0.06, 1.05), body, {"pattern": _stripes(0.6, 0, 0.82)}),
        ("box", (-0.9, -1.22, 1.95), I3, (4.6, 0.06, 1.05), body, {"pattern": _stripes(0.6, 0, 0.82)}),
        ("box", (1.38, 0, 2.15), I3, (0.08, 2.45, 1.5), body, {}),
        ("box", (1.75, 0, 2.86), I3, (0.75, 2.4, 0.05), body, {}),
        ("box", (-3.2, 0, 1.95), I3, (0.08, 2.45, 1.05), body, {}),
    ]
    for k in range(7):  # vertical stiffeners on the tipper sides
        for v in (1.27, -1.27):
            prims.append(("box", (-3.0 + 0.7 * k, v, 1.95), I3, (0.07, 0.05, 1.05), body * 0.85, {}))
    for u in (2.75, -0.75, -1.9):
        prims += _wheel(u, 1.0, 0.52, 0.32, 1) + _wheel(u, -1.0, 0.52, 0.32, -1)
    for u in (-0.75, -1.9):  # mud flaps behind the rear axles
        for v in (1.0, -1.0):
            prims.append(("box", (u - 0.6, v, 0.45), I3, (0.02, 0.4, 0.5), [25, 25, 25], {}))
    if loaded:
        prims.append(("ell", (-0.9, 0, 2.3), (2.05, 1.08, 0.55), SOIL_FRESH * 1.05,
                      {"upper_only": True, "noise": 0.1, "texture": ("dry_ground_rocks", 0.9)}))
    return Prop(ce, cn, yaw, prims, mud=0.9, grime=True)


def tree(ce, cn, h=7.0, r=2.6, seed=0):
    """Neem / shisham style tree: trunk, a few limbs and a lumpy canopy."""
    rng = np.random.default_rng(seed)
    lean = rng.normal(0, 0.12, 2)
    top = np.array([lean[0] * h * 0.3, lean[1] * h * 0.3, h * 0.55])
    prims = [("cyl", (0, 0, 0), top, 0.17 + 0.02 * h / 7, [96, 82, 68], {"caps": False, "texture": ("bark_brown_01", "photo")})]
    for _ in range(3):
        a = rng.uniform(0, 2 * math.pi)
        end = top + np.array([math.cos(a) * r * 0.6, math.sin(a) * r * 0.6, h * 0.18])
        prims.append(("cyl", top - np.array([0, 0, 0.4]), end, 0.07, [90, 78, 64], {"caps": False, "texture": ("bark_brown_01", "photo")}))
    for _ in range(rng.integers(6, 10)):
        a, rr = rng.uniform(0, 2 * math.pi), r * rng.uniform(0.1, 0.65)
        c = np.array([math.cos(a) * rr, math.sin(a) * rr, h * rng.uniform(0.68, 0.86)]) + np.array([*lean * h * 0.3, 0])
        rad = r * rng.uniform(0.45, 0.7)
        green = np.array([rng.uniform(62, 92), rng.uniform(92, 122), rng.uniform(40, 58)])
        prims.append(("ell", c, (rad, rad * rng.uniform(0.85, 1.15), rad * 0.72), green,
                      {"noise": 0.28, "jitter_col": 0.1, "dens": 0.45, "texture": ("leafy_grass", 0.9)}))
    return Prop(ce, cn, rng.uniform(0, 360), prims, solid=False, two_sided=True)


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
            ], dens=5, solid=False, two_sided=True))
    return props


def rebar_starters(ce, cn, yaw, n=3, spacing=0.45, h=0.9):
    off = (np.arange(n) - (n - 1) / 2) * spacing
    prims = [("cyl", (u, v, 0), (u, v, h), 0.014, [126, 74, 48], {}) for u in off for v in off]
    return Prop(ce, cn, yaw, prims, dens=8, solid=False)


# --------------------------------------------------------------------------- buildings (RCC frame + brick infill)

RCC = np.array([168, 166, 158.0])
PLY = np.array([156, 112, 70.0])
BAMBOO = np.array([168, 140, 90.0])
PROP_STEEL = np.array([118, 112, 104.0])
REBAR = [122, 74, 50]
DOOR = [92, 62, 42]
CONC_TX = ("dirty_concrete", 0.7)
BRICK_TX = ("red_bricks_02", "photo", np.array([1.34, 1.12, 0.98]))  # sunlit Punjab brick in a phone photo
FINISH_TX = ("dirty_concrete", 0.28)


def _window(w, h):
    """Glazed window / door leaf: light frame, mullion, sky reflection in the glass."""
    def pat(a, face):
        frame = (np.abs(a[:, 0]) > w / 2 - 0.06) | (np.abs(a[:, 2]) > h / 2 - 0.06) | (np.abs(a[:, 0]) < 0.03)
        refl = 1 + 1.2 * np.clip((a[:, 2] / h + 0.5), 0, 1)
        glass = np.column_stack([refl, refl * 1.05, refl * 1.1])
        return np.where(frame[:, None], [4.2, 3.4, 3.0], glass)
    return pat


def _plywood(a, face):
    """Shuttering plywood sheets (1.22 x 2.44 m), each a slightly different shade, with dark joints."""
    u, v = a[:, 0] + 100, a[:, 1] + 100
    i, j = np.floor(u / 2.44), np.floor(v / 1.22)
    h = np.sin(i * 12.9898 + j * 78.233) * 43758.5453
    tint = 0.82 + 0.3 * (h - np.floor(h))
    joint = ((u / 2.44) % 1 < 0.01) | ((v / 1.22) % 1 < 0.02)
    mult = np.where(joint, 0.5, tint)
    if face == "+z":  # reinforcement mesh tied on the deck before the pour
        mesh = ((u / 0.15) % 1 < 0.1) | ((v / 0.15) % 1 < 0.1)
        return np.where(mesh[:, None], np.array([[0.62, 0.48, 0.42]]), mult[:, None] * np.ones(3))
    return mult


def _soffit(a, face):
    """Undersides of slabs and beams: lit by light bounced off the floor below, not left black."""
    return np.full(len(a), 1.9 if face == "-z" else 1.0)


def _wall_pieces(L, H, openings, built):
    """Rectangles (s0, s1, h0, h1) of a wall with openings (centre, width, sill, head), up to the built height."""
    pieces, s = [], 0.0
    for c, w, sill, head in sorted(openings):
        a, b = c - w / 2, c + w / 2
        if a > s:
            pieces.append((s, a, 0.0, H))
        if sill > 0:
            pieces.append((a, b, 0.0, sill))
        if head < H:
            pieces.append((a, b, head, H))
        s = b
    if s < L:
        pieces.append((s, L, 0.0, H))
    hb = built * H
    return [(s0, s1, h0, min(h1, hb)) for s0, s1, h0, h1 in pieces if min(h1, hb) - h0 > 0.03 and s1 - s0 > 0.03]


def _wall(prims, p0, p1, w0, H, thick, built, openings, colour, texture, glazed=False):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    t = d / L
    R = Rz(math.degrees(math.atan2(t[1], t[0])))
    for s0, s1, h0, h1 in _wall_pieces(L, H, openings, built):
        c = p0 + t * (s0 + s1) / 2
        prims.append(("box", (c[0], c[1], w0 + (h0 + h1) / 2), R, (s1 - s0, thick, h1 - h0), colour,
                      {"texture": texture, "skip": ("-z",) if h0 == 0 else ()}))
    if glazed and built >= 1:
        for c, w, sill, head in openings:
            q = p0 + t * c
            leaf = GLASS if sill > 0 else DOOR
            prims.append(("box", (q[0], q[1], w0 + (sill + head) / 2), R, (w, 0.05, head - sill), leaf,
                          {"pattern": _window(w, head - sill) if sill > 0 else None, "skip": ("-z", "+z")}))


def _bars(prims, x, y, z, h, cs=0.3):
    for du in (-1, 1):
        for dv in (-1, 1):
            u, v = x + du * (cs / 2 - 0.05), y + dv * (cs / 2 - 0.05)
            prims.append(("cyl", (u, v, z), (u + 0.02 * du, v + 0.02 * dv, z + h), 0.011, REBAR, {"caps": False, "dens": 5}))


def building(ce, cn, yaw, xs, ys, slabs=1, fh=3.2, col_up=0.0, walls=(), parapet=False, deck=False, props_in=(),
             finish=None, mumty=False, door_bay=0, partitions=True, scaffold=False, seed=0, plinth=0.45):
    """Pakistani RCC-frame building on a plinth: columns on grid lines xs (across) x ys (deep), beams, slabs,
    brick infill walls with window and door openings, built up to a stage:
      slabs     number of floor slabs cast        col_up  next storey's columns (0-1 of the height)
      walls     built share of brickwork per storey  deck  next slab shuttered (plywood + mesh), not poured
      props_in  storeys still propped under their slab   finish  plaster colour of a finished house
    Its floor is a terrain pad (building_pad), so the plinth is part of the ground surface."""
    rng = np.random.default_rng(seed)
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    xs, ys = xs - (xs[0] + xs[-1]) / 2, ys - (ys[0] + ys[-1]) / 2
    x0, x1, y0, y1 = xs[0], xs[-1], ys[0], ys[-1]
    Lx, Ly = x1 - x0, y1 - y0
    cs, bd, st, bw = 0.3, 0.45, 0.15, 0.23
    if finish is not None:
        conc = wcol = np.asarray(finish, float)
        ctx = wtx = FINISH_TX
    else:
        conc, ctx, wcol, wtx = RCC, CONC_TX, BRICK, BRICK_TX
    P = [("box", (0, 0, -plinth / 2), I3, (Lx + 0.4, Ly + 0.4, plinth), wcol, {"skip": ("-z", "+z"), "texture": wtx})]
    for k in range(1, slabs + 1):
        b, t = (k - 1) * fh, k * fh
        if finish is not None:  # finished house: only the outside shows (perimeter columns, roof slab)
            for x in xs:
                for y in ys:
                    if x in (x0, x1) or y in (y0, y1):
                        P.append(("box", (x, y, (b + t) / 2), I3, (cs, cs, t - b), conc, {"texture": ctx, "skip": ("-z", "+z")}))
            if k == slabs:
                P.append(("box", (0, 0, t - st / 2), I3, (Lx + 0.3, Ly + 0.3, st), conc, {"texture": ctx, "skip": ("-z",)}))
            for y in (y0, y1):  # floor band
                P.append(("box", (0, y, t - 0.2), I3, (Lx + 0.3, 0.35, 0.4), conc, {"texture": ctx, "skip": ("+z",)}))
            for x in (x0, x1):
                P.append(("box", (x, 0, t - 0.2), I3, (0.35, Ly + 0.3, 0.4), conc, {"texture": ctx, "skip": ("+z",)}))
            continue
        for x in xs:
            for y in ys:
                P.append(("box", (x, y, (b + t - st) / 2), I3, (cs, cs, t - st - b), conc, {"texture": ctx, "skip": ("-z", "+z")}))
        for y in ys:
            P.append(("box", (0, y, t - (bd + st) / 2), I3, (Lx, bw, bd - st), conc, {"texture": ctx, "skip": ("+z",), "pattern": _soffit}))
        for x in xs:
            P.append(("box", (x, 0, t - (bd + st) / 2), I3, (bw, Ly, bd - st), conc, {"texture": ctx, "skip": ("+z",), "pattern": _soffit}))
        P.append(("box", (0, 0, t - st / 2), I3, (Lx + 0.3, Ly + 0.3, st), conc, {"texture": ctx, "skip": (), "pattern": _soffit}))
    top = slabs * fh
    # brick infill, storey by storey
    for k, built in enumerate(walls, start=1):
        if built <= 0:
            continue
        b, H = (k - 1) * fh, fh - bd
        jitter = lambda: 1.0 if built >= 1 else float(np.clip(built + rng.uniform(-0.15, 0.15), 0.05, 1))
        for ya, front in ((y0, True), (y1, False)):
            for i in range(len(xs) - 1):
                a, c = xs[i] + cs / 2, xs[i + 1] - cs / 2
                L = c - a
                if front and k == 1 and i == door_bay:
                    ops = [(L / 2, min(1.4, L - 0.6), 0.0, 2.2)]
                else:
                    ops = [(L / 2, min(1.8, 0.45 * L), 0.9, 2.1)] if L > 2.2 else []
                _wall(P, (a, ya), (c, ya), b, H, bw, jitter(), ops, wcol, wtx, finish is not None)
        for xa in (x0, x1):
            for i in range(len(ys) - 1):
                a, c = ys[i] + cs / 2, ys[i + 1] - cs / 2
                L = c - a
                ops = [(L / 2, min(1.5, 0.4 * L), 0.9, 2.1)] if (i % 2 == 0 and L > 2.2) else []
                _wall(P, (xa, a), (xa, c), b, H, bw, jitter(), ops, wcol, wtx, finish is not None)
        if partitions and finish is None:
            for x in xs[1:-1]:
                for i in range(len(ys) - 1):
                    a, c = ys[i] + cs / 2, ys[i + 1] - cs / 2
                    L = c - a
                    _wall(P, (x, a), (x, c), b, H, 0.115, jitter(), [(min(0.75, L / 2), 0.9, 0.0, 2.1)], wcol, wtx)
    # next storey: columns rising (bars sticking out) or starter bars
    if col_up > 0:
        hcol = col_up * (fh - st)
        for x in xs:
            for y in ys:
                P.append(("box", (x, y, top + hcol / 2), I3, (cs, cs, hcol), conc, {"texture": ctx, "skip": ("-z",)}))
                _bars(P, x, y, top + hcol, 0.8 if col_up < 1 else 0.5)
    elif slabs and not parapet:
        for x in xs:
            for y in ys:
                _bars(P, x, y, top, 0.9)
    if deck:  # next slab shuttered: plywood deck, mesh on top
        t = top + fh
        P.append(("box", (0, 0, t - st - 0.01), I3, (Lx + 0.3, Ly + 0.3, 0.02), PLY, {"skip": (), "pattern": _plywood,
                                                                                         "texture": ("dirty_concrete", 0.3)}))
        for x0e, sgn in ((x0, -1), (x1, 1)):  # edge forms
            P.append(("box", (x0e + sgn * 0.16, 0, t - st / 2), I3, (0.02, Ly + 0.34, st + 0.05), PLY, {"pattern": _plywood}))
        for y0e, sgn in ((y0, -1), (y1, 1)):
            P.append(("box", (0, y0e + sgn * 0.16, t - st / 2), I3, (Lx + 0.34, 0.02, st + 0.05), PLY, {"pattern": _plywood}))
    for k in props_in:  # steel props under a fresh slab / deck
        b, t = (k - 1) * fh, k * fh - st - 0.02
        for u in np.arange(x0 + 0.6, x1, 1.2):
            for v in np.arange(y0 + 0.6, y1, 1.2):
                du, dv = rng.normal(0, 0.08, 2)
                P.append(("cyl", (u + du, v + dv, b), (u + du, v + dv, t), 0.024, PROP_STEEL,
                          {"caps": False, "texture": ("rusty_painted_metal", 0.6), "dens": 2}))
    if parapet:
        for p0, p1 in (((x0 - 0.1, y0 - 0.1), (x1 + 0.1, y0 - 0.1)), ((x1 + 0.1, y0 - 0.1), (x1 + 0.1, y1 + 0.1)),
                       ((x1 + 0.1, y1 + 0.1), (x0 - 0.1, y1 + 0.1)), ((x0 - 0.1, y1 + 0.1), (x0 - 0.1, y0 - 0.1))):
            _wall(P, p0, p1, top, 1.0, 0.115, 1.0, [], wcol, wtx)
    if mumty:  # stair room on the roof
        mx0, mx1, my0, my1 = x0, xs[1], ys[-2], y1
        hm = 2.75
        _wall(P, (mx0, my0), (mx1, my0), top, hm, bw, 1.0, [((mx1 - mx0) / 2, 1.0, 0.0, 2.1)], wcol, wtx, finish is not None)
        _wall(P, (mx0, my1), (mx1, my1), top, hm, bw, 1.0, [], wcol, wtx)
        _wall(P, (mx0, my0), (mx0, my1), top, hm, bw, 1.0, [], wcol, wtx)
        _wall(P, (mx1, my0), (mx1, my1), top, hm, bw, 1.0, [], wcol, wtx)
        P.append(("box", ((mx0 + mx1) / 2, (my0 + my1) / 2, top + hm + 0.075), I3, (mx1 - mx0 + 0.4, my1 - my0 + 0.4, 0.15),
                  conc, {"texture": ctx, "skip": ()}))
    out = [Prop(ce, cn, yaw, P, dens=0.6, solid=False)]
    if scaffold:  # bamboo scaffolding with plank lifts along the front
        S = []
        H = top + (1.2 if parapet else 1.6) + col_up * fh
        node = lambda t, th: np.where((t / 0.45) % 1 < 0.06, 0.72, 1.0)
        us = np.arange(x0 - 0.6, x1 + 0.7, 1.8)
        for off in (0.45, 1.35):
            for u in us:
                S.append(("cyl", (u, y0 - off, -plinth), (u + rng.normal(0, 0.04), y0 - off, H), 0.035, BAMBOO,
                          {"caps": False, "pattern": node}))
            for h in np.arange(1.7, H, 1.7):
                S.append(("cyl", (x0 - 0.7, y0 - off, h), (x1 + 0.7, y0 - off, h + rng.normal(0, 0.03)), 0.03, BAMBOO,
                          {"caps": False, "pattern": node}))
        for h in np.arange(1.7, H, 1.7):
            S.append(("box", (0, y0 - 0.9, h + 0.05), I3, (Lx + 1.2, 0.45, 0.04), PLY * 0.85, {"skip": (), "pattern": _plywood}))
        out.append(Prop(ce, cn, yaw, S, dens=1.6, solid=False, two_sided=True))
    return out


def building_pad(ce, cn, yaw, xs, ys, plinth=0.45):
    """Raised plinth / ground floor of a building, as part of the terrain."""
    return Box(ce, cn, xs[-1] - xs[0] + 0.4, ys[-1] - ys[0] + 0.4, plinth, yaw, CONCRETE)


def concrete_mixer(ce, cn, yaw):
    """Towable 1-bag concrete mixer (the usual 'mixer machine' on house sites)."""
    orange = [210, 104, 38]
    prims = [("box", (0, 0, 0.5), I3, (1.7, 0.7, 0.1), DARK, {}),
             ("cyl", (-0.2, 0, 0.75), (0.35, 0, 1.2), 0.46, orange, {}),
             ("cyl", (0.35, 0, 1.2), (0.6, 0, 1.42), 0.3, orange, {"caps": False}),
             ("cyl", (-0.35, 0, 0.55), (-0.2, 0, 0.75), 0.25, orange, {}),
             ("box", (-0.75, 0, 0.82), I3, (0.55, 0.62, 0.55), [52, 86, 140], {}),
             ("cyl", (1.0, 0, 0.12), (0.85, 0, 0.5), 0.04, DARK, {}),
             ("cyl", (-1.2, 0, 0.5), (-0.85, 0, 0.5), 0.03, DARK, {})]
    prims += _wheel(-0.1, 0.48, 0.3, 0.16, 1) + _wheel(-0.1, -0.48, 0.3, 0.16, -1)
    return Prop(ce, cn, yaw, prims, dens=1.5, mud=0.5, grime=True)


def rebar_bundle(ce, cn, yaw, n=16, L=6.0):
    """Bundle of 12 mm steel bars on timber sleepers."""
    prims = [("box", (u, 0, 0.05), I3, (0.15, 0.9, 0.1), [116, 98, 80], {}) for u in (-2.2, 0, 2.2)]
    for i in range(n):
        v, z = (i % 8 - 3.5) * 0.06, 0.11 + (i // 8) * 0.025
        prims.append(("cyl", (-L / 2, v, z), (L / 2, v + rng_off(i), z), 0.009, REBAR, {"caps": False}))
    return Prop(ce, cn, yaw, prims, dens=5, solid=False)


def rng_off(i):
    return 0.02 * math.sin(i * 7.1)


def brick_stack(ce, cn, yaw, length=2.2, width=1.1, height=1.0):
    return Box(ce, cn, length, width, height, yaw, BRICK)


def transit_mixer(ce, cn, yaw):
    """Ready-mix concrete truck: cab, chassis and a tilted drum."""
    white, drum = np.array([214, 214, 208.0]), np.array([196, 196, 190.0])
    cab_size = (1.6, 2.3, 1.5)
    stripe = lambda t, th: np.where((((th / (2 * math.pi) * 6 + t / 1.2) % 1) < 0.12)[:, None], [[1.0, 0.32, 0.3]], [[1.0, 1, 1]])
    prims = [("box", (3.0, 0, 1.9), I3, cab_size, white, {"pattern": _cab_pattern(cab_size), "top": white}),
             ("box", (3.85, 0, 0.75), I3, (0.2, 2.4, 0.35), [60, 60, 62], {}),
             ("box", (0.0, 0.42, 0.95), I3, (7.4, 0.18, 0.3), DARK, {}),
             ("box", (0.0, -0.42, 0.95), I3, (7.4, 0.18, 0.3), DARK, {}),
             ("cyl", (-3.3, 0, 1.65), (-0.2, 0, 2.45), 1.12, drum, {"pattern": stripe, "caps": False}),
             ("cyl", (-0.2, 0, 2.45), (1.5, 0, 2.6), 0.85, drum, {"pattern": stripe}),
             ("cyl", (-3.3, 0, 1.65), (-3.8, 0, 1.75), 0.6, drum, {}),
             ("box", (-3.85, 0, 1.6), I3, (0.6, 0.6, 0.12), [70, 70, 72], {}),
             ("box", (1.8, 1.1, 1.45), I3, (0.6, 0.3, 0.6), [140, 140, 140], {})]
    for u in (2.65, -1.0, -2.3):
        prims += _wheel(u, 1.0, 0.52, 0.32, 1) + _wheel(u, -1.0, 0.52, 0.32, -1)
    return Prop(ce, cn, yaw, prims, mud=0.8, grime=True)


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
    mult = np.ones(len(a))
    if face == "-y":  # front: door and two windows
        door = (a[:, 0] > -2.4) & (a[:, 0] < -1.5) & (a[:, 2] < 0.75)
        win = ((np.abs(a[:, 0] - 0.2) < 0.6) | (np.abs(a[:, 0] - 1.9) < 0.6)) & (np.abs(a[:, 2] - 0.15) < 0.4)
        mult = np.where(door, 0.42, np.where(win, 0.3, mult))
    return mult


# --------------------------------------------------------------------------- capture

def resample(waypoints, step):
    w = np.asarray([tuple(p)[:2] for p in waypoints], float)
    seg = np.hypot(*np.diff(w[:, :2], axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.arange(0, s[-1], step)
    return np.column_stack([np.interp(t, s, w[:, 0]), np.interp(t, s, w[:, 1])]), float(s[-1])


def walk_heights(waypoints, step):
    """Phone height above the local surface along the walk: waypoints may be (e, n, h); default 1.4 m (hand-held)."""
    w = [tuple(p) + ((1.4,) if len(p) == 2 else ()) for p in waypoints]
    w = np.asarray(w, float)
    seg = np.hypot(*np.diff(w[:, :2], axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    return np.interp(np.arange(0, s[-1], step), s, w[:, 2])


@dataclass
class Capture:
    package: bytes
    path_length_m: float
    start: tuple  # world (e, n, z) of the AR session origin
    yaw_deg: float
    cam_session: np.ndarray  # Nx3 ARKit session coords of the camera at each fix
    fixes: list  # dicts latitude/longitude/...
    points: int


def _walk_dist(walk, wh, walk_z, q, qz):
    """Distance from points to the phone along the walk. Ground points (qz None) count the phone's height above
    the local surface; object points count height differences beyond 6 m (the sensor tilts up and down)."""
    best = np.full(len(q), np.inf)
    for part in (wh < 1.6, wh >= 1.6):  # hand-held at ground level / up on a slab or roof
        if not part.any():
            continue
        d, i = cKDTree(walk[part]).query(q, workers=-1)
        if qz is None:
            d = np.hypot(d, wh[part][i] - 1.4)
        else:
            d = np.hypot(d, np.clip(np.abs(qz - walk_z[part][i]) - 6.0, 0, None))
        best = np.minimum(best, d)
    return best


def capture(scene, site_lat, site_lon, when, title, notes, device, seed, yaw_deg, density=780, lidar_range=5.6,
            max_points=None):
    rng = np.random.default_rng(seed)
    walk, length = resample(scene.path, 0.25)
    wh = walk_heights(scene.path, 0.25)
    walk_z = scene.height(walk[:, 0], walk[:, 1]) + wh
    # candidate surface samples over the site
    emin, emax, nmin, nmax = scene.extent
    m = int((emax - emin) * (nmax - nmin) * density * 1.15)
    e, n = rng.uniform(emin, emax, m), rng.uniform(nmin, nmax, m)
    dist = _walk_dist(walk, wh, walk_z, np.column_stack([e, n]), None)
    keep = rng.random(m) < np.clip((lidar_range - dist) / 1.8, 0, 1)
    e, n = e[keep], n[keep]
    z, parts = scene.height(e, n, parts=True)
    water_drop = parts["water"] & (rng.random(len(e)) > 0.12)  # LiDAR gets few returns from water
    e, n, z = e[~water_drop], n[~water_drop], z[~water_drop]
    parts = {k: v[~water_drop] for k, v in parts.items()}
    rgb = scene.colour(e, n, z, parts, rng)
    xyz = np.column_stack([e, n, z + rng.normal(0, 0.006, len(z))])

    opts, ocol, osolid, onrm, oboth = scene.object_points(rng, density * 1.15)
    if len(opts):
        # the phone only records surfaces that face it at some point along the walk
        cams, _ = resample(scene.path, 1.5)
        cams3 = np.column_stack([cams, scene.height(cams[:, 0], cams[:, 1]) + walk_heights(scene.path, 1.5)])
        _, nearc = cKDTree(cams3).query(opts, k=min(10, len(cams)), workers=-1)
        facing = np.zeros(len(opts), bool)
        for j in range(nearc.shape[1]):
            v = cams3[nearc[:, j]] - opts
            facing |= (np.einsum("ij,ij->i", v, onrm) > 0.05 * np.linalg.norm(v, axis=1))
        seen = oboth | facing
        opts, ocol, osolid = opts[seen], ocol[seen], osolid[seen]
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
        od = _walk_dist(walk, wh, walk_z, opts[:, :2], opts[:, 2])
        ok = rng.random(len(opts)) < np.clip((lidar_range + 2 - od) / 2.0, 0, 1)
        xyz, rgb = np.vstack([xyz, opts[ok]]), np.vstack([rgb, ocol[ok]])

    xyz, rgb = xyz.copy(), rgb * light(scene, xyz, n_ground, rng)[:, None]
    # each point is coloured from the frame taken nearest to it: auto-exposure and white balance drift along the walk
    _, near = cKDTree(walk).query(xyz[:, :2], workers=-1)
    sw = near * 0.25
    ph = rng.uniform(0, 2 * math.pi, 3)
    expo = 1 + 0.055 * np.sin(2 * math.pi * sw / 23 + ph[0]) + 0.03 * np.sin(2 * math.pi * sw / 7.5 + ph[1])
    wb = 0.025 * np.sin(2 * math.pi * sw / 31 + ph[2])
    rgb = rgb * expo[:, None] * np.column_stack([1 + wb, np.ones_like(wb), 1 - wb])

    if max_points and len(xyz) > max_points:
        pick = rng.choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[pick], rgb[pick]
    # flying-pixel outliers, as on real phone LiDAR
    k = max(1, len(xyz) // 600)
    idx = rng.choice(len(xyz), k, replace=False)
    xyz[idx, 2] += rng.uniform(0.25, 1.8, k)

    # camera path: one fix per ~1 m of walking, phone 1.4 m above the ground
    fixes_en, _ = resample(scene.path, 1.0)
    cz = scene.height(fixes_en[:, 0], fixes_en[:, 1]) + walk_heights(scene.path, 1.0)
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
    val = shadow * np.where(obj, 1 - 0.12 * lower, ao)
    # under a slab the phone's auto-exposure brightens the frame: indoor surfaces are not left black
    covered = H[iy, ix] - xyz[:, 2] > 1.5
    return np.where(covered, np.maximum(val, 0.8), val)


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
