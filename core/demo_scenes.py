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
from scipy.spatial import cKDTree

EARTH_R = 6378137.0
SUN = np.array([-0.45, -0.55, 0.70])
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
            in_ramp = (np.abs(v - rv) < rw / 2) & (u > self.length / 2 - rl) & (u < self.length / 2 + 0.5)
            ramp_dep = self.depth * np.clip((self.length / 2 - u) / rl, 0, 1)
            dep = np.where(in_ramp, np.minimum(dep, ramp_dep), dep)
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
            dug = (t <= tr["dug"]) & (d < tr["width"] / 2 + 0.15)
            wall = np.clip((tr["width"] / 2 + 0.15 - d) / 0.15, 0, 1)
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
        grass_amt = np.clip((patch - (1 - 2 * self.grass)) * 1.6, 0, 1) * undisturbed
        green = np.where((patch > 0.9)[:, None], GRASS, DRY_GRASS)
        col = SOIL[None] * (1 - grass_amt[:, None]) + green * grass_amt[:, None]
        # freshly excavated faces are darker and moister with depth
        deep = np.clip(parts["cut"] / 1.5, 0, 1)[:, None]
        col = np.where((parts["cut"] > 0.02)[:, None], SOIL_FRESH * (1 - 0.25 * deep) + SOIL * 0.25 * (1 - deep), col)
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
        shade = np.where(parts["water"], 0.9, shade)
        col = col * shade[:, None] * (1 + 0.06 * patch[:, None] + 0.05 * fine[:, None])
        return np.clip(col + rng.normal(0, 6, col.shape), 0, 255)

    # ---- solid objects
    def object_points(self, rng, density=900):
        pts, cols = [], []
        for b in self.boxes:
            z0 = float(self.ground(np.array([b.ce]), np.array([b.cn]))[0])
            c, s = math.cos(math.radians(b.ang)), math.sin(math.radians(b.ang))
            faces = [  # (u range, v range, z range, normal in local frame)
                ("top", None), ("+u", 1), ("-u", -1), ("+v", 1), ("-v", -1)]
            for name, sign in faces:
                if name == "top":
                    m = int(b.length * b.width * density)
                    u, v, w = rng.uniform(-b.length / 2, b.length / 2, m), rng.uniform(-b.width / 2, b.width / 2, m), np.full(m, b.height)
                    nl = np.array([0, 0, 1.0])
                    colour = b.roof if b.roof is not None else b.colour
                elif name in ("+u", "-u"):
                    m = int(b.width * b.height * density)
                    u, v, w = np.full(m, sign * b.length / 2), rng.uniform(-b.width / 2, b.width / 2, m), rng.uniform(0, b.height, m)
                    nl = np.array([sign, 0, 0.0])
                    colour = b.colour
                else:
                    m = int(b.length * b.height * density)
                    u, v, w = rng.uniform(-b.length / 2, b.length / 2, m), np.full(m, sign * b.width / 2), rng.uniform(0, b.height, m)
                    nl = np.array([0, sign, 0.0])
                    colour = b.colour
                e, n = b.ce + c * u - s * v, b.cn + s * u + c * v
                nw = np.array([c * nl[0] - s * nl[1], s * nl[0] + c * nl[1], nl[2]])
                shade = 0.55 + 0.5 * max(0.0, float(nw @ SUN))
                # corrugation stripes on container walls
                stripe = 1 + 0.06 * np.sin((u + v) * 2 * math.pi / 0.3) if name != "top" else 1
                pts.append(np.column_stack([e, n, z0 + w]))
                cols.append(np.clip(colour * shade * np.reshape(stripe, (-1, 1)) + rng.normal(0, 5, (m, 3)), 0, 255))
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
        if not pts:
            return np.zeros((0, 3)), np.zeros((0, 3))
        return np.vstack(pts), np.vstack(cols)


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

    opts, ocol = scene.object_points(rng)
    if len(opts):
        od, _ = cKDTree(walk).query(opts[:, :2], workers=-1)
        ok = rng.random(len(opts)) < np.clip((lidar_range + 2 - od) / 2.0, 0, 1)
        xyz, rgb = np.vstack([xyz, opts[ok]]), np.vstack([rgb, ocol[ok]])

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
