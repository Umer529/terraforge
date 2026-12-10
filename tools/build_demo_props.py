"""Turn CC0 Poly Haven 3D models into coloured point samples for the simulated site scans.

    .venv\\Scripts\\python tools\\build_demo_props.py

Downloads each glTF model once (to tools/.cache, not committed), samples its surface like a scanner
would see it (photo colour from the model's textures, leaf cut-outs from the alpha masks) and writes
core/demo_assets/models/<name>.npz: points in metres (z up, base centred on the origin), colours and
normals. Poly Haven assets are public domain (CC0): https://polyhaven.com/license
"""
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tools" / ".cache" / "polyhaven"
OUT = ROOT / "core" / "demo_assets" / "models"
UA = {"User-Agent": "terraforge-demo-props"}

# name -> max points kept (trees are large; small props need fewer)
MODELS = {
    "jacaranda_tree": 160000, "island_tree_01": 140000, "island_tree_02": 120000,
    "shrub_01": 20000, "shrub_02": 12000, "shrub_04": 12000, "tree_stump_01": 8000,
    "concrete_road_barrier": 12000, "concrete_road_barrier_02": 12000, "cement_bag": 4000,
    "portable_generator": 12000, "Barrel_01": 5000, "barrel_03": 5000, "Barrel_02": 5000,
    "boulder_01": 10000, "namaqualand_stones_01": 12000, "wooden_crate_01": 6000, "compost_bags": 8000,
    "covered_car": 30000, "utility_box_02": 8000,
}
SURFACE_DENSITY = 4000  # samples per m2 of model surface before alpha cut-out and capping


def fetch(url, dest):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers=UA)).read())
    return dest


def download(name):
    files = json.load(urllib.request.urlopen(urllib.request.Request(f"https://api.polyhaven.com/files/{name}", headers=UA)))
    g = files["gltf"]["1k"]["gltf"]
    folder = CACHE / name
    gltf = fetch(g["url"], folder / Path(g["url"]).name)
    for rel, item in g["include"].items():
        if rel.endswith("_nor_gl_1k.jpg") or rel.endswith("_arm_1k.jpg"):
            continue  # normal / roughness maps are not needed for colour
        fetch(item["url"], folder / rel)
    alphas = {}
    for key in files:
        if key.endswith("alpha"):
            alphas[key[: -len("_alpha")]] = fetch(files[key]["1k"]["png"]["url"], folder / f"{key}.png")
    return gltf, alphas


def texture_of(mesh):
    material = getattr(mesh.visual, "material", None)
    img = getattr(material, "baseColorTexture", None) or getattr(material, "image", None)
    return (np.asarray(img.convert("RGBA")) if img is not None else None), getattr(material, "name", "") or ""


def sample(name, max_points):
    gltf, alphas = download(name)
    scene = trimesh.load(str(gltf), force="scene")
    pts, cols, nrms, two_sided = [], [], [], []
    rng = np.random.default_rng(0)
    for geom_name, mesh in [(n, g) for n, g in zip(scene.graph.nodes_geometry, scene.dump())]:
        if not isinstance(mesh, trimesh.Trimesh) or mesh.area <= 0:
            continue
        tex, mat_name = texture_of(mesh)
        part = next((k for k in alphas if k in mat_name.lower() or k in str(geom_name).lower()), None)
        alpha = np.asarray(Image.open(alphas[part]).convert("L")) if part else None
        count = int(min(mesh.area * SURFACE_DENSITY * (4 if alpha is not None else 1), 3_000_000))
        p, face = trimesh.sample.sample_surface(mesh, max(count, 50), seed=int(rng.integers(1 << 31)))
        uv = getattr(mesh.visual, "uv", None)
        if tex is not None and uv is not None:
            bary = trimesh.triangles.points_to_barycentric(mesh.triangles[face], p)
            uvs = (uv[mesh.faces[face]] * bary[:, :, None]).sum(1) % 1.0
            h, w = tex.shape[:2]
            iy, ix = ((1 - uvs[:, 1]) * (h - 1)).astype(int), (uvs[:, 0] * (w - 1)).astype(int)
            c = tex[iy, ix]
            keep = c[:, 3] > 127
            if alpha is not None:
                ah, aw = alpha.shape
                keep &= alpha[((1 - uvs[:, 1]) * (ah - 1)).astype(int), (uvs[:, 0] * (aw - 1)).astype(int)] > 127
            p, face, c = p[keep], face[keep], c[keep, :3]
        else:
            fc = getattr(mesh.visual, "face_colors", None)
            c = fc[face, :3] if fc is not None else np.full((len(p), 3), 160)
        pts.append(p)
        cols.append(c)
        nrms.append(mesh.face_normals[face])
        two_sided.append(np.full(len(p), alpha is not None))
    p, c, nm, ts = np.vstack(pts), np.vstack(cols), np.vstack(nrms), np.concatenate(two_sided)
    # glTF is y-up; the site frame is z-up (east, north, up)
    p = np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])
    nm = np.column_stack([nm[:, 0], -nm[:, 2], nm[:, 1]])
    base = p[p[:, 2] < p[:, 2].min() + 0.1]
    p = p - np.array([base[:, 0].mean(), base[:, 1].mean(), p[:, 2].min()])
    if len(p) > max_points:
        pick = rng.choice(len(p), max_points, replace=False)
        p, c, nm, ts = p[pick], c[pick], nm[pick], ts[pick]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", xyz=p.astype(np.float16), rgb=c.astype(np.uint8),
                        nrm=np.round(nm * 127).astype(np.int8), two_sided=ts)
    size = p.max(0) - p.min(0)
    print(f"{name:26s} {len(p):7d} points  size {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} m")
    return {"points": int(len(p)), "size_m": [round(float(v), 2) for v in size], "source": f"https://polyhaven.com/a/{name}"}


if __name__ == "__main__":
    names = sys.argv[1:] or list(MODELS)
    index_file = OUT / "models.json"
    index = json.loads(index_file.read_text()) if index_file.exists() else {}
    for n in names:
        index[n] = sample(n, MODELS[n])
    index_file.write_text(json.dumps(index, indent=1))
