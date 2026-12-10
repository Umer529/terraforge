# TerraForge — FYP demo

Working prototype of the full TerraForge flow from the FYP report:

**capture → chunked resumable upload → queued processing → 3D viewer + map → measure → compare**

| Report subsystem | Demo implementation |
|---|---|
| Mobile app (Swift, ARKit, RealityKit) | Source in [`ios/TerraForge`](ios/TerraForge) (needs Mac + LiDAR iPhone). Until then, scans come from `tools/phone_upload.py` (same protocol) or from 3d Scanner App / Polycam exports |
| Cloud backend (Django REST) | `core/api.py` — token login, sites, scans, chunked upload with SHA-256 checks and resume, measurements, downloads, role/site access checks |
| Job queue (Celery planned) | Jobs stored in the database, `manage.py run_worker` claims them in a separate process — same states (queued → processing → ready/failed) |
| Processing worker | `core/pipeline.py` — unpack → load → clean (voxel + outlier filter) → georeference (camera path fitted to GPS) → elevation grid → **GeoTIFF** (GDAL via rasterio) → viewer cloud |
| Web dashboard (Three.js, Leaflet) | `templates/`, `static/js/` — layout of the dashboard wireframe: scan list, 3D viewer, map with GeoTIFF overlay, measurement tools, scan details |
| Database (PostgreSQL planned) | SQLite for the demo, same tables as the data dictionary (`core/models.py`) |

Textured GLB models (from 3d Scanner App / Polycam) are shown in the viewer; producing them from our own app's photos is FYP-II work.

Not built yet (FYP-II): photogrammetry fusion (Meshroom/AliceVision), texturing our own app's mesh, PostgreSQL + Celery deployment, accuracy evaluation against survey data.

## Setup (once)

```
setup_demo.bat
```
Creates `.venv`, installs packages, collects static files, creates the database, demo users, two sample scans in `sample_data/`, and the simulated site history below.

Accounts (password `terraforge`): **admin** (administrator), **operator** (field operator), **reviewer** (project reviewer), **survey.assist** (field operator), **site.manager** (reviewer, sees only the Academic Block and the aggregate yard).

### Simulated site history (`manage.py seed_site_data`)

The iOS app has not yet run on a LiDAR iPhone, so the dashboard is filled with **simulated** captures (`core/demo_scenes.py`). Each one is written in the app's exact package format (manifest, GPS fixes with camera poses, ARKit y-up `mesh.ply`) with realistic phone effects: ~5.6 m LiDAR range along a 100-400 m walk (on building sites also over slabs and roofs), few returns from water, flying-pixel outliers and 1-2 m drifting GPS error. The packages are then processed by the **real worker pipeline**, so every DEM, GeoTIFF, point cloud, saved measurement and comparison is computed by our code. All of them are labelled "(simulated)" in the device model and notes.

| Site | Scans | What it shows |
|---|---|---|
| FAST Lahore - New Academic Block (foundation) | 3 Nov, 17 Nov, 1 Dec, 8 Dec | baseline, excavation to -1.4 m, formation at -2.6 m with PCC, footing pads; spoil heap shrinking |
| Raiwind Road Housing - Block C sewer line | 21 Nov, 29 Nov | trench, spoil windrow, manholes, pipes; partly backfilled |
| Bund Road aggregate yard | 10 Nov, 24 Nov, 6 Dec | stockpile inventory (sand, crush, brick bats), loader moving |
| Ring Road borrow pit - Section 4 | 25 Nov, 2 Dec, 9 Dec | ponded water; a **failed** scan (tracking lost, 64 points) and an **upload paused** at 4 of 8 chunks |
| DHA Phase 6 - Plot 214, double-storey house | 12 Nov, 26 Nov, 9 Dec | ground-floor columns with the first slab shuttered, slab poured with props and columns rising, grey structure complete (roof, parapet, stair room, bamboo scaffolding); finished house next door |
| Bahria Orchard - Street 9 row houses | 18 Nov, 4 Dec | five 5-marla houses at different stages, from a finished house to a marked-out plot |
| Gulberg III - G+3 commercial plaza | 19 Nov, 7 Dec | RCC frame with steel props, plywood deck and slab reinforcement, brick infill, scaffolding, ready-mix truck; the operator also walks the top slab |

Buildings are generated as Pakistani RCC frames (columns, beams, slabs, brick infill with window and door openings, props, plywood shuttering, starter bars). For walls and columns the measurement points carry their own height, as when they are picked in the 3D viewer, so storey and building heights are measured directly. Measured vs true: building height 7.80 vs 7.85 m, storey height 3.60 m, column grids 4.20 and 6.00 m, small sand and crush heaps within about 0.1 m³.

Scenes include detailed props (excavators, dump trucks, a wheel loader, workers, warning tape, setting-out pegs, rebar), soil layers in cut faces, baked sun shadows and ambient occlusion; solid objects hide the ground beneath them, as on a real scan. Only surfaces the phone could see from the walking path are captured, and exposure and white balance drift slightly along the walk, as they do with a real phone camera.

For a realistic look, ground, cut faces, stockpiles, concrete, bricks and steel are coloured from photo-scanned textures, and trees, a covered car, barrels, a generator, cement bags, jersey barriers, crates, boulders and shrubs are point-sampled from photo-scanned 3D models. All of these assets are CC0 (public domain) from [Poly Haven](https://polyhaven.com). They are stored in `core/demo_assets/` (textures about 0.6 MB, sampled models about 6 MB). `tools/build_demo_props.py` downloads the models and rebuilds the samples (its cache is git-ignored).

True vs measured (examples): sand stock 110.4 vs 110.7 m³, crush 60.8 vs 61.7 m³, open sewer trench ≈59 vs 62.3 m³; the Academic Block excavation measures 559 m³ and the first-to-last comparison gives a net change of 547 m³ (2% lower). Comparisons use the lowest point per grid cell (a bare-earth-like surface that ignores tree canopy) and a median height shift in the alignment, so large real changes do not bias it. Known limitation: on flat yards with moving equipment the horizontal ICP alignment can be off by ~0.5 m (red/blue edges on piles); fixing that (masking changed areas, ground control points) is FYP-II work.

The 3D viewer uses eye-dome lighting (depth-edge shading, as in CloudCompare / Potree) and points sized in metres so close-ups stay solid.

`python manage.py seed_site_data --reset` deletes all scans first.

## Run

```
start_demo.bat
```
Opens two windows (server + worker) and the browser at http://127.0.0.1:8000. Keep both windows open.

## Free remote demo deployment (Render)

The repository includes `render.yaml`, `build.sh`, and `start.sh` for a Render free web service. Create a Render account, choose **New → Blueprint**, connect this repository, and deploy. Render provides the `https://...onrender.com` URL to enter in the iOS app login screen.

This is suitable for a short demo only: the free service sleeps when idle and its local SQLite database and scan files are not durable across rebuilds or instance replacement. Use PostgreSQL plus object storage before relying on it for real scans.

## Demo script (≈ 10 minutes)

1. **Architecture** (1 min) — show the report's architecture diagram, then the two console windows: REST server and worker are separate processes, as designed.
2. **Upload like the phone, with a signal drop** (2 min) — in a third terminal:
   ```
   .venv\Scripts\python tools\phone_upload.py sample_data\scan_day1.zip --drop-after 3
   .venv\Scripts\python tools\phone_upload.py sample_data\scan_day1.zip
   ```
   The first run stops after 3 chunks; the second asks the server what it has and **resumes from chunk 4**. Watch the worker window process the job.
3. **Dashboard** (2 min) — log in as `reviewer`. Show the scan list, the 3D point cloud (rotate/zoom), the elevation map on the map, the GPS track, scan details and the processing log, and the GeoTIFF download (open it in QGIS if available).
4. **Measure** (2 min) — Distance: click two points. Volume: click around the base of the stockpile, then Finish. The synthetic pile is **14.14 m³**; the tool gives ≈ 14.5 m³ ± 0.8. Measurements are saved with the scan.
5. **LiDAR + camera fusion** (1 min) — upload the app-style package (untextured LiDAR mesh + 89 posed photos):
   ```
   .venv\Scripts\python tools\phone_upload.py sample_data\scan_lidar_photos.zip
   ```
   The worker log shows "Fused 89 photos with LiDAR"; the scan opens as a photo-coloured 3D model (*Textured model* in the viewer). Grey areas are surfaces no photo saw.
6. **Compare** (1 min) — upload `scan_day2.zip`, open Compare, choose day 1 → day 2. The two captures have different start points and headings; ICP aligns them and the net change is **≈ −10.5 m³ against a true 10.45 m³** (cut 11.0, fill 0.5).
7. **Roles** — log in as `operator` (can upload) vs `reviewer` (no Upload menu); `admin` gets *Users & sites* (Django admin).
8. **iOS code** — open `ios/TerraForge/CaptureController.swift` and `APIClient.swift` and walk through the capture and upload code.

Use `reset_demo.bat` beforehand if you want to upload everything live.

## Using a real iPhone scan (borrowed LiDAR iPhone, no Mac needed)

1. On the iPhone install **3d Scanner App** (free) or **Polycam**. Scan in LiDAR mode — walk slowly around a soil heap, a ramp or a pit, 1–2 m away.
2. Export, then AirDrop/WhatsApp/Drive the file to the laptop:
   - **Best looking: textured model** — 3d Scanner App → *Share → GLB* (Polycam → *Export → GLB*). The dashboard shows the photo-textured model ("Textured model" in the viewer) and samples ~1.2 M real-coloured points from it for measurement.
   - Point cloud — 3d Scanner App → *Share → Point Cloud → PLY* (or *LAS*); Polycam → *Export → Point cloud → PLY/LAS*.
3. Dashboard → **Upload** (as `operator`) → choose the file → *Use site centre* or type the latitude/longitude of where you scanned (Google Maps long-press gives it) → Upload.
4. Up axis: leave *Auto* (PLY/OBJ = y-up from ARKit, LAS = z-up). If the scan appears standing on its side, re-upload with the other option.
5. Scan the same heap twice (e.g. before and after moving some soil) to demo **Compare** on real data.

Supported: `.glb` (textured model), `.ply .las .laz .obj .xyz` and TerraForge `.zip` packages.

## Accuracy note for evaluators

Error figures (±) use an assumed LiDAR vertical error of 2 cm; replacing that with measured values from surveyed reference objects is the planned evaluation (report Ch. 2 and the testing plan).
