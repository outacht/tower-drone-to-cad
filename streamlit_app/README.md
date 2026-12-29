# Tower Inspection

Drone photos of a cell tower in, AutoCAD plan out. Add photos in **Photos to plan**: the equipment is found automatically, each piece gets a box and an ID, and a 2D front plan is ready to download as DXF.

## Run it locally

Python 3.12 is recommended for the inference environment.

```bash
cd /path/to/drone-paper/code/streamlit_app
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-inference.txt
streamlit run app.py --server.address 127.0.0.1
```

Open the URL Streamlit prints. The menu has three pages: **Photos to plan**, **Your tower** (one drawing with every side you photographed) and **Help**.

## Conference demo

Select **Try with example photos**. The app uses the photos in `../test_photos` (or `TOWER_TEST_PHOTOS`); these are private and are not part of the app. Without them it uses the illustrative tower photo. The red sweep shows while a photo is processed; **Settings > Play the scan animation** replays it. The sweep is a visual effect and does not change the result.

## Connect the trained model

The local default is `models/best.pt`. The project deployment checkpoint is the tuned YOLO26s run `YOLO26s-lr0.005_s0_86273968`. It detects antennas, microwave dishes, and remote radio units. Set `TOWER_YOLO_WEIGHTS` to the absolute path of another trusted local Ultralytics checkpoint if needed. Inference defaults to CPU. Set `TOWER_DEVICE=0` to use the first CUDA GPU on a machine with compatible PyTorch and drivers. The app processes files in upload order. It accepts JPEG, PNG, and WebP batches of up to 20 images and 100 MB, with a 40-megapixel limit per image. Detection uses the checkpoint’s class names and a 640-pixel inference size.

**Detection mode.** *Tiled* cuts the photo into nine overlapping parts of half its width and height, the size used in training, and merges the boxes. *Whole photo* runs one pass. *Automatic* uses tiles when the photo is at least 2,000 px wide. A piece of equipment larger than one part is lost in the tiled mode.

## Real tower

`cad_files/` holds the drawings generated from 344 drone photos of one tower: `tower_2d.dxf`, `tower_3d.dxf`, `equipment.csv`, `review.csv` (errors found by eye) and `report_3d.json`. When all five files are present, Tower drawings opens on this tower, with zoomed views, the equipment table and the errors marked in red. Sizes and positions are estimates and were not measured on site.

## AutoCAD plan from photos

`photo_plan.py` draws a front plan with one block per piece, dimensions and an equipment list. IDs are A (antenna), M (microwave dish) and R (remote radio unit), numbered from left to right in each photo. They are not the IDs of the 3D tower.

The plan needs a scale to be in metres:
- **Distance to the tower.** With two or more photos of the same tower from different sides, `distance.py` finds it from the GPS position and camera direction stored by DJI and Skydio drones. Only Skydio photos were tested. Compared with the 3D result, the median error was 10 % with two photos and 7 % with four, but one in ten was above 28 % (two photos) or 19 % (four photos). Otherwise, type the distance.
- **Height of one piece**, when it is known.
- **No scale**: the plan is in pixels.

The plan assumes that the photo faces the tower and that all pieces are at the same distance. On two photos of the real tower, heights scaled by distance differed from the 3D result by 15 % and 18 % (median). One photo gives no depth: a 3D model needs a full flight, processed outside the app.

Ultralytics is not allowed to install packages by itself (`detection.py`).

## Your tower

`build_sheet` in `photo_plan.py` puts every photographed side of the uploaded tower in one DXF, with its equipment, sizes and structure. The camera direction gives the name of each side. A piece seen from two sides appears in both views, because one photo does not give its depth.

`structure.py` traces the structure from each photo: upright straight lines between the outermost pieces. Level bars are left out, and lines of the background can slip in. They are on the layer `TOWER`, which can be switched off.

The drawings of the demonstration tower and the invented examples open from **Help** only.

## Review 2D drawings and 3D models

The example viewer includes a 2D elevation and a rotatable 3D model of an illustrative tower. Open `http://localhost:8501/?view=cad&example=2d` or `http://localhost:8501/?view=cad&example=3d` to preview the bundled examples directly. Both examples can be downloaded as DXF.

Upload one or more ASCII DXFs in example viewer, or place project drawings in `cad_files/`. Set `TOWER_CAD_DIR` to point the app at another project drawings folder. The viewer supports top, front, side, and 3D orbit views of model-space linework and tessellated surface geometry. It previews curves, polylines, mesh and polyface geometry, and 3DFACE entities. Use AutoCAD to convert DWG files to ASCII DXF and tessellate solid bodies when needed. Use the original DXF download for CAD editing.

Photo detection overlays are unitless drawings with one drawing unit per pixel. The DXF y-axis points upward from the image’s lower-left corner. Physical 2D plans and 3D tower models come from the separate reconstruction and CAD workflow and can be loaded into the same interface.

## Overview photograph

The illustrative RGB example was created with the built-in ImageGen tool and saved as `assets/tower-overview.webp`. The two CAD card previews are raster views of the bundled DXF geometry.

<details>
<summary>ImageGen prompt</summary>

Use case: photorealistic-natural. Asset type: landscape hero photograph for a telecom tower inspection dashboard. Photograph an illustrative galvanized lattice cell tower from a nearby drone, showing the upper structural bracing, pale rectangular panel antennas, and two small microwave dishes with believable mounting brackets. Place the tower on the center-right with the equipment clearly silhouetted, and misty mountain ridges and a forested valley as a soft background. Dusk light, charcoal and muted steel-blue shadows, warm amber light on the galvanized metal, crisp antenna detail. Realistic engineering editorial photography, wide 3:2 landscape crop, depth without visual clutter. The left third can be darker for a UI gradient. No text, markings, watermark, graphics, or logos.

</details>
