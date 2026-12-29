# From drone photos of a cell tower to 2D/3D CAD plans

Code and results of the paper *Digitalization of Mobile Radio Sites Using Drones for the Automatic Generation of 2D/3D Plans*.

A fine-tuned YOLO detector finds antennas, microwave antennas and remote radio units (RRUs) in drone photos. Structure-from-motion gives the camera positions, the detections are placed in 3D, and the result is written as 2D and 3D drawings in DXF, the exchange format of AutoCAD.

## Architecture

![Architecture of the pipeline](docs/architecture.png)

- **(a) Image acquisition:** a drone photographs the tower from several sides.
- **(b) Equipment detection:** YOLO26s, fine-tuned on 135 photos, gives the class, box and confidence of each piece.
- **(c) 3D reconstruction:** camera positions and 3D points from the same photos.
- **(d) Localization and dimensions:** each piece gets a position and an estimated size in metres.
- **(e) Plan generation:** one CAD block per piece, in 2D and 3D.

The figure shows the design. The code differs in two ways: it uses COLMAP instead of OpenDroneMap, and it places each piece by intersecting its lines of sight from at least six photos, not one line with a mesh.

Result on the demonstration tower (red IDs are errors found by eye):

![3D model of the demonstration tower](docs/tower-3d.png)

## Contents

| Path | What it is |
|---|---|
| `notebook/` | The pipeline, one Kaggle notebook per step (see below) |
| `models/` | The 16 tested models: training parameters and scores ([list](models/README.md)) |
| `streamlit_app/` | Web app: photos in, 2D plans of that tower out; viewer for the demonstration drawings |
| `streamlit_app/models/best.pt` | Weights of the best model, used by the app: tuned YOLO26s, seed 0 (20 MB) |
| `runs/` | Result files behind the tables and figures of the paper |
| `deploy/` | Installation of the app on an Ubuntu server |
| `docs/` | Images of this page |
| `scripts/` | Scripts that build the training, loss and 3D result figures |
| `tests/` | Quick checks of the app, without the model |

## Try the app

Python 3.12 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r streamlit_app/requirements-inference.txt
cd streamlit_app
streamlit run app.py --server.address 127.0.0.1
```

Add photos of a tower and download the plan. Details are in [streamlit_app/README.md](streamlit_app/README.md). The checks run from this folder with `python -m unittest discover tests`.

### On a server

Copy `streamlit_app/` and `deploy/` to an Ubuntu server and run `sudo bash deploy/install.sh`. The app starts with the server and asks for the password stored in `/etc/tower-inspection.env`. A Cloudflare quick tunnel gives it a public `https` address, printed at the end of the installation, without opening a port. The address changes each time the tunnel restarts.

## Reproduce the results

The notebooks in `notebook/` run on Kaggle, in this order. Each one starts with its settings and reads the output of an earlier one, added as input. Kaggle's input folder contains your user name, so check the `DATASET` path in `prepare_data_kaggle.ipynb`.

| Step | Notebook | Hardware | Output |
|---|---|---|---|
| 1 | `download_datasets_kaggle.ipynb` | CPU | Public datasets. Needs a Roboflow key, stored in Kaggle Secrets |
| 2 | `check_labels_kaggle.ipynb` | CPU | Check of labels and photo names (optional) |
| 3 | `prepare_data_kaggle.ipynb` | CPU | Clean data, split by tower: `runs/p2-tower-prepare-data-v2/` |
| 4 | `finetune_yolo_kaggle.ipynb` | 2 x Tesla T4 | Training and tuning: `runs/t3-tower-yolo-train/`; final test: `runs/t5-final-test/` |
| 5 | `photos_3d_kaggle.ipynb` | CPU | Photos of the demonstration tower and their detections (optional) |
| 6 | `plan_3d_kaggle.ipynb` | CPU | 3D model, equipment positions and drawings: `runs/d2-tower-3d-plan/` |

```bash
python scripts/training_figures.py   # validation score and loss figures (LaTeX)
python scripts/plan_figure.py        # 3D result figure (HTML, to print as PDF); needs NumPy
```

## Main results

mAP@50 in %, mean and standard deviation over three seeds.

| Model | Validation (known tower) | Test (unseen tower) |
|---|---|---|
| YOLOv5su | 73.5 ± 0.3 | 56.7 ± 2.8 |
| YOLOv8s | 74.9 ± 0.9 | 56.0 ± 2.4 |
| YOLO26s | 77.5 ± 1.0 | 59.4 ± 1.0 |
| YOLO26s, tuned | 79.7 ± 0.3 | 61.1 ± 3.2 |

On a third tower (344 photos), the pipeline placed 26 components. A visual check found 6 errors: 3 repeated pieces and 3 with the wrong class (`review.csv`).

### Where the results are

| Folder | Content |
|---|---|
| `runs/t1-drone-dataset-inventory-v8/`, `runs/t1b-drone-label-check-v1/` | Comparison and check of the public datasets |
| `runs/p2-tower-prepare-data-v2/` | Final data split and the list of label corrections |
| `runs/t3-tower-yolo-train/` | Training curves and validation scores of the 16 runs, tuning, speed |
| `runs/t5-final-test/` | Scores on the unseen tower, per class and per photo, with example images |
| `runs/d1-tower-3d-photos/` | Detections on the photos of the demonstration set |
| `runs/d2-tower-3d-plan/` | 3D points, equipment list, visual check, and the 2D and 3D DXF drawings |

All tested models are listed in [`models/`](models/README.md) with their parameters; the weights of the best one are in `streamlit_app/models/best.pt`.

## Limits

- Detection was trained and tested on two towers only, and misses many RRUs on a new tower.
- Positions and sizes in the drawings were never measured on site. A technician must check every plan.
- The app draws the photographed sides of the uploaded tower in 2D. It does not run the 3D reconstruction.

## Data

The original photos are not included. The example images in `runs/t5-final-test/results/` and in the architecture figure show parts of photos.
- Detection: [Cell Tower Detection, version 1](https://universe.roboflow.com/merkutech-yulbl/cell-tower-detection) by Merkutech (MIT).
- Demonstration: [Skydio datasets](https://community.opendronemap.org/t/9234), shared by hblanken on the OpenDroneMap forum. No licence is stated: ask the author before sharing the photos.

## Licence

No licence has been chosen for this repository yet, so all rights are reserved by the authors. Training and the app use [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is under AGPL-3.0 or a paid Enterprise licence. Check these terms before distributing or selling anything built on it.
