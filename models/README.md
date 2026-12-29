# Tested models

We trained and tested 16 models for the paper. To keep the repository small, it contains the weights of the best one only: [`streamlit_app/models/best.pt`](../streamlit_app/models/best.pt) (run `YOLO26s-lr0.005_s0_86273968`, tuned YOLO26s, seed 0).

Every run has a folder here with `args.yaml`, all its training parameters as saved by Ultralytics 8.4.264.

`models.csv` compares the main parameters, the size and the validation scores of all runs, with a SHA-256 checksum of each weight file.

A folder name gives the model, the changed setting if there is one, the seed (`s0`, `s1`, `s2`) and the identifier of the data split (`86273968`). The same name is used in `runs/t3-tower-yolo-train/`.

## Parameters

All models start from COCO weights and find three classes: `antenna`, `mw` (microwave antenna) and `rru` (remote radio unit). Common settings: 100 epochs, 640-pixel images, batch of 16, SGD, initial learning rate 0.01, momentum 0.937, weight decay 0.0005. Augmentation: horizontal flip 0.5, translation 0.1, scale 0.5, HSV 0.015 / 0.7 / 0.4, and mosaic, switched off for the last 10 epochs.

| Folders | Seeds | Change from the common settings | Validation mAP@50 (%) |
|---|---|---|---|
| `YOLOv5s_s*` (YOLOv5su) | 0, 1, 2 | none | 73.5 ± 0.3 |
| `YOLOv8s_s*` | 0, 1, 2 | none | 74.9 ± 0.9 |
| `YOLO26s_s*` | 0, 1, 2 | none | 77.5 ± 1.0 |
| `YOLO26s-lr0.005_s*` (final) | 0, 1, 2 | learning rate 0.005 | 79.7 ± 0.3 |
| `YOLO26s-rot10_s0` | 0 | rotation up to 10 degrees | 74.7 |
| `YOLO26s-adamw_s0` | 0 | AdamW, learning rate 0.001 | 77.1 |
| `YOLO26s-img960_s0` | 0 | 960-pixel images, batch of 8 | 77.5 |
| `YOLO26s-medium_s0` | 0 | medium model, YOLO26m | 79.3 |

## Use the best model

```python
from ultralytics import YOLO

model = YOLO("streamlit_app/models/best.pt")
model.predict("photo.jpg", imgsz=640, conf=0.25)
```

The model learned from square tiles, not whole photos. For a full-size drone photo, use the app: it cuts the photo into tiles and joins the results.
