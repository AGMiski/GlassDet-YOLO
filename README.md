# GlassDet-YOLO

Code, configurations, and trained weights for the paper:
**"GlassDet-YOLO: Glass-Aware Feature Enhancement for Real-Time Broken Glass
Fragment Segmentation in Recycling Streams."**

GlassDet-YOLO integrates a Glass-Aware Feature Enhancement (GAFE) module into
YOLOv11s-seg at only 1.3% parameter overhead, improving the segmentation of
transparent and semi-transparent broken glass fragments.

## Repository structure
- `models/gafe.py` — the GAFE module.
- `models/glassdet-yolo-s.yaml` — the GlassDet-YOLO-s architecture (GAFE at
  layer 11; the P5 concat at layer 22 references it).
- `configs/` — training hyperparameters (paper Tables 4 and 5).
- `scripts/` — evaluation scripts for the bootstrap significance, split
  integrity, optimizer sensitivity, component ablation, and latency experiments.
- `splits/` — train/test manifests and the flagged same-scene image lists used
  in the split integrity analysis.
- `weights/` — trained weights for GlassDet-YOLO and the YOLO-family baselines
  (YOLOv8-seg, YOLOv11-seg). Mask R-CNN and FastSAM appear in the paper as
  reference baselines and are not redistributed here; FastSAM is evaluated
  zero-shot from its public checkpoint, and Mask R-CNN follows the standard
  Detectron2 configuration described in the paper.

## Dataset
Real images: https://www.kaggle.com/datasets/burakyasinartiran/brokenglasspiecesdetection
Synthetic images: https://www.kaggle.com/datasets/amiski/synthetic-broken-glass-on-conveyor-belt/data

## Usage
```python
from ultralytics import YOLO
import ultralytics.nn.tasks as tasks
from models.gafe import GAFE
tasks.GAFE = GAFE                      # register the block

model = YOLO("models/glassdet-yolo-s.yaml", task="segment").load("yolo11s-seg.pt")
model.train(data="data.yaml", optimizer="AdamW", lr0=0.001,
            epochs=150, batch=16, imgsz=640, seed=0)
```

## Environment
PyTorch 2.10, CUDA 12.8, Ultralytics 8.4.14 (see `requirements.txt`).

## Citation
If you use this code, please cite the paper (citation to be added on publication).
