"""
Optimizer sensitivity analysis (paper Section 4.5).
Retrains GlassDet-YOLO and the two strongest baselines under the Ultralytics
default settings (SGD, lr0=0.01) and compares against the unified AdamW
protocol (lr0=0.001) on both the real and synthetic test sets.
"""
from ultralytics import YOLO
import ultralytics.nn.tasks as tasks
from models.gafe import GAFE
tasks.GAFE = GAFE

DATA_REAL, DATA_SYNTH = "data_real.yaml", "data_synth.yaml"
MODELS = {
    "GlassDet-YOLO": "models/glassdet-yolo-s.yaml",
    "YOLOv8s-seg":   "yolov8s-seg.pt",
    "YOLOv11s-seg":  "yolov11s-seg.pt",
}
OPTIMIZERS = {"AdamW": dict(optimizer="AdamW", lr0=0.001),
              "SGD":   dict(optimizer="SGD",   lr0=0.01)}

def run(model_src, opt_kwargs, name):
    m = YOLO(model_src, task="segment").load("yolo11s-seg.pt")
    m.train(data=DATA_REAL, epochs=150, batch=16, imgsz=640, seed=0,
            name=name, **opt_kwargs)
    real  = m.val(data=DATA_REAL,  split="test", imgsz=640).seg.map50
    synth = m.val(data=DATA_SYNTH, split="test", imgsz=640).seg.map50
    return real, synth

if __name__ == "__main__":
    for mname, src in MODELS.items():
        for oname, okw in OPTIMIZERS.items():
            r, s = run(src, okw, f"{mname}_{oname}")
            print(f"{mname:15s} {oname:5s} real={r:.4f} synth={s:.4f}")
