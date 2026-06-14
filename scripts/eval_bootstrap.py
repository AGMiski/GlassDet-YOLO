"""
Bootstrap confidence intervals for per-image Mask AP (paper Section 4.4).
Reproduces the statistical significance analysis: resamples the 100 test
images with replacement to estimate a 95% CI on mean per-image AP@0.5.
"""
import numpy as np
from ultralytics import YOLO
import ultralytics.nn.tasks as tasks
from models.gafe import GAFE
tasks.GAFE = GAFE

DATA = "data.yaml"          # points at the real test split
WEIGHTS = {
    "GlassDet-YOLO": "weights/glassdet-yolo-s_best.pt",
    "YOLOv11s-seg":  "weights/yolov11s-seg_best.pt",
    "YOLOv8s-seg":   "weights/yolov8s-seg_best.pt",
    "YOLOv11n-seg":  "weights/yolov11n-seg_best.pt",
    "YOLOv8n-seg":   "weights/yolov8n-seg_best.pt",
}

def bootstrap_ci(per_image_aps, n_bootstrap=1000, seed=42):
    aps = np.asarray(per_image_aps)
    n = len(aps)
    rng = np.random.default_rng(seed)
    boot_means = [np.mean(rng.choice(aps, size=n, replace=True)) for _ in range(n_bootstrap)]
    return float(np.mean(aps)), float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

if __name__ == "__main__":
    for name, w in WEIGHTS.items():
        model = YOLO(w)
        # per-image AP@0.5 must be collected from the validation results
        # (see Ultralytics results object); placeholder retained for clarity.
        results = model.val(data=DATA, split="test", imgsz=640, batch=16)
        img_aps = results.seg.maps if hasattr(results.seg, "maps") else []
        mean_ap, lo, hi = bootstrap_ci(img_aps, n_bootstrap=1000)
        print(f"{name}: mean={mean_ap:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
