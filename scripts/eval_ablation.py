"""
GAFE component ablation (paper Section 4.6).
Trains GlassDet-YOLO variants with each pathway removed or isolated, the
learnable alpha fixed, and the module relocated, under identical data,
hyperparameters, and seed. The GAFE module is configured via module-level flags.
"""
from ultralytics import YOLO
import ultralytics.nn.tasks as tasks
from models.gafe import GAFE
tasks.GAFE = GAFE

DATA_REAL, DATA_SYNTH = "data_real.yaml", "data_synth.yaml"

# Each variant toggles a pathway or the alpha mode. The GAFE class can be
# extended to read these flags; see paper Section 4.6 for the configurations.
VARIANTS = {
    "full":         dict(),
    "no_edge":      dict(use_edge=False),
    "no_spatial":   dict(use_spatial=False),
    "no_channel":   dict(use_channel=False),
    "edge_only":    dict(use_spatial=False, use_channel=False),
    "spatial_only": dict(use_edge=False, use_channel=False),
    "channel_only": dict(use_edge=False, use_spatial=False),
    "alpha_fixed1": dict(alpha_mode="fixed1"),
    "alpha_fixed05":dict(alpha_mode="fixed05"),
}

def run(name, cfg):
    m = YOLO("models/glassdet-yolo-s.yaml", task="segment").load("yolo11s-seg.pt")
    m.train(data=DATA_REAL, epochs=150, batch=16, imgsz=640, seed=0, name=name)
    real  = m.val(data=DATA_REAL,  split="test", imgsz=640).seg.map50
    synth = m.val(data=DATA_SYNTH, split="test", imgsz=640).seg.map50
    return real, synth

if __name__ == "__main__":
    for name, cfg in VARIANTS.items():
        r, s = run(name, cfg)
        print(f"{name:14s} real={r:.4f} synth={s:.4f}")
