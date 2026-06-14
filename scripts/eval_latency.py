"""
End-to-end latency and video throughput (paper Section 4.7).
Measures steady-state per-frame latency (decode, preprocess, inference, NMS,
mask post-processing) over the real test images, plus sustained FPS on a
24 fps conveyor video. Run once per GPU; values are steady-state after warmup.
"""
import time
import cv2
from pathlib import Path
from ultralytics import YOLO
import ultralytics.nn.tasks as tasks
from models.gafe import GAFE
tasks.GAFE = GAFE

IMAGES = sorted(Path("dataset/test/images").glob("*"))
VIDEO  = "conveyor.mp4"
WEIGHTS = {
    "GlassDet-YOLO": "weights/glassdet-yolo-s_best.pt",
    "YOLOv11s-seg":  "weights/yolov11s-seg_best.pt",
    "YOLOv8s-seg":   "weights/yolov8s-seg_best.pt",
    "YOLOv11n-seg":  "weights/yolov11n-seg_best.pt",
    "YOLOv8n-seg":   "weights/yolov8n-seg_best.pt",
}

def benchmark(w):
    m = YOLO(w)
    imgs = [str(p) for p in IMAGES]
    for p in imgs[:40]: m.predict(p, imgsz=640, verbose=False)   # deep warmup
    for p in imgs:      m.predict(p, imgsz=640, verbose=False)   # settle
    t0 = time.time()
    for p in imgs: m.predict(p, imgsz=640, verbose=False)
    e2e = (time.time() - t0) * 1000 / len(imgs)
    cap = cv2.VideoCapture(VIDEO); n = 0; t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok: break
        m.predict(frame, imgsz=640, verbose=False); n += 1
    fps = n / (time.time() - t0); cap.release()
    return e2e, fps

if __name__ == "__main__":
    for name, w in WEIGHTS.items():
        e2e, fps = benchmark(w)
        print(f"{name:15s} end-to-end={e2e:.2f} ms   video={fps:.1f} FPS")
