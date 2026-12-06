from functools import lru_cache
from pathlib import Path

from ultralytics import YOLO

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "zones_v1.pt"
CONF_THRESHOLD = 0.5
IMGSZ = 640


@lru_cache(maxsize=1)
def _model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    return YOLO(str(MODEL_PATH))


def detect_zones(image):
    result = _model().predict(image, conf=CONF_THRESHOLD, imgsz=IMGSZ, verbose=False)[0]
    zones = {}
    for xyxy, cls, conf in zip(
        result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()
    ):
        name = result.names[int(cls)]
        if name not in zones or conf > zones[name]["confidence"]:
            zones[name] = {"box_xyxy": [round(v) for v in xyxy], "confidence": round(conf, 3)}
    return zones