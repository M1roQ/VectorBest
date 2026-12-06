import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.ocr import ZONE_PAD, _components, _pad_box
from src.zones import detect_zones

path = Path(sys.argv[1])
image = Image.open(path).convert("RGB")
zone = detect_zones(image)["lot"]
box = _pad_box(zone["box_xyxy"], image.size, ZONE_PAD)
region = _components(image, box)
x0, y0, x1, y1 = region["box_xyxy"]
width, height = x1 - x0, y1 - y0
print("roi", region["box_xyxy"], "w,h", width, height, "otsu", region["otsu_threshold"])
for i, obj in enumerate(region["components"]):
    x, y, w, h = obj["box_xywh"]
    frame = x < .25 * width and 1.1 < w / h < 2 and h > .3 * height
    digit = .3 < w / h < 1 and .25 * height < h < .85 * height
    print(i, obj["box_xywh"], "area", obj["area"], f"w/h={w/h:.2f}", f"h/H={h/height:.2f}",
          "FRAME" if frame else "", "DIGIT" if digit else "")

scale = 4
crop = np.asarray(image.crop(tuple(region["box_xyxy"])))[:, :, ::-1].copy()
crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
for i, obj in enumerate(region["components"]):
    x, y, w, h = obj["box_xywh"]
    cv2.rectangle(crop, (x * scale, y * scale), ((x + w) * scale, (y + h) * scale), (0, 0, 255), 1)
    cv2.putText(crop, str(i), (x * scale, max(12, y * scale - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
Path("debug").mkdir(exist_ok=True)
cv2.imwrite("debug/lot_zone.png", crop)