import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.zones import detect_zones

out = Path("debug/overlays")
out.mkdir(parents=True, exist_ok=True)
colors = {"lot": (0, 0, 255), "expiry": (0, 160, 0), "name": (255, 0, 0)}
for arg in sys.argv[1:]:
    path = Path(arg)
    image = Image.open(path).convert("RGB")
    zones = detect_zones(image)
    canvas = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    print(path.name, image.size)
    for field, zone in zones.items():
        x0, y0, x1, y1 = zone["box_xyxy"]
        gaps = (x0, y0, image.width - x1, image.height - y1)
        print(f"  {field} conf={zone['confidence']} box={zone['box_xyxy']} gap_l,t,r,b={gaps}")
        cv2.rectangle(canvas, (x0, y0), (x1, y1), colors[field], 2)
        cv2.putText(canvas, field, (x0, max(15, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[field], 2)
    cv2.imwrite(str(out / (path.stem + ".png")), canvas)