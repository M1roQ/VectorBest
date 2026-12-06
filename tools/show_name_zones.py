import sys
from pathlib import Path
from PIL import Image, ImageDraw

from src.zones import detect_zones
from src.ocr import _pad_box, ZONE_PAD_X, ZONE_PAD_Y

root = Path(sys.argv[1])
prefixes = sys.argv[2:]
index = {p.name: p for p in root.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
tiles = []
for prefix in prefixes:
    path = next(p for n, p in index.items() if n.startswith(prefix))
    image = Image.open(path).convert("RGB")
    zone = detect_zones(image).get("name")
    if zone:
        box = _pad_box(zone["box_xyxy"], image.size, ZONE_PAD_X, ZONE_PAD_Y)
        ImageDraw.Draw(image).rectangle(box, outline="red", width=4)
    image.thumbnail((520, 360))
    tiles.append((prefix, image))
rows = (len(tiles) + 1) // 2
sheet = Image.new("RGB", (1040, rows*390), "white")
draw = ImageDraw.Draw(sheet)
for i, (title, tile) in enumerate(tiles):
    x, y = (i % 2)*520, (i // 2)*390
    draw.text((x+5, y+5), title, fill="black")
    sheet.paste(tile, (x+5, y+25))
Path("debug").mkdir(exist_ok=True)
sheet.save("debug/name_zones.png")
print(len(tiles), "tiles")