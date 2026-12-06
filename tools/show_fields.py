import sys
from pathlib import Path
from PIL import Image, ImageDraw

from src.ocr import recognize_fields

root = Path(sys.argv[1])
prefixes = sys.argv[2:]
index = {p.name: p for p in root.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
tiles = []
for prefix in prefixes:
    path = next(p for n, p in index.items() if n.startswith(prefix))
    result = recognize_fields(path)
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    width = max(3, image.width // 200)
    caption = [prefix[:12]]
    for field, color in (("lot", "blue"), ("expiry", "green")):
        item = result["fields"][field]
        if item.get("box_xyxy"):
            draw.rectangle(item["box_xyxy"], outline=color, width=width)
        caption.append(f"{field}={item.get('text')}")
    image.thumbnail((520, 360))
    tiles.append((" ".join(caption), image))
rows = (len(tiles) + 1) // 2
sheet = Image.new("RGB", (1040, rows*390), "white")
draw = ImageDraw.Draw(sheet)
for i, (title, tile) in enumerate(tiles):
    x, y = (i % 2)*520, (i // 2)*390
    draw.text((x+5, y+5), title, fill="black")
    sheet.paste(tile, (x+5, y+25))
Path("debug").mkdir(exist_ok=True)
sheet.save("debug/field_boxes.png")