import csv
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw

csv_path = Path("debug/ocr_batch_train.csv")
root = Path("datasets/label_families_v1/train")
rows = [r for r in csv.DictReader(open(csv_path, encoding="utf-8-sig")) if r["status"] == "ocr_completed"]
counts = Counter((r["folder"], r["lot"], r["expiry"]) for r in rows)
rare = [r for r in rows if counts[(r["folder"], r["lot"], r["expiry"])] <= 1]
index = {p.name: p for p in root.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
cell_w, cell_h = 520, 180
cols = 2
sheet = Image.new("RGB", (cols*cell_w, ((len(rare)+cols-1)//cols)*cell_h), "white")
draw = ImageDraw.Draw(sheet)
for i, r in enumerate(rare):
    img = Image.open(index[r["file"]]).convert("RGB")
    img.thumbnail((cell_w-10, cell_h-30))
    x, y = (i % cols)*cell_w, (i // cols)*cell_h
    sheet.paste(img, (x+5, y+25))
    draw.text((x+5, y+5), f'{r["folder"]}  lot={r["lot"]}  exp={r["expiry"]}  {r["file"][:28]}', fill="black")
Path("debug").mkdir(exist_ok=True)
sheet.save("debug/rare_train.png")
print(len(rare), "rare rows")