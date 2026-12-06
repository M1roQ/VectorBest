import sys
from pathlib import Path

from src.ocr import recognize_fields

root = Path(sys.argv[1])
fields = sys.argv[2].split(",")
index = {p.name: p for p in root.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
for prefix in sys.argv[3:]:
    path = next(p for n, p in index.items() if n.startswith(prefix))
    result = recognize_fields(path)
    print(prefix)
    for field in fields:
        item = result["fields"][field]
        print("  ", field, item.get("status"), repr(item.get("text")), item.get("scale_readings"), item.get("reason"))