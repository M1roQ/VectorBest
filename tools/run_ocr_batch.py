import csv
import sys
import json
from collections import Counter
from pathlib import Path

from src.ocr import recognize_fields

EXT = {".jpg", ".jpeg", ".png"}
root = Path(sys.argv[1])
rows = []
for path in sorted(p for p in root.rglob("*") if p.suffix.lower() in EXT):
    result = recognize_fields(path)
    fields = result["fields"]
    rows.append({
        "folder": str(path.parent.relative_to(root)),
        "file": path.name,
        "status": result["status"],
        "lot": fields["lot"]["text"],
        "lot_status": fields["lot"]["status"],
        "lot_reason": fields["lot"].get("reason", ""),
        "expiry": fields["expiry"]["text"],
        "expiry_status": fields["expiry"]["status"],
        "expiry_reason": fields["expiry"].get("reason", ""),
        "name_status": fields["name"]["status"],
        "name": fields["name"].get("text", ""),
        "name_raw": str(fields["name"].get("raw_text", "")).replace("\n", "\\n"),
        "name_reason": fields["name"].get("reason", ""),
        "name_error": fields["name"].get("error", ""),
        "name_scales": json.dumps(fields["name"].get("scale_readings", {}), ensure_ascii=False),
        "lot_coverage": fields["lot"].get("coverage", ""),
        "expiry_coverage": fields["expiry"].get("coverage", ""),
        "lot_error": fields["lot"].get("error", ""),
        "expiry_error": fields["expiry"].get("error", ""),
        "lot_roi": fields["lot"].get("roi_box_xyxy", ""),
        "lot_selected": json.dumps(fields["lot"].get("selected_boxes_xywh", [])),
        "lot_extras": json.dumps(fields["lot"].get("unselected_large", [])),
        "expiry_roi": fields["expiry"].get("roi_box_xyxy", ""),
        "expiry_selected": json.dumps(fields["expiry"].get("selected_boxes_xywh", [])),
        "expiry_extras": json.dumps(fields["expiry"].get("unselected_large", [])),
        "lot_raw": fields["lot"].get("raw_text", "").replace("\n", "\\n"),
        "lot_scales": json.dumps(fields["lot"].get("scale_readings", {}), ensure_ascii=False),
        "lot_scales_agree": fields["lot"].get("scales_agree", ""),
        "expiry_raw": fields["expiry"].get("raw_text", "").replace("\n", "\\n"),
        "expiry_scales": json.dumps(fields["expiry"].get("scale_readings", {}), ensure_ascii=False),
        "expiry_scales_agree": fields["expiry"].get("scales_agree", ""),
        "expiry_reason_geom": fields["expiry"].get("reason", ""),
        "matched_name": fields["name"].get("matched_name", ""),
        "name_score": fields["name"].get("name_score", ""),
        "name_second": fields["name"].get("name_second", ""),
    })

Path("debug").mkdir(exist_ok=True)
with open("debug/ocr_batch.csv", "w", newline="", encoding="utf-8-sig") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print("images:", len(rows))
for key in ("folder", "status", "lot_status", "lot_reason", "expiry_status"):
    print(key, dict(Counter((r["folder"], r[key]) if key != "folder" else r[key] for r in rows)))