import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageOps


def select_components(region, field):
    x0, y0, x1, y1 = region["box_xyxy"]
    width, height = x1 - x0, y1 - y0
    components = region["components"]
    frame_right = 0
    if field == "lot":
        frames = []
        for component in components:
            x, y, w, h = component["box_xywh"]
            if x < 0.25 * width and 1.1 < w / h < 2 and h > 0.3 * height:
                frames.append(component)
        if len(frames) != 1:
            raise ValueError("lot_frame_not_unique")
        x, y, w, h = frames[0]["box_xywh"]
        frame_right = x + w

    candidates = []
    for component in components:
        x, y, w, h = component["box_xywh"]
        if x >= frame_right and 0.3 < w / h < 1 and 0.25 * height < h < 0.85 * height:
            candidates.append(component)
    if not candidates:
        raise ValueError("no_digit_like_components")
    median_height = float(np.median([c["box_xywh"][3] for c in candidates]))
    selected = [c for c in candidates if 0.85 * median_height <= c["box_xywh"][3] <= 1.15 * median_height]
    selected.sort(key=lambda c: c["box_xywh"][0])
    return selected, median_height


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--components", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = json.loads(args.components.read_text(encoding="utf-8-sig"))
    if not records:
        raise ValueError("empty_components_file")
    for record in records:
        if not (args.images / record["file"]).is_file():
            raise FileNotFoundError(args.images / record["file"])
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    tiles = {"lot": [], "expiry": []}
    for record in records:
        path = args.images / record["file"]
        with Image.open(path) as source:
            image = source.convert("RGB")
        result = {"file": path.name, "experiment": "v5_component_boxes", "fields": {}}
        print(f"\n{record['index']}/{len(records)} | {path.name}")
        for field in ("lot", "expiry"):
            item = {"status": "processing_error", "text": "", "raw_text": "", "error": ""}
            tile = Image.new("RGB", (640, 215), "white")
            try:
                region = record["regions"][field]
                selected, median_height = select_components(region, field)
                ox, oy, _, _ = region["box_xyxy"]
                pad = max(4, round(0.15 * median_height))
                left = ox + min(c["box_xywh"][0] for c in selected)
                top = oy + min(c["box_xywh"][1] for c in selected)
                right = ox + max(c["box_xywh"][0] + c["box_xywh"][2] for c in selected)
                bottom = oy + max(c["box_xywh"][1] + c["box_xywh"][3] for c in selected)
                box = (max(0, left-pad), max(0, top-pad), min(image.width, right+pad), min(image.height, bottom+pad))
                crop = ImageOps.grayscale(image.crop(box))
                crop = crop.resize((crop.width*2, crop.height*2), Image.Resampling.LANCZOS)
                crop = ImageOps.expand(crop, border=20, fill=255)
                crop.save(args.output / f"{path.stem}_{field}_selected.png")
                psm = 8 if field == "lot" else 7
                whitelist = "0123456789" if field == "lot" else "0123456789-"
                raw = pytesseract.image_to_string(crop, lang="rus+eng", config=f"--psm {psm} -c tessedit_char_whitelist={whitelist}", timeout=30)
                text = raw.strip()
                pattern = r"[0-9]+" if field == "lot" else r"[0-9]{4}-(?:0[1-9]|1[0-2])"
                border = any(c["touches_border"] for c in selected)
                item.update({"raw_text": raw, "text": text, "selected_labels": [c["label"] for c in selected], "selected_count": len(selected), "box_xyxy": list(box), "source_components_touch_roi_border": border, "psm": psm, "status": "format_matched" if re.fullmatch(pattern, text) else "text_requires_review", "geometry_status": "requires_review" if border else "candidate_selected"})
                preview = ImageOps.contain(crop.convert("RGB"), (620, 170))
                tile.paste(preview, (10, 35))
            except Exception as error:
                item["error"] = f"{type(error).__name__}: {error}"
            ImageDraw.Draw(tile).text((10, 7), f"{record['index']:02d} | {field} | {item['text']!r} | {item['status']}", fill="black")
            tiles[field].append(tile)
            result["fields"][field] = item
            rows.append({"file": path.name, "field": field, "text": item["text"], "status": item["status"], "geometry_status": item.get("geometry_status", "requires_review"), "error": item["error"]})
            print(f"  {field}: {item['text']!r} | status={item['status']} | geometry={item.get('geometry_status', 'requires_review')}")
            if item["error"]:
                print(" ", item["error"])
        (args.output / f"{path.stem}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for field, items in tiles.items():
        sheet = Image.new("RGB", (1280, 215*((len(items)+1)//2)), "white")
        for position, tile in enumerate(items):
            sheet.paste(tile, ((position%2)*640, (position//2)*215))
        sheet.save(args.output / f"{field}_contact_sheet.png")
    print("\nImages processed:", len(records))
    for status in ("format_matched", "text_requires_review", "processing_error"):
        print(status + ":", sum(row["status"] == status for row in rows))
    print("Saved:", args.output)


if __name__ == "__main__":
    main()