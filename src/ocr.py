import argparse
import json
import re
from pathlib import Path


import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps
from src.zones import detect_zones
from collections import Counter

import difflib

EXPECTED_NAMES = ["ФСБ-Т ×25", "Стоп-реагент", "ТМБ (концентрат)", "ТМБ, концентрат"]
NAME_MIN_SCORE = 0.85
NAME_MIN_MARGIN = 0.05
_LOOKALIKE = str.maketrans({"T": "Т", "M": "М", "B": "Б", "C": "С", "@": "Ф", "X": "×", "\u0425": "×",
                            "A": "А", "E": "Е", "H": "Н", "K": "К", "O": "О", "P": "Р"})


FIELD_CONFIGS = {
    "name": {"config": "--psm 6"},
    "lot": {"config": "--psm 8 -c tessedit_char_whitelist=0123456789"},
    "expiry": {"config": "--psm 7 -c tessedit_char_whitelist=0123456789-"},
}
ALGORITHM_VERSION = "zones_generic_v9"
OCR_SCALES = (1, 2, 3, 4)
LOT_VOTE_SCALES = (2, 3, 4)
PRIMARY_SCALE = 2
ZONE_PAD_X = 0.04
ZONE_PAD_Y = 0.15
MIN_PAD_PX = 6


def _norm_name(text):
    return re.sub(r"[^А-ЯЁ0-9×,()\-]", "", text.upper().translate(_LOOKALIKE))


def _match_name(text):
    value = _norm_name(text)
    scored = sorted(((difflib.SequenceMatcher(None, value, _norm_name(name)).ratio(), name)
                     for name in EXPECTED_NAMES), reverse=True)
    return scored[0][1], scored[0][0], scored[1][0]


class GeometryReviewError(ValueError):
    pass



def _pad_box(box, size, fraction_x, fraction_y):
    x0, y0, x1, y1 = box
    px = max(MIN_PAD_PX, round((x1-x0)*fraction_x))
    py = max(MIN_PAD_PX, round((y1-y0)*fraction_y))
    return (max(0, x0-px), max(0, y0-py), min(size[0], x1+px), min(size[1], y1+py))



def _components(image, box):
    box = tuple(box)
    crop = image.crop(box).convert("L")
    threshold, binary = cv2.threshold(np.asarray(crop), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    objects = []
    for label in range(1, count):
        x, y, w, h, area = map(int, stats[label])
        if area >= 8:
            objects.append({"label": label, "box_xywh": [x, y, w, h], "area": area,
                            "touches_border": x == 0 or y == 0 or x+w == crop.width or y+h == crop.height})
    objects.sort(key=lambda item: item["box_xywh"][0])
    return {"box_xyxy": list(box), "otsu_threshold": float(threshold), "components": objects}


def _clean_name_crop(image, zone_box):
    gray = np.asarray(image.crop(zone_box).convert("L"))
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    height, width = binary.shape
    keep = np.zeros_like(binary)
    for label in range(1, count):
        x, y, w, h, area = map(int, stats[label])
        touches_vertical = y == 0 or y+h == height
        thin_line = w > .6*width and h < .2*height
        if area >= 8 and not touches_vertical and not thin_line:
            keep[labels == label] = 255
    return Image.fromarray(255 - keep)


def _read_name(image, zone_box, config, timeout):
    variants = (image.crop(zone_box).convert("L"), _clean_name_crop(image, zone_box))
    best = None
    for base in variants:
        for scale in (1, 2, 3):
            big = base.resize((base.width*scale, base.height*scale), Image.Resampling.LANCZOS)
            big = ImageOps.expand(big, border=20, fill=255)
            for psm in (config, "--psm 4"):
                raw = pytesseract.image_to_string(big, lang="rus+eng", config=psm, timeout=timeout)
                name, score, second = _match_name(raw)
                if best is None or score > best[1]:
                    best = (raw, score, name, second)
                if best[1] >= .95:
                    return best
    return best


def _select(region, field):
    x0, y0, x1, y1 = region["box_xyxy"]
    width, height = x1-x0, y1-y0
    objects = region["components"]
    frame_right = 0
    frame_found = False
    frame_labels = set()
    if field == "lot":
        frames = []
        for obj in objects:
            x, y, w, h = obj["box_xywh"]
            if x < .25*width and 1.1 < w/h < 2 and h > .3*height:
                frames.append(obj)
        if len(frames) > 1:
            raise GeometryReviewError("lot_frame_not_unique")
        if frames:
            x, y, w, h = frames[0]["box_xywh"]
            frame_right = x+w
            frame_found = True
            frame_labels = {frames[0]["label"]}
    candidates = []
    for obj in objects:
        x, y, w, h = obj["box_xywh"]
        if x >= frame_right and .3 < w/h < 1 and .25*height < h < .85*height:
            candidates.append(obj)
    if not candidates:
        raise GeometryReviewError("no_digit_like_components")
    median = float(np.median([obj["box_xywh"][3] for obj in candidates]))
    selected = [obj for obj in candidates if .85*median <= obj["box_xywh"][3] <= 1.15*median]
    if not selected:
        raise GeometryReviewError("no_selected_components")
    selected.sort(key=lambda obj: obj["box_xywh"][0])
    selected_labels = {obj["label"] for obj in selected}
    extras = [obj for obj in objects
              if obj["label"] not in selected_labels
              and obj["label"] not in frame_labels
              and obj["box_xywh"][3] >= .5*median]
    return selected, median, frame_found, extras



def _recognize_numeric(image, field, settings, zone_box, timeout, raw_zone=None):
    region = _components(image, zone_box)
    item = {"raw_text": "", "text": "", "status": "geometry_requires_review",
            "geometry_status": "requires_review", "config": settings["config"],
            "roi_box_xyxy": region["box_xyxy"], "otsu_threshold": region["otsu_threshold"]}
    try:
        selected, median, frame_found, extras = _select(region, field)
    except GeometryReviewError as error:
        item["reason"] = str(error)
        return item
    ox, oy, _, _ = region["box_xyxy"]
    pad = max(4, round(.15*median))
    left = ox + min(obj["box_xywh"][0] for obj in selected)
    top = oy + min(obj["box_xywh"][1] for obj in selected)
    right = ox + max(obj["box_xywh"][0]+obj["box_xywh"][2] for obj in selected)
    bottom = oy + max(obj["box_xywh"][1]+obj["box_xywh"][3] for obj in selected)
    box = (max(0, left-pad), max(0, top-pad), min(image.width, right+pad), min(image.height, bottom+pad))
    border = any(obj["touches_border"] for obj in selected)
    flag_extras = bool(extras) and field == "lot"
    item.update({"box_xyxy": list(box), "selected_labels": [obj["label"] for obj in selected],
                 "selected_count": len(selected), "source_components_touch_roi_border": border,
                 "frame_found": frame_found,
                 "unselected_large_labels": [obj["label"] for obj in extras],
                                  "geometry_status": "requires_review" if (border or flag_extras) else "candidate_selected"})
    if border:
        item["reason"] = "selected_component_touches_source_roi_border"
    elif flag_extras:
        item["reason"] = "unselected_large_component"
    base = image.crop(box).convert("L")
    readings = {}
    for scale in OCR_SCALES:
        big = base.resize((base.width*scale, base.height*scale), Image.Resampling.LANCZOS)
        big = ImageOps.expand(big, border=20, fill=255)
        readings[scale] = pytesseract.image_to_string(big, lang="rus+eng", config=settings["config"], timeout=timeout)
    raw = readings[PRIMARY_SCALE]
    stripped = [value.strip() for value in readings.values()]
    if field == "lot":
        voting = [readings[scale].strip() for scale in LOT_VOTE_SCALES]
        non_empty = [value for value in voting if value]
        scales_agree = len(non_empty) >= len(voting) - 1 and len(set(non_empty)) == 1
        top = non_empty[0] if non_empty else ""
    else:
        top, votes = Counter(stripped).most_common(1)[0]
        scales_agree = bool(top) and votes >= len(stripped) - 1
    text = top if scales_agree else raw.strip()
    pattern = r"[0-9]+" if field == "lot" else r"[0-9]{4}-(?:0[1-9]|1[0-2])"
    matched = scales_agree and bool(re.fullmatch(pattern, text))
    item.update({"raw_text": raw, "text": text,
                "scale_readings": {str(scale): value.strip() for scale, value in readings.items()},
                "scales_agree": scales_agree,
                "selected_boxes_xywh": [obj["box_xywh"] for obj in selected],
                "unselected_large": [{"box_xywh": obj["box_xywh"], "area": obj["area"],
                                    "touches_border": obj["touches_border"]} for obj in extras],
                "status": "format_matched" if matched else "text_requires_review"})
    return item


def recognize_fields(image_path, family=None, timeout=30):
    path = Path(image_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    output = {"image": str(path), "family": family, "language": "rus+eng",
              "algorithm_version": ALGORITHM_VERSION, "fields": {}}
    with Image.open(path) as source:
        image = source.convert("RGB")
    zones = detect_zones(image)
    output["zones"] = zones
    for field, settings in FIELD_CONFIGS.items():
        zone = zones.get(field)
        if zone is None:
            output["fields"][field] = {
                "raw_text": "", "text": "", "status": "zone_not_found",
                "geometry_status": "requires_review", "reason": "zone_not_detected"}
            continue
        zone_box = _pad_box(zone["box_xyxy"], image.size, ZONE_PAD_X, ZONE_PAD_Y)
        try:
            if field == "name":
                raw, score, best_name, second = _read_name(image, zone_box, settings["config"], timeout)
                accepted = score >= NAME_MIN_SCORE and score - second >= NAME_MIN_MARGIN
                if not raw.strip():
                    name_status = "no_text_recognized"
                else:
                    name_status = "name_matched" if accepted else "text_requires_review"
                item = {"raw_text": raw, "text": raw.strip(), "box_xyxy": list(zone_box),
                        "config": settings["config"], "status": name_status,
                        "matched_name": best_name if accepted else "",
                        "name_score": round(score*100), "name_second": round(second*100)}
            else:
                item = _recognize_numeric(image, field, settings, zone_box, timeout, zone["box_xyxy"])
        except Exception as error:
            item = {"raw_text": "", "text": "", "status": "processing_error",
                    "error": f"{type(error).__name__}: {error}"}
        item["zone_confidence"] = zone["confidence"]
        output["fields"][field] = item
    fields = output["fields"]
    needs_review = any(
            item["status"] not in ("name_matched", "format_matched")
        or item.get("geometry_status") == "requires_review"
        for item in fields.values()
    )
    output["status"] = "ocr_requires_review" if needs_review else "ocr_completed"
    return output



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--family", default=None)
    args = parser.parse_args()
    print(json.dumps(recognize_fields(args.image, args.family), ensure_ascii=False, indent=2))



if __name__ == "__main__":
    main()