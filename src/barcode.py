from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import zxingcpp

EXPECTED_FORMAT = zxingcpp.BarcodeFormat.Code128


def _load_image(image):
    if isinstance(image, (str, Path)):
        data = np.fromfile(str(image), dtype=np.uint8)
        decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("cannot_decode_image_file")
        return decoded
    if isinstance(image, np.ndarray):
        return image
    raise TypeError("unsupported_image_type")


def _points(position):
    try:
        corners = (
            position.top_left,
            position.top_right,
            position.bottom_right,
            position.bottom_left,
        )
        return [[int(p.x), int(p.y)] for p in corners]
    except Exception:
        return None


def _describe(item):
    return {
        "text": item.text,
        "format": str(item.format),
        "valid": bool(item.valid),
        "orientation": item.orientation,
        "points": _points(item.position),
        "is_expected_format": item.format == EXPECTED_FORMAT,
    }


FRAGMENT_MAX_AREA_RATIO = 0.25
FRAGMENT_MARGIN_RATIO = 0.05


def _bbox(item):
    points = item.get("points")
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _area(box):
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)


def _split_fragments(items):
    boxes = [_bbox(item) for item in items]
    if len(items) < 2 or any(box is None for box in boxes):
        return list(items), []

    main_index = max(range(len(items)), key=lambda i: _area(boxes[i]))
    main_box = boxes[main_index]
    main_area = _area(main_box)
    margin = FRAGMENT_MARGIN_RATIO * min(
        main_box[2] - main_box[0], main_box[3] - main_box[1]
    )

    kept = [items[main_index]]
    fragments = []
    for index, item in enumerate(items):
        if index == main_index:
            continue
        box = boxes[index]
        small = _area(box) <= FRAGMENT_MAX_AREA_RATIO * main_area
        touches = (
            box[0] <= main_box[2] + margin
            and box[2] >= main_box[0] - margin
            and box[1] <= main_box[3] + margin
            and box[3] >= main_box[1] - margin
        )
        if small and touches:
            fragments.append(item)
        else:
            kept.append(item)
    return kept, fragments


def decode_barcode(image):
    try:
        bgr = _load_image(image)
    except Exception as exc:
        return {
            "status": "barcode_error",
            "reason": "image_load_failed",
            "error": f"{type(exc).__name__}: {exc}",
            "barcodes": [],
            "text": None,
        }

    try:
        found = zxingcpp.read_barcodes(bgr)
    except Exception as exc:
        return {
            "status": "barcode_error",
            "reason": "decoder_failed",
            "error": f"{type(exc).__name__}: {exc}",
            "barcodes": [],
            "text": None,
        }

    barcodes = [_describe(item) for item in found]
    if not barcodes:
        return {
            "status": "barcode_not_found",
            "reason": "no_barcode_detected",
            "barcodes": [],
            "text": None,
        }

    valid_all = [b for b in barcodes if b["valid"]]
    valid, fragments = _split_fragments(valid_all)
    accepted = [b for b in valid if b["is_expected_format"]]

    if len(valid) == 1 and len(accepted) == 1:
        return {
            "status": "barcode_decoded",
            "reason": None,
            "barcodes": barcodes,
            "text": accepted[0]["text"],
            "ignored_fragments": fragments,
            "warnings": ["fragment_ignored"] if fragments else [],
        }

    if not accepted:
        reason = "no_valid_code128"
    elif len(valid) > 1:
        reason = "multiple_valid_barcodes"
    else:
        reason = "unexpected_result"

    return {
        "status": "barcode_requires_review",
        "reason": reason,
        "barcodes": barcodes,
        "text": None,
    }
