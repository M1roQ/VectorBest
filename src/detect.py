import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO


PROJ = Path(__file__).resolve().parents[1]
DETECTOR = (
    PROJ / "runs/detect/yolo11n_labels_det_v2_run1"
    / "weights/best.pt"
)

CONF = 0.5
EDGE_PX = 3
EDGE_FRAC = 0.01
MIN_WIDTH_FRAC = 0.2
FULL_WIDTH_FRAC = 0.5


def clamp_box(x1, y1, x2, y2, w, h):
    return (
        max(0, int(round(x1))),
        max(0, int(round(y1))),
        min(w, int(round(x2))),
        min(h, int(round(y2))),
    )


def crop_status(box, w, h):
    x1, y1, x2, y2 = box
    width_frac = (x2 - x1) / w
    ex = max(EDGE_PX, int(w * EDGE_FRAC))
    ey = max(EDGE_PX, int(h * EDGE_FRAC))

    touches = (
        x1 <= EDGE_PX or y1 <= EDGE_PX
        or x2 >= w - EDGE_PX or y2 >= h - EDGE_PX
    )
    near = (
        x1 <= ex or y1 <= ey
        or x2 >= w - ex or y2 >= h - ey
    )

    if touches:
        return "review", "touches_edge"
    if width_frac < MIN_WIDTH_FRAC:
        return "review", "too_small"
    if near and width_frac < FULL_WIDTH_FRAC:
        return "review", "near_edge"
    return "candidates", "ok_near_edge" if near else "ok"


def save_png(path, image):
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Cannot encode crop: {path}")
    buffer.tofile(str(path))


class LabelDetector:
    def __init__(self, device=None, weights=None, conf=None, imgsz=None):
        self.weights = Path(weights) if weights else DETECTOR
        if not self.weights.is_file():
            raise FileNotFoundError(self.weights)

        self.device = device
        self.conf = CONF if conf is None else conf
        self.imgsz = 640 if imgsz is None else imgsz
        self.model = YOLO(str(self.weights))

    def predict(self, image_path, output_dir):
        image_path = Path(image_path).resolve()
        output_dir = Path(output_dir).resolve()

        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        if output_dir.exists():
            raise FileExistsError(output_dir)

        kwargs = {
            "source": str(image_path),
            "conf": self.conf,
            "imgsz": self.imgsz,
            "save": False,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device

        result = self.model.predict(**kwargs)[0]
        image = result.orig_img
        h, w = result.orig_shape

        detections = sorted(
            zip(
                result.boxes.xyxy.cpu().numpy().tolist(),
                result.boxes.conf.cpu().numpy().tolist(),
                result.boxes.cls.cpu().numpy().tolist(),
            ),
            key=lambda item: item[0][0],
        )

        output_dir.mkdir(parents=True)
        crops = []
        invalid_boxes = 0

        for crop_id, (raw_box, confidence, class_id) in enumerate(
            detections, start=1
        ):
            box = clamp_box(*raw_box, w, h)
            x1, y1, x2, y2 = box

            if x2 <= x1 or y2 <= y1:
                invalid_boxes += 1
                continue

            status, reason = crop_status(box, w, h)
            folder = output_dir / status
            folder.mkdir(exist_ok=True)

            crop_path = folder / (
                f"{image_path.stem}_c{crop_id:02d}.png"
            )
            save_png(crop_path, image[y1:y2, x1:x2])

            crops.append({
                "crop_id": crop_id,
                "box_xyxy": list(box),
                "detector_confidence": float(confidence),
                "detector_class_id": int(class_id),
                "status": status,
                "reason": reason,
                "crop_type": "tight",
                "crop_path": str(crop_path),
            })

        n_candidates = sum(
            crop["status"] == "candidates" for crop in crops
        )
        n_review = sum(
            crop["status"] == "review" for crop in crops
        )

        output = {
            "image": str(image_path),
            "detector": str(self.weights),
            "conf_threshold": self.conf,
            "imgsz": self.imgsz,
            "n_candidates": n_candidates,
            "n_review": n_review,
            "n_invalid_boxes": invalid_boxes,
            "no_candidate": n_candidates == 0,
            "multiple_candidates": n_candidates > 1,
            "crops": crops,
        }

        (output_dir / "detection.json").write_text(
            json.dumps(output, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output


def main():
    parser = argparse.ArgumentParser(
        description="Detect labels and save tight crops."
    )
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()

    detector = LabelDetector(device=args.device)
    output = detector.predict(args.image, args.output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()