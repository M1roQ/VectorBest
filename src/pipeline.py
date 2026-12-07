import argparse
import json
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

if __package__:
    from .anomaly import AnomalyChecker, SUPPORTED
    from .barcode import decode_barcode
    from .ocr import recognize_fields
else:
    from anomaly import AnomalyChecker, SUPPORTED
    from barcode import decode_barcode
    from ocr import recognize_fields

BARCODE_FAMILIES = {"stop_barcode"}


PROJ = Path(__file__).resolve().parents[1]
CLASSIFIER = (
    PROJ / "runs/classify/runs/classify"
    / "family_v1-2/weights/best.pt"
)


def classification_image(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        scale = 448 / max(image.size)
        image = image.resize(
            (
                max(1, round(image.width * scale)),
                max(1, round(image.height * scale)),
            ),
            Image.Resampling.BICUBIC,
        )

    canvas = Image.new("RGB", (448, 448), (114, 114, 114))
    canvas.paste(
        image,
        (
            (448 - image.width) // 2,
            (448 - image.height) // 2,
        ),
    )
    return canvas


def build_verdict(output):
    reasons = []
    anomaly = output.get("anomaly")
    if anomaly is None or anomaly.get("status") != "checked":
        reasons.append("anomaly_not_checked")
    elif (
        not anomaly.get("threshold_validated", True)
        and anomaly.get("pred_bad") == 1
    ):
        reasons.append("anomaly_over_unvalidated_threshold")
    ocr = output.get("ocr")
    if ocr is None:
        reasons.append("ocr_not_run")
    elif ocr["status"] != "ocr_completed":
        for name, item in ocr["fields"].items():
            bad_status = item["status"] not in ("name_matched", "format_matched")
            if bad_status or item.get("geometry_status") == "requires_review":
                reasons.append(f"ocr_{name}_{item.get('reason') or item['status']}")

    if output.get("predicted_family") in BARCODE_FAMILIES:
        barcode = output.get("barcode")
        if barcode is None:
            reasons.append("barcode_not_run")
        elif barcode["status"] != "barcode_decoded":
            reasons.append(f"barcode_{barcode.get('reason') or barcode['status']}")
        elif not all(b["valid"] and b["is_expected_format"] for b in barcode["barcodes"]):
            reasons.append("barcode_invalid_or_unexpected_format")
        elif barcode.get("warnings"):
            reasons.append("barcode_warnings")

    if (
        anomaly is not None
        and anomaly.get("pred_bad") == 1
        and anomaly.get("threshold_validated", True)
    ):
        verdict = "defect"
    elif reasons:
        verdict = "review"
    else:
        verdict = "ok"
    return {"verdict": verdict, "reasons": reasons}


class CropPipeline:
    def __init__(self, seed, device=None, classifier_weights=None,
                 padim_summary=None, padim_checkpoints=None):
        if seed not in (1, 2, 3):
            raise ValueError("Seed должен быть 1, 2 или 3")
        self.classifier_weights = (
            Path(classifier_weights) if classifier_weights else CLASSIFIER
        )
        if not self.classifier_weights.is_file():
            raise FileNotFoundError(self.classifier_weights)

        self.seed = seed
        self.device = device
        self.padim_summary = padim_summary
        self.padim_checkpoints = padim_checkpoints
        self.classifier = YOLO(str(self.classifier_weights))
        self.checkers = {}

    def predict(self, image_path):
        image_path = Path(image_path).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        kwargs = {
            "source": classification_image(image_path),
            "imgsz": 448,
            "verbose": False,
            "save": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device

        result = self.classifier.predict(**kwargs)[0]
        family = result.names[result.probs.top1]
        confidence = float(result.probs.top1conf)

        output = {
            "image": str(image_path),
            "predicted_family": family,
            "family_confidence": confidence,
            "seed": self.seed,
            "anomaly": None,
            "barcode": None,
            "ocr": None,
        }

        if family in BARCODE_FAMILIES:
            output["barcode"] = decode_barcode(image_path)

        output["ocr"] = recognize_fields(image_path, family)

        if family not in SUPPORTED:
            output["status"] = "anomaly_not_checked"
            output["reason"] = {
                "stop_12": "no_padim_model_in_current_experiments",
            }.get(family, "unsupported_family")
            output["verdict"] = build_verdict(output)
            return output

        if family not in self.checkers:
            self.checkers[family] = AnomalyChecker(
                family=family,
                seed=self.seed,
                device=self.device,
                summary=self.padim_summary,
                checkpoints_dir=self.padim_checkpoints,
            )

        output["anomaly"] = self.checkers[family].predict(image_path)
        output["status"] = "anomaly_checked"
        output["verdict"] = build_verdict(output)
        return output


def main():
    parser = argparse.ArgumentParser(
        description="Классификация семейства и PaDiM на готовом кропе"
    )
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--seed", required=True, type=int, choices=(1, 2, 3)
    )
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()

    pipeline = CropPipeline(seed=args.seed, device=args.device)
    output = pipeline.predict(args.image)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()