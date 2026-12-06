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
OCR_FAMILIES = {"stop_barcode"}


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


class CropPipeline:
    def __init__(self, seed, device=None):
        if seed not in (1, 2, 3):
            raise ValueError("Seed должен быть 1, 2 или 3")
        if not CLASSIFIER.is_file():
            raise FileNotFoundError(CLASSIFIER)

        self.seed = seed
        self.device = device
        self.classifier = YOLO(str(CLASSIFIER))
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

        if family in OCR_FAMILIES:
            output["ocr"] = recognize_fields(image_path, family)

        if family not in SUPPORTED:
            output["status"] = "anomaly_not_checked"
            output["reason"] = {
                "stop_12": "no_padim_model_in_current_experiments",
                "tmb_35": "no_calibrated_threshold_in_current_summary",
            }.get(family, "unsupported_family")
            return output

        if family not in self.checkers:
            self.checkers[family] = AnomalyChecker(
                family=family,
                seed=self.seed,
                device=self.device,
            )

        output["anomaly"] = self.checkers[family].predict(image_path)
        output["status"] = "anomaly_checked"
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