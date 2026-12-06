import argparse
import json
from pathlib import Path

if __package__:
    from .detect import LabelDetector
    from .pipeline import CropPipeline
else:
    from detect import LabelDetector
    from pipeline import CropPipeline


class FramePipeline:
    def __init__(self, seed, device=None):
        if seed not in (1, 2, 3):
            raise ValueError("Seed must be 1, 2 or 3")

        self.seed = seed
        self.device = device
        self.detector = LabelDetector(device=device)
        self.crop_pipeline = None

    def predict(self, image_path, output_dir):
        output_dir = Path(output_dir).resolve()

        detection = self.detector.predict(
            image_path=image_path,
            output_dir=output_dir,
        )

        labels = []

        for crop in detection["crops"]:
            item = dict(crop)
            item["inspection"] = None

            if crop["status"] != "candidates":
                item["inspection_status"] = "review_required"
                item["inspection_reason"] = crop["reason"]
                skipped = crop["reason"] == "touches_edge"
                item["verdict"] = {
                    "verdict": "skipped" if skipped else "review",
                    "reasons": [crop["reason"]],
                }
            else:
                if self.crop_pipeline is None:
                    self.crop_pipeline = CropPipeline(
                        seed=self.seed,
                        device=self.device,
                    )

                inspection = self.crop_pipeline.predict(
                    crop["crop_path"]
                )
                item["inspection"] = inspection
                item["inspection_status"] = inspection["status"]
                item["verdict"] = inspection["verdict"]

            labels.append(item)

        order = {"ok": 0, "review": 1, "defect": 2}
        verdicts = [
            item["verdict"]["verdict"]
            for item in labels
            if item["verdict"]["verdict"] != "skipped"
        ]
        frame_verdict = max(verdicts, key=order.get, default="review")

        output = {
            "image": detection["image"],
            "seed": self.seed,
            "detection": detection,
            "labels": labels,
            "verdict": frame_verdict,
        }

        (output_dir / "frame_pipeline.json").write_text(
            json.dumps(output, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output


def main():
    parser = argparse.ArgumentParser(
        description="Detect labels, classify families and run PaDiM."
    )
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--seed", type=int, choices=(1, 2, 3), required=True
    )
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()

    pipeline = FramePipeline(
        seed=args.seed,
        device=args.device,
    )
    output = pipeline.predict(args.image, args.output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()