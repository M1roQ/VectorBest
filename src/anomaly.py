import argparse
import csv
import json
import math
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from anomalib.models import Padim


PROJ = Path(__file__).resolve().parents[1]
SUMMARY = PROJ / "results/padim/summary_calibrated_corrected.csv"
SUPPORTED = {"fsb_t25", "stop_barcode", "tmb_15", "tmb_35"}


class AnomalyChecker:
    def __init__(self, family, seed, device=None, summary=None, checkpoints_dir=None):
        if family not in SUPPORTED:
            raise ValueError(
                f"Нет настроенной проверки для семейства: {family}"
            )
        if seed not in (1, 2, 3):
            raise ValueError("Seed должен быть 1, 2 или 3")

        self.family = family
        self.seed = seed
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        summary_path = Path(summary) if summary else SUMMARY
        with summary_path.open(newline="", encoding="utf-8-sig") as f:
            matches = [
                row
                for row in csv.DictReader(f)
                if row["family"] == family and int(row["seed"]) == seed
            ]

        if len(matches) != 1:
            raise RuntimeError(
                f"Ожидался один порог для {family}, seed {seed}; "
                f"найдено: {len(matches)}"
            )

        self.threshold = float(matches[0]["threshold"])
        if not math.isfinite(self.threshold):
            raise RuntimeError("Некорректный порог")

        self.validated = int(matches[0].get("n_test_bad") or 0) > 0

        if checkpoints_dir:
            self.checkpoint = Path(checkpoints_dir) / f"{family}_seed{seed}.ckpt"
        else:
            self.checkpoint = (
                PROJ / "results/padim" / family
                / f"anomalib_seed{seed}"
                / "Padim" / family / "v0"
                / "weights/lightning/model.ckpt"
            )
        if not self.checkpoint.is_file():
            raise FileNotFoundError(self.checkpoint)

        self.model = Padim.load_from_checkpoint(
            str(self.checkpoint),
            map_location="cpu",
        )
        self.model.eval()
        self.model.to(self.device)

        self.transform = self.model.pre_processor.transform
        if self.transform is None:
            raise RuntimeError("Отсутствует transform модели")

    @torch.inference_mode()
    def predict(self, image_path):
        image_path = Path(image_path).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        with Image.open(image_path) as image:
            tensor = pil_to_tensor(
                image.convert("RGB")
            ).float().div(255)

        tensor = tensor.unsqueeze(0).to(self.device)
        tensor = self.transform(tensor)

        prediction = self.model.model(tensor)
        score = float(prediction.pred_score.reshape(-1)[0].cpu())

        if not math.isfinite(score):
            raise RuntimeError("Модель вернула некорректный балл")

        return {
            "image": str(image_path),
            "family": self.family,
            "seed": self.seed,
            "raw_score": score,
            "threshold": self.threshold,
            "pred_bad": int(score > self.threshold),
            "threshold_validated": self.validated,
            "status": "checked",
        }


def main():
    parser = argparse.ArgumentParser(
        description="Проверка кропа выбранной моделью PaDiM"
    )
    parser.add_argument("image", type=Path)
    parser.add_argument("--family", required=True, choices=sorted(SUPPORTED))
    parser.add_argument("--seed", required=True, type=int, choices=(1, 2, 3))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()

    checker = AnomalyChecker(args.family, args.seed, args.device)
    result = checker.predict(args.image)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()