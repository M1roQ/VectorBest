import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision.transforms.functional import pil_to_tensor

from anomalib.models import Padim


PROJ = Path(__file__).resolve().parents[1]
EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def read_images(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Нет папки: {folder}")

    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXT
    )


def main():
    parser = argparse.ArgumentParser(
        description="Пересчёт сырых баллов PaDiM без обучения"
    )
    parser.add_argument(
        "family",
        choices=["fsb_t25", "stop_barcode", "tmb_15", "tmb_35"],
    )
    args = parser.parse_args()

    family = args.family
    data = PROJ / "datasets" / "padim" / family / "test"
    results = PROJ / "results" / "padim" / family
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Script: {Path(__file__).resolve()}")
    print(f"Selected family: {family}")
    print(f"Results directory: {results}")
    print(f"Device: {device}")

    images = [
        (kind, path)
        for kind in ("good", "bad")
        if (data / kind).is_dir()
        for path in read_images(data / kind)
    ]

    kinds = [kind for kind, _ in images]
    if "good" not in kinds:
        raise RuntimeError("Нет good изображений.")
    has_bad = "bad" in kinds

    checkpoints = {}
    for seed in (1, 2, 3):
        ckpt = (
            results / f"anomalib_seed{seed}"
            / "Padim" / family / "v0"
            / "weights" / "lightning" / "model.ckpt"
        )
        if not ckpt.is_file():
            raise FileNotFoundError(f"Нет чекпоинта: {ckpt}")

        old_csv = results / f"scores_seed{seed}.csv"
        if not old_csv.is_file():
            raise FileNotFoundError(f"Нет старого CSV: {old_csv}")

        checkpoints[seed] = ckpt

    summary = []

    for seed, ckpt in checkpoints.items():
        print(f"\nSeed {seed}: {ckpt}")

        with (results / f"scores_seed{seed}.csv").open(
            newline="", encoding="utf-8"
        ) as f:
            old_rows = list(csv.DictReader(f))

        old_scores = {
            (row["kind"], row["file"]): float(row["score"])
            for row in old_rows
        }

        keys = [(kind, path.name) for kind, path in images]

        if (
            len(old_rows) != len(old_scores)
            or set(keys) != set(old_scores)
        ):
            raise RuntimeError(
                f"Seed {seed}: дубли в старом CSV "
                "или несовпадение состава изображений."
            )

        model = Padim.load_from_checkpoint(
            str(ckpt),
            map_location="cpu",
        )
        model.eval()
        model.to(device)

        transform = model.pre_processor.transform
        if transform is None:
            raise RuntimeError(
                "Отсутствует обычный transform модели."
            )

        print("Evaluation preprocessing:")
        print(transform)

        rows = []
        with torch.inference_mode():
            for index, (kind, path) in enumerate(images, start=1):
                with Image.open(path) as image:
                    tensor = pil_to_tensor(
                        image.convert("RGB")
                    ).float().div(255)

                tensor = tensor.unsqueeze(0).to(device)
                tensor = transform(tensor)

                prediction = model.model(tensor)
                score = float(
                    prediction.pred_score.reshape(-1)[0].cpu()
                )

                rows.append({
                    "kind": kind,
                    "file": path.name,
                    "raw_score": score,
                })

                if index % 10 == 0 or index == len(images):
                    print(f"  {index}/{len(images)}")

        y = [int(row["kind"] == "bad") for row in rows]
        raw_scores = [row["raw_score"] for row in rows]

        raw_auc = roc_auc_score(y, raw_scores) if has_bad else float("nan")
        saved_auc = (
            roc_auc_score(y, [old_scores[key] for key in keys])
            if has_bad else float("nan")
        )

        output = results / f"scores_raw_eval_seed{seed}.csv"
        with output.open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["kind", "file", "raw_score"],
            )
            writer.writeheader()
            writer.writerows(rows)

        summary.append({
            "seed": seed,
            "n_good": y.count(0),
            "n_bad": y.count(1),
            "auroc_saved": saved_auc,
            "auroc_raw": raw_auc,
        })

        print(f"AUROC saved: {saved_auc:.6f}")
        print(f"AUROC raw:   {raw_auc:.6f}")
        print(f"Saved: {output}")

        del prediction, tensor, transform, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    output = results / "summary_raw_eval.csv"
    with output.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "seed",
                "n_good",
                "n_bad",
                "auroc_saved",
                "auroc_raw",
            ],
        )
        writer.writeheader()
        writer.writerows(summary)

    print(f"\nSummary: {output}")


if __name__ == "__main__":
    main()