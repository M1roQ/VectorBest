import csv
from pathlib import Path

from anomalib.data import PredictDataset
from anomalib.engine import Engine
from anomalib.models import Padim


PROJ = Path(__file__).resolve().parents[1]
FAMILY = "tmb_15"
RESULTS = PROJ / "results" / "padim" / FAMILY
DATA = PROJ / "datasets" / "padim" / FAMILY / "test"


def main():
    for seed in (1, 2, 3):
        ckpt = (
            RESULTS / f"anomalib_seed{seed}"
            / "Padim" / FAMILY / "v0"
            / "weights" / "lightning" / "model.ckpt"
        )

        with (RESULTS / f"scores_seed{seed}.csv").open(
            newline="", encoding="utf-8"
        ) as f:
            old = {
                (row["kind"], row["file"]): float(row["score"])
                for row in csv.DictReader(f)
            }

        model = Padim.load_from_checkpoint(
            str(ckpt), map_location="cpu"
        )
        model.eval()

        # Проверка не должна сохранять визуализации.
        model.visualizer = None

        engine = Engine(
            default_root_dir=str(RESULTS / "repro_check"),
            logger=False,
        )

        current = {}
        for kind in ("good", "bad"):
            predictions = engine.predict(
                model=model,
                dataset=PredictDataset(path=DATA / kind),
                return_predictions=True,
            )
            if predictions is None:
                raise RuntimeError("Engine не вернул предсказания")

            for batch in predictions:
                scores = batch.pred_score.flatten().tolist()
                for path, score in zip(batch.image_path, scores):
                    current[(kind, Path(path).name)] = float(score)

        if set(old) != set(current):
            raise RuntimeError(
                f"Seed {seed}: состав файлов не совпадает"
            )

        differences = [
            (
                kind,
                name,
                old[(kind, name)],
                current[(kind, name)],
            )
            for kind, name in sorted(old)
            if round(current[(kind, name)], 4) != old[(kind, name)]
        ]

        max_diff = max(
            abs(current[key] - old[key]) for key in old
        )

        print(f"\n=== Seed {seed} ===")
        print(f"Images: {len(old)}")
        print(f"Different after rounding: {len(differences)}")
        print(f"Max absolute difference: {max_diff:.8f}")

        for kind, name, previous, now in differences[:10]:
            print(
                f"{kind} | {name} | "
                f"old={previous:.4f} new={now:.8f}"
            )


if __name__ == "__main__":
    main()