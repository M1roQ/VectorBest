import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))

from src.pipeline import CropPipeline


EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed", required=True, type=int, choices=(1, 2, 3)
    )
    args = parser.parse_args()

    prepared = PROJ / "datasets/family_cls_v1/test"
    source = PROJ / "datasets/label_families_v1/test"

    # Проверяем состав до запуска моделей.
    samples = []

    for folder in sorted(prepared.iterdir()):
        if not folder.is_dir():
            continue

        family = folder.name
        source_folder = source / family
        if not source_folder.is_dir():
            raise FileNotFoundError(source_folder)

        originals = {}
        for path in sorted(source_folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXT:
                continue

            if path.stem in originals:
                raise RuntimeError(
                    f"Неоднозначное имя в исходниках: {path.stem}"
                )
            originals[path.stem] = path

        copies = [
            path for path in sorted(folder.iterdir())
            if path.is_file() and path.suffix.lower() in EXT
        ]
        copy_names = [path.stem for path in copies]

        if (
            len(copy_names) != len(set(copy_names))
            or set(copy_names) != set(originals)
        ):
            raise RuntimeError(
                f"{family}: состав исходного и подготовленного "
                "теста не совпадает"
            )

        for copy in copies:
            path = originals[copy.stem]
            relative = path.relative_to(source_folder)

            if len(relative.parts) == 1:
                kind = "good"
            elif (
                len(relative.parts) == 2
                and relative.parts[0] == "bad"
            ):
                kind = "bad"
            else:
                raise RuntimeError(
                    f"Неизвестная категория исходного файла: {path}"
                )

            samples.append((family, kind, path))

    if len(samples) != 63:
        raise RuntimeError(
            f"Ожидалось 63 изображения, найдено {len(samples)}"
        )

    output = (
        PROJ / "results/crop_pipeline"
        / f"test_seed{args.seed}"
    )
    if output.exists():
        raise FileExistsError(
            f"Папка уже существует: {output}. "
            "Предыдущий запуск не перезаписываем."
        )

    pipeline = CropPipeline(seed=args.seed)
    rows = []

    for index, (family, kind, path) in enumerate(samples, start=1):
        result = pipeline.predict(path)
        anomaly = result["anomaly"]
        checked = anomaly is not None
        pred_bad = anomaly["pred_bad"] if checked else ""

        if not checked:
            outcome = "not_checked"
        elif kind == "bad":
            outcome = "TP" if pred_bad else "FN"
        else:
            outcome = "FP" if pred_bad else "TN"

        rows.append({
            "file": path.name,
            "source_path": str(path),
            "true_family": family,
            "true_kind": kind,
            "predicted_family": result["predicted_family"],
            "family_correct": int(
                result["predicted_family"] == family
            ),
            "family_confidence": result["family_confidence"],
            "seed": args.seed,
            "status": result["status"],
            "reason": result.get("reason", ""),
            "raw_score": anomaly["raw_score"] if checked else "",
            "threshold": anomaly["threshold"] if checked else "",
            "pred_bad": pred_bad,
            "outcome": outcome,
        })

        print(
            f"{index}/{len(samples)}: "
            f"{family} -> {result['predicted_family']}; "
            f"{outcome}"
        )

    output.mkdir(parents=True)
    write_csv(output / "predictions.csv", rows)

    summary = []
    for family in sorted({row["true_family"] for row in rows}):
        group = [row for row in rows if row["true_family"] == family]
        counts = Counter(row["outcome"] for row in group)

        summary.append({
            "true_family": family,
            "n": len(group),
            "family_correct": sum(row["family_correct"] for row in group),
            "TP": counts["TP"],
            "FN": counts["FN"],
            "FP": counts["FP"],
            "TN": counts["TN"],
            "not_checked_bad": sum(
                row["outcome"] == "not_checked"
                and row["true_kind"] == "bad"
                for row in group
            ),
            "not_checked_good": sum(
                row["outcome"] == "not_checked"
                and row["true_kind"] == "good"
                for row in group
            ),
        })

    write_csv(output / "summary.csv", summary)

    print(
        "\nFamily correct:",
        sum(row["family_correct"] for row in rows),
        "/",
        len(rows),
    )
    print("Outcomes:", dict(Counter(row["outcome"] for row in rows)))
    print("Saved:", output)


if __name__ == "__main__":
    main()