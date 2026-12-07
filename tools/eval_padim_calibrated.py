import csv
import math
from pathlib import Path

from sklearn.metrics import roc_auc_score


PROJ = Path(__file__).resolve().parents[1]
SRC = PROJ / "datasets" / "label_families_v1"
RESULTS = PROJ / "results" / "padim"
EXT = {".png", ".jpg", ".jpeg", ".bmp"}
FAMILIES = ("fsb_t25", "stop_barcode", "tmb_15", "tmb_35")


def image_names(folder, required=True):
    if not folder.is_dir():
        if not required:
            return set()
        raise FileNotFoundError(f"Нет папки: {folder}")

    return {
        p.name
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXT
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    summary = []
    manifest = []

    for family in FAMILIES:
        groups = {
            "train_good": image_names(SRC / "train" / family),
            "valid_good": image_names(SRC / "valid" / family),
            "test_good": image_names(SRC / "test" / family),
            "test_bad": image_names(
                SRC / "test" / family / "bad", required=False
            ),
        }

        items = list(groups.items())
        for i, (left_name, left) in enumerate(items):
            for right_name, right in items[i + 1:]:
                overlap = left & right
                if overlap:
                    raise RuntimeError(
                        f"{family}: совпадают имена в "
                        f"{left_name} и {right_name}: "
                        f"{sorted(overlap)[:3]}"
                    )

        valid_names = groups["valid_good"]
        good_names = groups["test_good"]
        bad_names = groups["test_bad"]

        if not valid_names:
            raise RuntimeError(f"{family}: пустой valid/good")
        if not good_names and not bad_names:
            raise RuntimeError(f"{family}: пустой test")

        for split, names in groups.items():
            for name in sorted(names):
                manifest.append({
                    "family": family,
                    "split": split,
                    "file": name,
                })

        expected_names = valid_names | good_names | bad_names

        for seed in (1, 2, 3):
            source = (
                RESULTS / family
                / f"scores_raw_eval_seed{seed}.csv"
            )

            with source.open(newline="", encoding="utf-8") as f:
                old_rows = list(csv.DictReader(f))

            # Старый kind не используем:
            # правильные метки берём из исходных папок.
            scores = {}
            for row in old_rows:
                name = row["file"]
                if name in scores:
                    raise RuntimeError(
                        f"{family}, seed {seed}: "
                        f"неоднозначное имя {name}"
                    )

                score = float(row["raw_score"])
                if not math.isfinite(score):
                    raise RuntimeError(
                        f"Некорректный балл: {source}, {name}"
                    )
                scores[name] = score

            if set(scores) != expected_names:
                missing = sorted(expected_names - set(scores))
                extra = sorted(set(scores) - expected_names)
                raise RuntimeError(
                    f"{family}, seed {seed}: состав не совпал. "
                    f"Нет баллов: {missing[:3]}; "
                    f"лишние: {extra[:3]}"
                )

            threshold = max(scores[name] for name in valid_names)

            test_rows = []
            for kind, names in (
                ("good", good_names),
                ("bad", bad_names),
            ):
                for name in sorted(names):
                    score = scores[name]
                    test_rows.append({
                        "kind": kind,
                        "file": name,
                        "raw_score": score,
                        "threshold": threshold,
                        "pred_bad": int(score > threshold),
                    })

            tp = sum(
                row["kind"] == "bad" and row["pred_bad"] == 1
                for row in test_rows
            )
            fn = len(bad_names) - tp

            fp = sum(
                row["kind"] == "good" and row["pred_bad"] == 1
                for row in test_rows
            )
            tn = len(good_names) - fp

            auc = ""
            if good_names and bad_names:
                auc = roc_auc_score(
                    [int(row["kind"] == "bad") for row in test_rows],
                    [row["raw_score"] for row in test_rows],
                )

            summary.append({
                "family": family,
                "seed": seed,
                "n_valid_good": len(valid_names),
                "n_test_good": len(good_names),
                "n_test_bad": len(bad_names),
                "threshold": threshold,
                "test_auroc_raw": auc,
                "tp": tp,
                "fn": fn,
                "fp": fp,
                "tn": tn,
                "recall": tp / len(bad_names) if bad_names else "",
                "false_positive_rate": (
                    fp / len(good_names) if good_names else ""
                ),
            })

            output = (
                RESULTS / family
                / f"test_calibrated_corrected_seed{seed}.csv"
            )
            write_csv(output, test_rows)

            auc_text = "NA" if auc == "" else f"{auc:.4f}"
            print(
                f"{family}, seed {seed}: "
                f"AUROC={auc_text}, "
                f"TP={tp}, FN={fn}, FP={fp}, TN={tn}, "
                f"test_good={len(good_names)}, "
                f"test_bad={len(bad_names)}"
            )

    output = RESULTS / "summary_calibrated_corrected.csv"
    write_csv(output, summary)
    write_csv(
        RESULTS / "manifest_calibrated_corrected.csv",
        manifest,
    )

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()