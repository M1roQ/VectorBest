import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path("datasets/labels-zones")
IMG = {".jpg", ".jpeg", ".png"}
THRESHOLDS = (0.1, 0.25, 0.4, 0.5, 0.6, 0.7)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    args = parser.parse_args()

    names = yaml.safe_load(
        (ROOT / "data.yaml").read_text(encoding="utf-8")
    )["names"]
    model = YOLO(args.weights)

    rows = []
    for split in ("valid", "test"):
        for img in sorted((ROOT / split / "images").glob("*")):
            if img.suffix.lower() not in IMG:
                continue
            label = ROOT / split / "labels" / (img.stem + ".txt")
            truth = {
                names[int(line.split()[0])]
                for line in label.read_text().splitlines()
                if line.strip()
            }
            result = model.predict(
                str(img), conf=0.05, imgsz=640, verbose=False
            )[0]
            best = {}
            for cls, conf in zip(
                result.boxes.cls.tolist(), result.boxes.conf.tolist()
            ):
                name = result.names[int(cls)]
                best[name] = max(best.get(name, 0.0), conf)
            rows.append((split, img.name, truth, best))

    def is_defect(row):
        return not {"lot", "expiry"} <= row[2]

    good = [r for r in rows if not is_defect(r)]
    bad = [r for r in rows if is_defect(r)]

    def pred(row, t):
        return row[3].get("lot", 0) < t or row[3].get("expiry", 0) < t

    print(f"good crops: {len(good)}, real defect crops: {len(bad)}")
    print("thr   false_defect    caught_defect")
    for t in THRESHOLDS:
        fp = sum(pred(r, t) for r in good)
        tp = sum(pred(r, t) for r in bad)
        print(f"{t:.2f}  {fp}/{len(good)}          {tp}/{len(bad)}")

    print("\nReal defect crops (confidence of best box per class):")
    for split, name, truth, best in bad:
        print(f"  {split} {name[:45]} truth={sorted(truth)} "
              f"lot={best.get('lot', 0):.2f} expiry={best.get('expiry', 0):.2f}")

    print("\nGood crops with lowest min(lot, expiry):")
    margin = sorted(
        good, key=lambda r: min(r[3].get("lot", 0), r[3].get("expiry", 0))
    )[:5]
    for split, name, truth, best in margin:
        print(f"  {split} {name[:45]} lot={best.get('lot', 0):.2f} "
              f"expiry={best.get('expiry', 0):.2f}")


if __name__ == "__main__":
    main()