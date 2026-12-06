import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
import pytesseract

ROOT = Path(__file__).resolve().parents[1]
DATE = re.compile(r"(?<!\d)(20\d{2})\s*[-./]\s*(0[1-9]|1[0-2])(?!\d)")
DIGITS = re.compile(r"(?<!\d)\d{3,}(?!\d)")
ROTATIONS = (
    None,
    cv2.ROTATE_90_CLOCKWISE,
    cv2.ROTATE_180,
    cv2.ROTATE_90_COUNTERCLOCKWISE,
)


def read_gray(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    scale = 1600 / max(image.shape)
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    return image


def probe(image):
    dates, numbers = set(), set()
    for code in ROTATIONS:
        view = image if code is None else cv2.rotate(image, code)
        text = pytesseract.image_to_string(
            view, lang="eng", config="--psm 11", timeout=60
        )
        for m in DATE.finditer(text):
            dates.add(f"{m[1]}-{m[2]}")
        numbers.update(DIGITS.findall(text))
    return sorted(dates), sorted(numbers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", nargs="+",
                        default=["tmb_15", "fsb_t25", "stop_12"])
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    output = ROOT / "results/ocr/generic_probe_v1"
    output.mkdir(parents=True)
    rows = []

    for family in args.families:
        files = sorted(
            p for p in (ROOT / "datasets/label_families_v1").glob(
                f"*/{family}/*")
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")
        )[: args.limit]
        found = 0
        for path in files:
            dates, numbers = probe(read_gray(path))
            found += bool(dates)
            rows.append([family, path.parent.parent.name, path.name,
                         ";".join(dates), ";".join(numbers)])
            print(family, path.name[:40], "date:", dates or "-",
                  "numbers:", numbers[:5])
        print(f"== {family}: date found {found}/{len(files)}")

    with open(output / "probe.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["family", "split", "file", "dates", "numbers"])
        writer.writerows(rows)
    print("Saved:", output)


if __name__ == "__main__":
    main()