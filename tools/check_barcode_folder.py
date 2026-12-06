import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.barcode import decode_barcode

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    images = sorted(
        p for p in args.folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(args.folder)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)

    statuses = Counter()
    texts = Counter()
    for index, path in enumerate(images, start=1):
        result = decode_barcode(path)
        result["file"] = path.name
        (args.output / (path.stem + ".json")).write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        statuses[result["status"]] += 1
        texts[result["text"]] += 1
        print(
            f"{index}/{len(images)} | {path.name} | "
            f"{result['status']} | text={result['text']!r} | "
            f"reason={result['reason']!r}"
        )

    print("\nImages:", len(images))
    print("Statuses:", dict(statuses))
    print("Texts:", dict(texts))
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
