import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ocr import recognize_fields


def main():
    folder = ROOT / "datasets/label_families_v1/valid/stop_barcode"
    reference = ROOT / "results/ocr/stop_barcode_valid_v6"
    output = ROOT / "results/ocr/stop_barcode_module_regression_v2"

    expected_name = (
        "\u0421\u0442\u043e\u043f-\n"
        "\u0440\u0435\u0430\u0433\u0435\u043d\u0442"
    )

    references = sorted(reference.glob("*.json"))
    if not references:
        raise FileNotFoundError(reference)
    if output.exists():
        raise FileExistsError(output)

    output.mkdir(parents=True)

    differences = []
    reviews = []
    completed = 0

    for ref_path in references:
        expected = json.loads(ref_path.read_text(encoding="utf-8"))
        path = folder / expected["file"]
        actual = recognize_fields(path, "stop_barcode")

        for field in ("lot", "expiry"):
            old = expected["fields"][field]
            new = actual["fields"][field]

            for key in ("text", "status", "geometry_status", "box_xyxy"):
                if old.get(key) != new.get(key):
                    differences.append({
                        "file": path.name,
                        "field": field,
                        "key": key,
                        "expected": old.get(key),
                        "actual": new.get(key),
                    })

        name = actual["fields"]["name"]
        if name["text"] != expected_name:
            differences.append({
                "file": path.name,
                "field": "name",
                "key": "text",
                "expected": expected_name,
                "actual": name["text"],
            })
        if name["status"] != "text_recognized":
            differences.append({
                "file": path.name,
                "field": "name",
                "key": "status",
                "expected": "text_recognized",
                "actual": name["status"],
            })

        needs_review = any(
            item.get("status") != "format_matched"
            or item.get("geometry_status") == "requires_review"
            for item in expected["fields"].values()
        )
        expected_status = (
            "ocr_requires_review" if needs_review else "ocr_completed"
        )
        if actual["status"] != expected_status:
            differences.append({
                "file": path.name,
                "field": "image",
                "key": "status",
                "expected": expected_status,
                "actual": actual["status"],
            })

        if actual["status"] == "ocr_completed":
            completed += 1
        else:
            reviews.append({
                "file": path.name,
                "status": actual["status"],
            })

        (output / f"{path.stem}.json").write_text(
            json.dumps(actual, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    summary = {
        "reference": str(reference),
        "compared_images": len(references),
        "differences": differences,
        "ocr_completed": completed,
        "review_images": reviews,
        "regression_passed": not differences,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Compared images:", len(references))
    print("Differences:", len(differences))
    print("OCR completed:", completed)
    print("Images requiring review:", len(reviews))
    print("Regression passed:", not differences)
    print("Saved:", output)

    for item in differences:
        print(json.dumps(item, ensure_ascii=True))

    if differences:
        raise SystemExit(1)


if __name__ == "__main__":
    main()