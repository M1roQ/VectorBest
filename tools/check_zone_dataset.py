from collections import Counter
from pathlib import Path

import yaml

ROOT = Path("datasets/labels-zones")
names = yaml.safe_load((ROOT / "data.yaml").read_text(encoding="utf-8"))["names"]
IMG = {".jpg", ".jpeg", ".png"}

for split in ("train", "valid", "test"):
    images = sorted(
        p for p in (ROOT / split / "images").glob("*") if p.suffix.lower() in IMG
    )
    counts = Counter()
    stats = Counter()
    problems = []

    for img in images:
        label = ROOT / split / "labels" / (img.stem + ".txt")
        if not label.exists():
            stats["no_label_file"] += 1
            problems.append((img.name, "нет файла разметки"))
            continue
        rows = [l.split() for l in label.read_text().splitlines() if l.strip()]
        per = Counter(names[int(r[0])] for r in rows)
        counts.update(per)

        has_lot, has_exp = per["lot"] > 0, per["expiry"] > 0
        if not rows:
            stats["null"] += 1
        elif not has_lot and not has_exp:
            stats["name_only"] += 1
        elif has_lot and not has_exp:
            stats["only_lot"] += 1
        elif has_exp and not has_lot:
            stats["only_expiry"] += 1
        else:
            stats["both"] += 1
        if any(v > 1 for v in per.values()):
            problems.append((img.name, "несколько рамок одного класса"))

    print(f"== {split}: images {len(images)}")
    print("   boxes:", dict(counts))
    print("   kinds:", dict(stats))
    for name, reason in problems[:10]:
        print("   !", name[:50], reason)