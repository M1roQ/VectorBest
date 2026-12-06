import argparse, csv, gc, shutil, statistics
from pathlib import Path

import torch
from lightning.pytorch import seed_everything
from sklearn.metrics import roc_auc_score
from anomalib.data import Folder, PredictDataset
from anomalib.engine import Engine
from anomalib.models import Padim

PROJ = Path(__file__).resolve().parents[1]
SRC = PROJ / "datasets" / "label_families_v1"
ROOT = PROJ / "results" / "padim"
EXT = {".png", ".jpg", ".jpeg", ".bmp"}
SKIP = {"uncertain"}


def files(d):
    d = Path(d)
    if not d.exists():
        return []
    return [f for f in d.glob("*") if f.is_file() and f.suffix.lower() in EXT]


def all_families():
    return sorted(p.name for p in (SRC / "train").iterdir()
                  if p.is_dir() and p.name not in SKIP and not p.name.startswith("_"))


def copy_all(items, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for f in items:
        shutil.copy2(f, dst / f.name)


def build(family, dst):
    if dst.exists():
        shutil.rmtree(dst)
    train = files(SRC / "train" / family)
    good = files(SRC / "valid" / family) + files(SRC / "test" / family)
    bad = files(SRC / "test" / family / "bad")
    copy_all(train, dst / "train" / "good")
    copy_all(good, dst / "test" / "good")
    if bad:
        copy_all(bad, dst / "test" / "bad")
    return len(train), len(good), len(bad)


def predict(engine, model, data, kind):
    rows = []
    ds = PredictDataset(path=data / "test" / kind)
    for batch in engine.predict(model=model, dataset=ds):
        for p, s in zip(batch.image_path, batch.pred_score.flatten().tolist()):
            rows.append((kind, Path(p).name, round(s, 4)))
    return rows


def run(family, seed, data, has_bad):
    seed_everything(seed, workers=True)
    fam = ROOT / family
    dm = Folder(name=family, root=data, normal_dir="train/good",
                abnormal_dir="test/bad" if has_bad else None,
                normal_test_dir="test/good",
                train_batch_size=16, eval_batch_size=16, num_workers=0, seed=42)
    model = Padim(backbone="resnet18", pre_trained=True)
    engine = Engine(default_root_dir=str(fam / f"anomalib_seed{seed}"))
    engine.fit(model=model, datamodule=dm)

    rows = predict(engine, model, data, "good")
    if has_bad:
        rows += predict(engine, model, data, "bad")
    with open(fam / f"scores_seed{seed}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("kind", "file", "score")] + rows)

    if not has_bad:
        return None
    y = [k == "bad" for k, _, _ in rows]
    s = [v for _, _, v in rows]
    return roc_auc_score(y, s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("families", nargs="*", help="по умолчанию все семейства")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--min-train", type=int, default=15)
    args = ap.parse_args()

    ROOT.mkdir(parents=True, exist_ok=True)
    summary = ROOT / "summary.csv"
    new_file = not summary.exists()

    for family in (args.families or all_families()):
        n_train = len(files(SRC / "train" / family))
        if n_train < args.min_train:
            print(f"[skip] {family}: train={n_train} < {args.min_train}")
            continue
        data = PROJ / "datasets" / "padim" / family
        n_train, n_good, n_bad = build(family, data)
        (ROOT / family).mkdir(parents=True, exist_ok=True)
        print(f"[run] {family}: train={n_train} test_good={n_good} test_bad={n_bad}")

        aucs = []
        for seed in args.seeds:
            auc = run(family, seed, data, n_bad > 0)
            with open(summary, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new_file:
                    w.writerow(["family", "seed", "n_train", "n_good", "n_bad", "auroc"])
                    new_file = False
                w.writerow([family, seed, n_train, n_good, n_bad,
                            "" if auc is None else round(auc, 4)])
            if auc is not None:
                aucs.append(auc)
            gc.collect()
            torch.cuda.empty_cache()

        if aucs:
            sd = statistics.stdev(aucs) if len(aucs) > 1 else 0.0
            print(f"[done] {family}: AUROC {statistics.mean(aucs):.3f} ± {sd:.3f}")
        else:
            print(f"[done] {family}: нет дефектных, AUROC не считается")