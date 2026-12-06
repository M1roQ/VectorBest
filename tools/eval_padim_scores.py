import csv, sys
from sklearn.metrics import roc_auc_score

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
y = [r["kind"] == "bad" for r in rows]
s = [float(r["score"]) for r in rows]
print("good:", y.count(False), "bad:", y.count(True), "AUROC:", round(roc_auc_score(y, s), 4))
for t in [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7]:
    tp = sum(1 for a, b in zip(y, s) if a and b >= t)
    fp = sum(1 for a, b in zip(y, s) if not a and b >= t)
    fn = y.count(True) - tp
    print(f"thr={t}: TP={tp} FP={fp} FN={fn}")