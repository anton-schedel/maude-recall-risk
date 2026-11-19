"""EXPLORATORY: evaluation design effect on the SAME data and model family. Device-month table from panel_D_all
(as complex_models.py), HistGB on counts + history (+ cross-fitted text). Designs:
 1 random split of device-months 2013-07 .. 2019-12 (label: recall initiated within 12 months, full hindsight)
 2 'which devices': one row per device (features = state at 2017-12), label = any recall initiated 2018-2020,
   random split by device
 3 temporal: train T 2013-07 .. 2016-12 (labels known 2017-01), test T 2018-01 .. 2019-12 (label within 12 months)
 4 temporal + only devices never seen in training
AUC overall and on device-months / devices without a recall in the last 36 months."""
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, "/Users/antonschedel/Documents/projects/thesis/scripts/prediction")
from pred_rules import PRED, mi_to_day
from replay import label_known_at

S = "/Users/antonschedel/Documents/projects/thesis/data/prediction/exploratory/"
BOX = ["firm_key", "product_code"]
P = pd.read_parquet(PRED / "panel_D_all.parquet"); P["has_prob"] = (P.problem != "").astype(int)
D = (P.groupby([*BOX, "T"]).agg(p3=("p3", "sum"), p12=("p12", "sum"), p12_max=("p12", "max"), growth_max=("growth", "max"),
                                prr_max=("prr", "max"), new_codes=("new_code", "sum"), n_problems=("has_prob", "sum"),
                                vol12=("vol12", "first"), death12=("death12", "first"), injury12=("injury12", "first"),
                                hist36=("hist36", "first"), hist60=("hist60", "first"), months_since_recall=("months_since_recall", "first"),
                                days_to_next=("days_to_next", "first")).reset_index()); del P
T = pd.read_parquet(S + "text_crossfit_devmonth.parquet"); TXT = [c for c in T.columns if c.startswith("txt_")]
D = D.merge(T, on=[*BOX, "T"], how="left"); D[TXT] = D[TXT].fillna(-1)
BASE = ["p3", "p12", "p12_max", "growth_max", "prr_max", "new_codes", "n_problems", "vol12", "death12", "injury12", "hist36", "hist60", "months_since_recall"]
D["y"] = (D.days_to_next <= 365).astype(int)                   # full-hindsight label (what a naive split uses)
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
rng = np.random.default_rng(0)
gb = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
rows = []


def report(design, feats, te, s):
    nh = te.hist36.values == 0
    rows.append({"design": design, "features": feats, "n_test": len(te), "positives": int(te.y.sum()),
                 "AUC": roc_auc_score(te.y, s), "AP": average_precision_score(te.y, s),
                 "AUC no history": roc_auc_score(te.y[nh], s[nh]) if te.y[nh].nunique() == 2 else np.nan})
    print(rows[-1], flush=True)


for fname, F in (("counts+history", BASE), ("counts+history+text", BASE + TXT), ("text only", TXT)):
    # 1 random split of device-months (all years mixed, the same devices on both sides)
    A = D[(D["T"] >= 2013 * 12 + 6) & (D["T"] <= 2019 * 12 + 11)]
    m = rng.random(len(A)) < 0.7
    report("1 random split of device-months", fname, A[~m], gb().fit(A[m][F], A[m].y).predict_proba(A[~m][F])[:, 1])
    # 2 which devices: state at 2017-12, label = any recall initiated 2018-2020, random split by device
    W = D[D["T"] == 2017 * 12 + 11].copy()
    hit = set(map(tuple, rb[(rb.day_init >= mi_to_day(2018 * 12)) & (rb.day_init < mi_to_day(2021 * 12))][BOX].values))
    W["y"] = [int((a, b) in hit) for a, b in zip(W.firm_key, W.product_code)]
    m = rng.random(len(W)) < 0.7
    report("2 which devices (random split by device)", fname, W[~m], gb().fit(W[m][F], W[m].y).predict_proba(W[~m][F])[:, 1])
    # 3 temporal; 4 temporal + unseen devices
    tr = D[(D["T"] >= 2013 * 12 + 6) & (D["T"] + 12 <= 2017 * 12)]
    ytr = label_known_at(tr, rb, cutoff_day=mi_to_day(2017 * 12), horizon_days=365)
    model = gb().fit(tr[F], ytr)
    te = D[(D["T"] >= 2018 * 12) & (D["T"] <= 2019 * 12 + 11)]
    report("3 temporal (train <= 2016, test 2018-2019)", fname, te, model.predict_proba(te[F])[:, 1])
    seen = set(map(tuple, tr[BOX].values))
    te4 = te[[(a, b) not in seen for a, b in zip(te.firm_key, te.product_code)]]
    report("4 temporal, unseen devices only", fname, te4, model.predict_proba(te4[F])[:, 1])
R = pd.DataFrame(rows); pd.set_option("display.width", 220)
print(R.round(3).to_string(index=False))
R.to_csv(S + "design_effect.csv", index=False)
