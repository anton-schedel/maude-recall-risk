"""EXPLORATORY (Jakob 2026-10-28: "why a static list? Let the model estimate how many recalls come this year and flag the
devices above a threshold; tune the threshold"). One model over ALL devices (with and without recall history), list on
January 1, horizon 12 months ("this year"); LightGBM on counts + all feature families (as harness 53 "all", incl.
clear and rhist), trained on device-months whose 12-month label is known at the list date.
1. Calibration: sum of predicted probabilities (expected number of recalled devices) vs the actual number; reliability
   by decile.
2. Threshold: chosen on 2017 (development) by maximal F1 over devices; applied unchanged to 2018 and 2019 (list size
   then follows the predictions). Compared with: the static list of the 2017 size, the rule (all devices with a recall
   in the last 36 months), and the precision / recall curve at fixed thresholds.
Device level: a listed device counts as hit if any recall of it is initiated in the 12 months; event level: share of
the year's recall events with at least one listed device.
Usage: .venv/bin/python scripts/prediction/exploratory/59_threshold.py"""
import ctypes
import glob
import sys

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
ctypes.CDLL(glob.glob(ROOT + "/.venv/lib/python3.9/site-packages/torch/lib/libomp.dylib")[0], mode=ctypes.RTLD_GLOBAL)
import lightgbm as lgb  # noqa: E402

sys.path.insert(0, ROOT + "/scripts/prediction")
from pred_rules import PRED, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
FC = S + "feat_cache/"
BOX = ["firm_key", "product_code"]
H = 365
P = pd.read_parquet(PRED / "panel_D_all.parquet")
P["has_prob"] = (P.problem != "").astype(int)
D = (P.groupby([*BOX, "T"]).agg(p3=("p3", "sum"), p12=("p12", "sum"), p12_max=("p12", "max"), growth_max=("growth", "max"),
                                prr_max=("prr", "max"), new_codes=("new_code", "sum"), n_problems=("has_prob", "sum"),
                                vol12=("vol12", "first"), death12=("death12", "first"), injury12=("injury12", "first"),
                                hist36=("hist36", "first"), hist60=("hist60", "first"), months_since_recall=("months_since_recall", "first"))
     .reset_index())
del P
COLS = ["p3", "p12", "p12_max", "growth_max", "prr_max", "new_codes", "n_problems", "vol12", "death12", "injury12", "hist36", "hist60", "months_since_recall"]
for name, keys in (("extra", BOX), ("contag", BOX), ("mfr", BOX), ("emerg", BOX), ("text", BOX), ("long", BOX), ("insp", ["firm_key"]),
                   ("company", ["firm_key"]), ("code", ["product_code"]), ("clear", BOX), ("rhist", BOX)):
    F = pd.read_parquet(FC + name + ".parquet")
    cols = [c for c in F.columns if c not in (*BOX, "T")]
    D = D.merge(F, on=[*keys, "T"], how="left")
    for c in cols:   # same fill rule as harness 53
        D[c] = D[c].fillna(999 if "m_since" in c else (-1 if any(s in c for s in ("mean", "share", "rise", "x_", "c_match_max", "txt_m")) else 0))
    COLS += cols
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
mk = lambda: lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, random_state=0)
res = {}
for yr in (2017, 2018, 2019):
    T0 = yr * 12
    tr = D[(D["T"] >= 2013 * 12 + 6) & (D["T"] + 13 <= T0)]
    y = label_known_at(tr, rb, cutoff_day=mi_to_day(T0), horizon_days=H)
    X = D[D["T"] == T0 - 1].copy()
    X["p"] = mk().fit(tr[COLS], y).predict_proba(X[COLS])[:, 1]
    ev = rb[(rb.day_init >= mi_to_day(T0)) & (rb.day_init < mi_to_day(T0) + H)].merge(X[BOX], on=BOX)
    X["y"] = X.set_index(BOX).index.isin(set(map(tuple, ev[BOX].values)))
    res[yr] = (X, ev)
    print(f"{yr}: devices {len(X):,}, recalled devices {int(X.y.sum()):,}, recall events {ev.res_event_number.nunique():,}; "
          f"expected (sum of p) {X.p.sum():,.0f}", flush=True)


def evaluate(X, ev, listed):
    lb = set(map(tuple, X.loc[listed, BOX].values))
    tp = int((listed & X.y).sum())
    ev_c = ev[[tuple(b) in lb for b in ev[BOX].values]].res_event_number.nunique() / ev.res_event_number.nunique()
    prec, rec_ = tp / max(listed.sum(), 1), tp / X.y.sum()
    return {"listed": int(listed.sum()), "precision": prec, "recall_devices": rec_, "F1": 2 * prec * rec_ / max(prec + rec_, 1e-9), "events_caught": ev_c}


# 1. calibration
print("\nreliability by decile of p (2018 + 2019 pooled): mean p vs observed rate")
Z = pd.concat([res[2018][0], res[2019][0]])
Z["dec"] = pd.qcut(Z.p.rank(method="first"), 10, labels=False)
print(Z.groupby("dec").agg(mean_p=("p", "mean"), observed=("y", "mean"), n=("y", "size")).round(4).to_string())
# 2. threshold on 2017
X17, ev17 = res[2017]
grid = np.unique(np.quantile(X17.p, np.linspace(0.5, 0.999, 400)))
f1 = [evaluate(X17, ev17, X17.p >= t)["F1"] for t in grid]
t_star = float(grid[int(np.argmax(f1))])
n17 = int((X17.p >= t_star).sum())
print(f"\nthreshold chosen on 2017 (max F1): p >= {t_star:.3f} -> {n17:,} devices")
rows = []
for yr, (X, ev) in res.items():
    rows.append({"cohort": yr, "list": f"threshold p >= {t_star:.3f}", **evaluate(X, ev, X.p >= t_star)})
    top = X.p.rank(ascending=False, method="first") <= n17
    rows.append({"cohort": yr, "list": f"static top {n17:,}", **evaluate(X, ev, top)})
    rows.append({"cohort": yr, "list": "rule: recall in last 36 m", **evaluate(X, ev, X.hist36 > 0)})
    for t in (0.1, 0.2, 0.3, 0.5):
        rows.append({"cohort": yr, "list": f"p >= {t}", **evaluate(X, ev, X.p >= t)})
R = pd.DataFrame(rows)
R.to_csv(S + "threshold_eval.csv", index=False)
pd.set_option("display.width", 200)
print(R.round(3).to_string(index=False))
