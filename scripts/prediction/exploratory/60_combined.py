"""EXPLORATORY (Anton 2026-10-30: "one final list from both lists"; "the threshold has room above"). Horizon 12 months,
list on January 1, all devices, all feature families (wl_features).
Lists compared at the same total size N and with thresholds:
  global      one LightGBM over all devices (as 59)
  split       one LightGBM trained on history device-months, one on no-history device-months; each scores its own
              devices, merged by probability (the merge decides how many slots each side gets)
Recalibration (time-correct): isotonic regression fitted on LAST year's list (its predictions and its now known 12-month
outcomes), applied to this year's probabilities; per side for split. Cohort 2016 serves only as the calibration year
for 2017.
Bars (fixed before): split >= global + 2 pp events caught at N = 500 / 1,000 in 2017, holding in 2018 / 2019;
recalibration brings the expected yearly count closer to the actual one and the threshold tuned on 2017 (max F1)
reaches at least the F1 of the static list of the 2017 size.
Usage: .venv/bin/python scripts/prediction/exploratory/60_combined.py"""
import ctypes
import glob
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = "/Users/antonschedel/Documents/projects/thesis"
ctypes.CDLL(glob.glob(ROOT + "/.venv/lib/python3.9/site-packages/torch/lib/libomp.dylib")[0], mode=ctypes.RTLD_GLOBAL)
import lightgbm as lgb  # noqa: E402

sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
from pred_rules import PRED, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402
from wl_features import BOX, TRAIN_START, known_label, load  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
H = 365
D, COLS = load()
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
mk = lambda: lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, random_state=0)
side = lambda d: np.where(d.hist36 > 0, "hist", "nohist")
C = {}
for yr in (2016, 2017, 2018, 2019):
    T0 = yr * 12
    tr = D[(D["T"] >= TRAIN_START) & (D["T"] + 13 <= T0)].copy()
    y = known_label(tr, rb, T0, H)
    X = D[D["T"] == T0 - 1].copy()
    X["side"] = side(X)
    X["p_global"] = mk().fit(tr[COLS], y).predict_proba(X[COLS])[:, 1]
    X["p_split"] = np.nan
    tr_side = side(tr)
    for sd in ("hist", "nohist"):
        m = tr_side == sd
        X.loc[X.side == sd, "p_split"] = mk().fit(tr.loc[m, COLS], y[m]).predict_proba(X.loc[X.side == sd, COLS])[:, 1]
    ev = rb[(rb.day_init >= mi_to_day(T0)) & (rb.day_init < mi_to_day(T0) + H)].merge(X[BOX], on=BOX)
    X["y"] = X.set_index(BOX).index.isin(set(map(tuple, ev[BOX].values)))
    C[yr] = (X, ev)
    print(f"{yr}: devices {len(X):,}, recalled {int(X.y.sum())}, events {ev.res_event_number.nunique()}", flush=True)

# recalibration on last year's list (labels of a 12-month list made on Jan 1 of yr-1 are known on Jan 1 of yr)
for yr in (2017, 2018, 2019):
    X, _ = C[yr]
    L, _ = C[yr - 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(L.p_global, L.y)
    X["p_global_cal"] = iso.predict(X.p_global)
    X["p_split_cal"] = np.nan
    for sd in ("hist", "nohist"):
        iso = IsotonicRegression(out_of_bounds="clip").fit(L.p_split[L.side == sd], L.y[L.side == sd])
        X.loc[X.side == sd, "p_split_cal"] = iso.predict(X.p_split[X.side == sd])


def evaluate(X, ev, listed):
    lb = set(map(tuple, X.loc[listed, BOX].values))
    tp = int((listed & X.y).sum())
    prec, rc = tp / max(int(listed.sum()), 1), tp / X.y.sum()
    return {"listed": int(listed.sum()), "hist_share": float((X.side[listed] == "hist").mean()) if listed.any() else np.nan,
            "precision": prec, "recall_devices": rc, "F1": 2 * prec * rc / max(prec + rc, 1e-9),
            "events_caught": ev[[tuple(b) in lb for b in ev[BOX].values]].res_event_number.nunique() / ev.res_event_number.nunique()}


SCORES = ["p_global", "p_split", "p_global_cal", "p_split_cal"]
rows = []
for yr in (2017, 2018, 2019):
    X, ev = C[yr]
    for sc in SCORES:
        rk = X[sc].rank(ascending=False, method="first")
        for N in (250, 500, 1000, 2000):
            rows.append({"cohort": yr, "score": sc, "rule": f"top {N}", **evaluate(X, ev, rk <= N)})
    rows.append({"cohort": yr, "score": "rule", "rule": "recall in last 36 m", **evaluate(X, ev, X.hist36 > 0)})
# thresholds tuned on 2017 (max F1), applied unchanged
X17, ev17 = C[2017]
for sc in SCORES:
    grid = np.unique(np.quantile(X17[sc], np.linspace(0.5, 0.999, 400)))
    t = float(grid[int(np.argmax([evaluate(X17, ev17, X17[sc] >= g)["F1"] for g in grid]))])
    n17 = int((X17[sc] >= t).sum())
    for yr in (2017, 2018, 2019):
        X, ev = C[yr]
        rows.append({"cohort": yr, "score": sc, "rule": f"threshold {t:.3f}", **evaluate(X, ev, X[sc] >= t)})
        rows.append({"cohort": yr, "score": sc, "rule": f"static top {n17}", **evaluate(X, ev, X[sc].rank(ascending=False, method="first") <= n17)})
R = pd.DataFrame(rows)
R.to_csv(S + "combined_eval.csv", index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 300)
print("\nexpected (sum of p) vs actual recalled devices")
for yr in (2017, 2018, 2019):
    X, _ = C[yr]
    print(yr, "actual", int(X.y.sum()), "|", " ".join(f"{sc} {X[sc].sum():.0f}" for sc in SCORES))
print("\nevents caught at fixed list size")
print(R[R.rule.str.startswith("top")].pivot_table(index="score", columns=["rule", "cohort"], values="events_caught").round(3).to_string())
print("\nhistory share of the list at N = 1,000:", R[R.rule == "top 1000"].pivot_table(index="score", columns="cohort", values="hist_share").round(2).to_string(), sep="\n")
print("\nthresholds (tuned on 2017) vs static list of the 2017 size")
print(R[R.rule.str.startswith(("threshold", "static"))][["cohort", "score", "rule", "listed", "precision", "recall_devices", "F1", "events_caught"]]
      .sort_values(["score", "rule", "cohort"]).round(3).to_string(index=False))
