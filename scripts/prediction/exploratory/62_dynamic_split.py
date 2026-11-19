"""EXPLORATORY (Anton 2026-10-30: "why does each model not say itself how many it adds to the list, instead of a fixed
40 / 50%?"). Two side models as in 61 A (horizon 24 months); the split of the slots is set by what each side expects to
contribute, not by per-device probabilities (history devices carry a much higher individual risk, so a merge by
probability starves the no-history side although it produces about 40% of the recalls).
Dynamic splits (time-correct):
  model    slots of a side proportional to the sum of its side model's probabilities (expected recalled devices)
  count    proportional to the side's actual recalled devices in the newest finished 24-month window (list of yr - 2)
  size     each side lists round(factor x expected count of the side) devices, factor common, tuned on 2017 so that the
           2017 total is 2,000 (total size then moves with the expectations)
compared with fixed shares 30 / 40 / 50% and the global model at the same total N = 2,000.
Usage: .venv/bin/python scripts/prediction/exploratory/62_dynamic_split.py"""
import ctypes
import glob
import sys

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
ctypes.CDLL(glob.glob(ROOT + "/.venv/lib/python3.9/site-packages/torch/lib/libomp.dylib")[0], mode=ctypes.RTLD_GLOBAL)
import lightgbm as lgb  # noqa: E402

sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
from pred_rules import PRED, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402
from wl_features import BOX, TRAIN_START, known_label, load  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
H = 730
N = 2000
D, COLS = load()
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
mk = lambda: lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, random_state=0)


def window(yr):
    X = D[D["T"] == yr * 12 - 1].copy()
    X["has_hist"] = X.hist36 > 0
    ev = rb[(rb.day_init >= mi_to_day(yr * 12)) & (rb.day_init < mi_to_day(yr * 12) + H)].merge(X[[*BOX, "has_hist"]], on=BOX)
    X["y"] = X.set_index(BOX).index.isin(set(map(tuple, ev[BOX].values)))
    return X, ev


def side_count(yr, h, cutoff_day):
    """recalled devices per side in the window of list year yr, counting only recalls public by cutoff_day"""
    X = D[D["T"] == yr * 12 - 1].copy()
    X["has_hist"] = X.hist36 > 0
    ev = rb[(rb.day_init >= mi_to_day(yr * 12)) & (rb.day_init < mi_to_day(yr * 12) + H) & (rb.day_public <= cutoff_day)]
    y = X.set_index(BOX).index.isin(set(map(tuple, ev[BOX].values)))
    return int(y[X.has_hist.values == h].sum())


C = {}
for yr in (2017, 2018, 2019):
    T0 = yr * 12
    tr = D[(D["T"] >= TRAIN_START) & (D["T"] + 25 <= T0)]
    y = known_label(tr, rb, T0, H)
    X, ev = window(yr)
    X["p"] = mk().fit(tr[COLS], y).predict_proba(X[COLS])[:, 1]
    X["p_side"] = np.nan
    for h in (True, False):
        m = (tr.hist36 > 0) == h
        X.loc[X.has_hist == h, "p_side"] = mk().fit(tr.loc[m, COLS], y[m]).predict_proba(X.loc[X.has_hist == h, COLS])[:, 1]
    C[yr] = (X, ev)
    exp_h, exp_n = X.p_side[X.has_hist].sum(), X.p_side[~X.has_hist].sum()
    print(f"{yr}: expected recalled devices history {exp_h:.0f} / no history {exp_n:.0f} (actual {int(X.y[X.has_hist].sum())} / "
          f"{int(X.y[~X.has_hist].sum())}); last finished window ({yr - 2}, public by the list date): {side_count(yr - 2, True, mi_to_day(T0))} / {side_count(yr - 2, False, mi_to_day(T0))}", flush=True)


def two_lists(X, ev, nh, nn):
    Hh = X[X.has_hist].sort_values("p_side", ascending=False).head(nh)
    Hn = X[~X.has_hist].sort_values("p_side", ascending=False).head(nn)
    lb = set(map(tuple, pd.concat([Hh, Hn])[BOX].values))
    out = {"listed": nh + nn, "nohist_slots": nn, "nohist_share": nn / max(nh + nn, 1)}
    for nm, e in (("hist_caught", ev[ev.has_hist]), ("nohist_caught", ev[~ev.has_hist]), ("all_caught", ev)):
        out[nm] = e[[tuple(b) in lb for b in e[BOX].values]].res_event_number.nunique() / e.res_event_number.nunique()
    return out


X17 = C[2017][0]
factor = N / (X17.p_side[X17.has_hist].sum() + X17.p_side[~X17.has_hist].sum())
rows = []
for yr, (X, ev) in C.items():
    nh_max = int(X.has_hist.sum())
    exp_h, exp_n = X.p_side[X.has_hist].sum(), X.p_side[~X.has_hist].sum()
    cnt_h, cnt_n = side_count(yr - 2, True, mi_to_day(yr * 12)), side_count(yr - 2, False, mi_to_day(yr * 12))
    variants = {f"fixed {int(s * 100)}%": round(s * N) for s in (0.3, 0.4, 0.5)}
    variants["dynamic: model expectation"] = round(N * exp_n / (exp_h + exp_n))
    variants["dynamic: last finished counts"] = round(N * cnt_n / (cnt_h + cnt_n))
    for nm, nn in variants.items():
        rows.append({"cohort": yr, "split": nm, **two_lists(X, ev, min(N - nn, nh_max), nn + max(0, N - nn - nh_max))})
    rows.append({"cohort": yr, "split": "dynamic size: factor x expectation per side",
                 **two_lists(X, ev, min(round(factor * exp_h), nh_max), round(factor * exp_n))})
    G = X.sort_values("p", ascending=False).head(N)
    lb = set(map(tuple, G[BOX].values))
    rows.append({"cohort": yr, "split": "global model (merge by probability)", "listed": N, "nohist_slots": int((~G.has_hist).sum()),
                 "nohist_share": float((~G.has_hist).mean()),
                 **{nm: e[[tuple(b) in lb for b in e[BOX].values]].res_event_number.nunique() / e.res_event_number.nunique()
                    for nm, e in (("hist_caught", ev[ev.has_hist]), ("nohist_caught", ev[~ev.has_hist]), ("all_caught", ev))}})
R = pd.DataFrame(rows)
R.to_csv(S + "dynamic_split_eval.csv", index=False)
pd.set_option("display.width", 220)
for col in ("nohist_share", "listed", "hist_caught", "nohist_caught", "all_caught"):
    print(f"\n{col}")
    print(R.pivot_table(index="split", columns="cohort", values=col, sort=False).round(3).to_string())
