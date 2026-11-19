"""EXPLORATORY (Anton 2026-10-30, after 60: "don't walk away from the ground ideas"). Two parts, validation years only.
A. Two lists, each model selects its own candidates (horizon 24 months, as sections 15 / 18): one LightGBM trained on
   history device-months ranks the history devices, one trained on no-history device-months ranks the rest. For a
   total budget N (1,000 / 2,000 / 3,000) and a no-history share s (0 .. 0.6), the list = top (1-s)N history devices +
   top sN no-history devices; reported: recall events caught on each side and in total, next to the global model's
   top N. The split is a policy choice (value of a no-history catch); the curve shows its price.
B. Predicting the yearly number of recalled devices (horizon 12 months, list on January 1; global LightGBM as 59), to
   size a list or set a threshold: raw sum of p; sum of p scaled by last year's actual / predicted ratio; last year's
   count; linear trend over all earlier years (from 2014); and the same as a share of the device universe (which grows
   every year). Then list size = predicted count x factor (factor tuned on 2017 by max F1) vs the fixed list of the
   2017 size, F1 and events caught in 2018 / 2019.
Usage: .venv/bin/python scripts/prediction/exploratory/61_two_lists_counts.py"""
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
D, COLS = load()
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
mk = lambda: lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, random_state=0)
pd.set_option("display.width", 220)


def cohort(yr, H, split):
    T0 = yr * 12
    tr = D[(D["T"] >= TRAIN_START) & (D["T"] + (H // 30 + 1) <= T0)]
    y = known_label(tr, rb, T0, H)
    X = D[D["T"] == T0 - 1].copy()
    X["has_hist"] = X.hist36 > 0
    X["p"] = mk().fit(tr[COLS], y).predict_proba(X[COLS])[:, 1]
    if split:
        X["p_side"] = np.nan
        for h in (True, False):
            m = (tr.hist36 > 0) == h
            X.loc[X.has_hist == h, "p_side"] = mk().fit(tr.loc[m, COLS], y[m]).predict_proba(X.loc[X.has_hist == h, COLS])[:, 1]
    ev = rb[(rb.day_init >= mi_to_day(T0)) & (rb.day_init < mi_to_day(T0) + H)].merge(X[[*BOX, "has_hist"]], on=BOX)
    X["y"] = X.set_index(BOX).index.isin(set(map(tuple, ev[BOX].values)))
    return X, ev


def caught(ev, listed_boxes, side=None):
    e = ev if side is None else ev[ev.has_hist == side]
    all_ev = e.res_event_number.unique()
    hit = e[[tuple(b) in listed_boxes for b in e[BOX].values]].res_event_number.unique()
    return len(hit), len(all_ev)


# ---------------------------------------------------------------- A. two lists, budget split
rows = []
for yr in (2017, 2018, 2019):
    X, ev = cohort(yr, 730, split=True)
    Hh = X[X.has_hist].sort_values("p_side", ascending=False)
    Hn = X[~X.has_hist].sort_values("p_side", ascending=False)
    G = X.sort_values("p", ascending=False)
    for N in (1000, 2000, 3000):
        for s in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            nn = int(round(s * N))
            nh = min(N - nn, len(Hh))
            nn = N - nh                              # if the history side is exhausted, the rest goes to no history
            lb = set(map(tuple, pd.concat([Hh.head(nh), Hn.head(nn)])[BOX].values))
            (ch, th), (cn, tn), (ca, ta) = caught(ev, lb, True), caught(ev, lb, False), caught(ev, lb)
            rows.append({"cohort": yr, "N": N, "list": f"two lists, no-history share {s:.0%}", "nohist_slots": nn,
                         "hist_caught": ch / th, "nohist_caught": cn / tn, "all_caught": ca / ta})
        lb = set(map(tuple, G.head(N)[BOX].values))
        (ch, th), (cn, tn), (ca, ta) = caught(ev, lb, True), caught(ev, lb, False), caught(ev, lb)
        rows.append({"cohort": yr, "N": N, "list": "global model top N", "nohist_slots": int((~G.head(N).has_hist).sum()),
                     "hist_caught": ch / th, "nohist_caught": cn / tn, "all_caught": ca / ta})
    print(f"A {yr}: history devices {int(X.has_hist.sum()):,}, no-history devices {int((~X.has_hist).sum()):,}; "
          f"events touching history {ev[ev.has_hist].res_event_number.nunique()}, no history {ev[~ev.has_hist].res_event_number.nunique()}", flush=True)
A = pd.DataFrame(rows)
A.to_csv(S + "two_lists_eval.csv", index=False)
print("\nA. recall events caught (history / no history / all), mean over 2017-2019; per-cohort values in two_lists_eval.csv")
print(A.groupby(["N", "list"], sort=False)[["nohist_slots", "hist_caught", "nohist_caught", "all_caught"]].mean().round(3).to_string())
print("\nA. no-history caught by cohort (two lists vs global):")
print(A.pivot_table(index=["N", "list"], columns="cohort", values="nohist_caught", sort=False).round(3).to_string())

# ---------------------------------------------------------------- B. predicting the yearly count
C = {yr: cohort(yr, 365, split=False) for yr in (2015, 2016, 2017, 2018, 2019)}
# actual yearly counts from 2014 on (outcomes of earlier years, known at each list date)
act = {}
for yr in range(2014, 2020):
    X = D[D["T"] == yr * 12 - 1]
    e = rb[(rb.day_init >= mi_to_day(yr * 12)) & (rb.day_init < mi_to_day(yr * 12) + 365)].merge(X[BOX], on=BOX)
    act[yr] = (e[BOX].drop_duplicates().shape[0], len(X))
print("\nB. universe and recalled devices per year (list on Jan 1, 12 months):")
print(pd.DataFrame(act, index=["recalled devices", "devices"]).T.assign(share=lambda d: (d["recalled devices"] / d.devices).round(4)).to_string())
pred = []
for yr in (2017, 2018, 2019):
    X, _ = C[yr]
    Xp, _ = C[yr - 1]
    years = [y for y in act if y < yr]
    trend = np.polyval(np.polyfit(years, [act[y][0] for y in years], 1), yr)
    share_trend = np.polyval(np.polyfit(years, [act[y][0] / act[y][1] for y in years], 1), yr) * len(X)
    pred.append({"cohort": yr, "actual": act[yr][0], "raw sum of p": X.p.sum(),
                 "sum of p x last year's ratio": X.p.sum() * act[yr - 1][0] / Xp.p.sum(),
                 "last year's count": act[yr - 1][0], "linear trend (count)": trend,
                 "last year's share x universe": act[yr - 1][0] / act[yr - 1][1] * len(X), "linear trend (share) x universe": share_trend})
Pd = pd.DataFrame(pred).set_index("cohort")
print("\nB. predicted vs actual recalled devices")
print(Pd.round(0).to_string())
print("absolute error in %:")
print((Pd.drop(columns="actual").sub(Pd.actual, axis=0).abs().div(Pd.actual, axis=0) * 100).round(1).to_string())


def f1_at(X, ev, k):
    top = X.p.rank(ascending=False, method="first") <= k
    tp = int((top & X.y).sum())
    pr, rc = tp / k, tp / X.y.sum()
    lb = set(map(tuple, X.loc[top, BOX].values))
    return 2 * pr * rc / max(pr + rc, 1e-9), caught(ev, lb)[0] / ev.res_event_number.nunique(), pr, rc


rows = []
X17, ev17 = C[2017]
for meth in Pd.columns.drop("actual"):
    factors = np.arange(0.4, 2.51, 0.05)
    f = factors[int(np.argmax([f1_at(X17, ev17, int(round(fa * Pd.at[2017, meth])))[0] for fa in factors]))]
    for yr in (2017, 2018, 2019):
        X, ev = C[yr]
        k = int(round(f * Pd.at[yr, meth]))
        F1, ec, pr, rc = f1_at(X, ev, k)
        rows.append({"size from": meth, "factor": round(float(f), 2), "cohort": yr, "listed": k, "precision": pr, "recall_devices": rc, "F1": F1, "events_caught": ec})
k17 = rows[0]["listed"]
for yr in (2017, 2018, 2019):
    X, ev = C[yr]
    F1, ec, pr, rc = f1_at(X, ev, k17)
    rows.append({"size from": f"fixed N = {k17} (2017 optimum)", "factor": None, "cohort": yr, "listed": k17, "precision": pr, "recall_devices": rc, "F1": F1, "events_caught": ec})
B = pd.DataFrame(rows)
B.to_csv(S + "count_sizing_eval.csv", index=False)
print("\nB. list size from a predicted count (factor tuned on 2017) vs fixed N")
print(B.pivot_table(index="size from", columns="cohort", values=["listed", "F1", "events_caught"]).round(3).to_string())
