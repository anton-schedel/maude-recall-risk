"""EXPLORATORY (Anton 2026-10-30: "aim for more recalls caught per year; is our design the best for that?"). One list
over all devices on January 1, horizon 12 months, metric = share of the year's recall EVENTS with a listed device.
Variants of the global model (all families, wl_features):
  binary            LightGBM, label "any recall of the device in the horizon" (as 59 / 60)
  poisson           LightGBM objective poisson, label = number of distinct recall events of the device in the horizon
                    (same time rule as label_known_at: initiated in the horizon AND public by the list date), so devices
                    with several recalls a year rank higher, matching the event metric
  binary tuned      small grid (num_leaves, min_child_samples, n_estimators) chosen on 2017 by events caught at N = 1,000
  ensemble          rank average of binary (5 seeds), HistGB, poisson
Bar (fixed before): +2 pp events caught at N = 1,000 over "binary" in 2017, holding in 2018 / 2019.
Usage: .venv/bin/python scripts/prediction/exploratory/63_max_recalls.py"""
import ctypes
import glob
import itertools
import sys

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
ctypes.CDLL(glob.glob(ROOT + "/.venv/lib/python3.9/site-packages/torch/lib/libomp.dylib")[0], mode=ctypes.RTLD_GLOBAL)
import lightgbm as lgb  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
from pred_rules import PRED, mi_to_day  # noqa: E402
from wl_features import BOX, TRAIN_START, known_label, load  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
H = 365
NS = (500, 1000, 2000)
D, COLS = load()
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number").drop_duplicates([*BOX, "res_event_number"])


def count_known_at(panel, cutoff_day):
    """Number of distinct recall events of the box initiated within H days from the first day of T+1 (the list date of row T) and public by the
    cutoff (the count version of replay.label_known_at)."""
    known = rb[rb.day_public <= cutoff_day]
    m = panel[BOX].assign(t0=(panel["T"] + 1).map(mi_to_day).values, row=np.arange(len(panel))).merge(known[[*BOX, "day_init"]], on=BOX, how="left")
    m["hit"] = (m.day_init >= m.t0) & (m.day_init <= m.t0 + H)
    return m.groupby("row").hit.sum().reindex(range(len(panel)), fill_value=0).values


PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.6, reg_lambda=1.0, verbose=-1)
clf = lambda seed=0, **kw: lgb.LGBMClassifier(**{**PARAMS, **kw, "random_state": seed})
GRID = list(itertools.product((15, 31, 63), (50, 100, 300), (300, 600, 1200)))


def caught(X, ev, score, N):
    lb = set(map(tuple, X.assign(s=score).sort_values("s", ascending=False).head(N)[BOX].values))
    out = {}
    for nm, e in (("all", ev), ("hist", ev[ev.has_hist]), ("nohist", ev[~ev.has_hist])):
        out[nm] = e[[tuple(b) in lb for b in e[BOX].values]].res_event_number.nunique() / e.res_event_number.nunique()
    return out


rows, best = [], None
for yr in (2017, 2018, 2019):
    T0 = yr * 12
    tr = D[(D["T"] >= TRAIN_START) & (D["T"] + 13 <= T0)]
    yc = count_known_at(tr, mi_to_day(T0))
    yb = (yc > 0).astype(int)
    X = D[D["T"] == T0 - 1].copy()
    X["has_hist"] = X.hist36 > 0
    ev = rb[(rb.day_init >= mi_to_day(T0)) & (rb.day_init < mi_to_day(T0) + H)].merge(X[[*BOX, "has_hist"]], on=BOX)
    sc = {}
    seeds = [clf(seed=s).fit(tr[COLS], yb).predict_proba(X[COLS])[:, 1] for s in range(5)]
    sc["binary"] = seeds[0]
    sc["poisson"] = lgb.LGBMRegressor(**{**PARAMS, "objective": "poisson", "random_state": 0}).fit(tr[COLS], yc).predict(X[COLS])
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[COLS], yb).predict_proba(X[COLS])[:, 1]
    rk = lambda a: pd.Series(a).rank().values
    sc["ensemble"] = sum(rk(s) for s in seeds) / 5 + rk(hgb) + rk(sc["poisson"])
    if yr == 2017:   # tuning only on the development cohort
        res = []
        for nl, mcs, ne in GRID:
            s = clf(num_leaves=nl, min_child_samples=mcs, n_estimators=ne).fit(tr[COLS], yb).predict_proba(X[COLS])[:, 1]
            res.append(((nl, mcs, ne), caught(X, ev, s, 1000)["all"]))
        best = max(res, key=lambda r: r[1])[0]
        print("tuning on 2017 (events caught at N = 1,000):", sorted(res, key=lambda r: -r[1])[:5], "| default", caught(X, ev, sc["binary"], 1000)["all"], flush=True)
    nl, mcs, ne = best
    sc["binary tuned"] = clf(num_leaves=nl, min_child_samples=mcs, n_estimators=ne).fit(tr[COLS], yb).predict_proba(X[COLS])[:, 1]
    for nm, s in sc.items():
        for N in NS:
            rows.append({"cohort": yr, "model": nm, "N": N, **caught(X, ev, s, N)})
    print(f"{yr}: devices {len(X):,}, recall events {ev.res_event_number.nunique()}, devices with >= 2 events in the year "
          f"{int((ev.groupby(BOX).res_event_number.nunique() >= 2).sum())}", flush=True)
R = pd.DataFrame(rows)
R.to_csv(S + "max_recalls_eval.csv", index=False)
pd.set_option("display.width", 220)
print(f"\nbest grid point (2017): num_leaves, min_child_samples, n_estimators = {best}")
print("\nevents caught (all)")
print(R.pivot_table(index="model", columns=["N", "cohort"], values="all", sort=False).round(3).to_string())
print("\nat N = 1,000: history / no-history events caught")
print(R[R.N == 1000].pivot_table(index="model", columns="cohort", values=["hist", "nohist"], sort=False).round(3).to_string())
