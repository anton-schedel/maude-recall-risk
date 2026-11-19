"""EXPLORATORY (Anton 2026-11-02: "a list with a score that gets more information every month; each device's score goes
up or down and a tuned threshold decides which devices are on the list"). Design and bar: baselines section 27.
Two side models (history = hist36 > 0 in the scored month), trained each January (12-month label known by then),
applied to every month of the year. Compared at the same average list size:
  yearly            January list, dynamic split by model expectation (62), N = 2,000 / 1,000
  monthly ranked    every month the same side slots as the January list, re-ranked on the newest features
  living threshold  one probability threshold per side, tuned on 2017 to the January slots on average, fixed afterwards
An event is caught if one of its boxes is on the list of the month in which the recall is initiated. Denominator:
events with a box in the panel of the month before initiation (reachable then); the January-universe subset as in 64.
Then the miss diagnostics of 65 on the living list.
Usage: .venv/bin/python scripts/prediction/exploratory/66_living_list.py"""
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
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402
from wl_features import BOX, TRAIN_START, known_label, load  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
H = 365
NS = (2000, 1000)
D, COLS = load()
D["has_hist"] = D.hist36 > 0
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number").drop_duplicates(["res_event_number", *BOX])
J = pd.concat([pd.read_csv(S + f, dtype={"res_event_number": str}) for f in
               ("judge_confirmed_pairs_core_t1t3.csv.gz", "judge_confirmed_pairs_core_t4_snapshot_2026-11-02.csv.gz")])
J["day"] = pd.to_numeric(J.day, errors="coerce")
mk = lambda: lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, random_state=0)

YEAR = {}
for yr in (2017, 2018, 2019):
    T0 = yr * 12
    tr = D[(D["T"] >= TRAIN_START) & (D["T"] + 13 <= T0)]
    y = known_label(tr, rb, T0, H)
    XA = D[(D["T"] >= T0 - 1) & (D["T"] <= T0 + 10)].copy()          # features of the month before each list date
    XA["p"] = np.nan
    for h in (True, False):
        m = tr.has_hist.values == h
        XA.loc[XA.has_hist == h, "p"] = mk().fit(tr.loc[m, COLS], y[m]).predict_proba(XA.loc[XA.has_hist == h, COLS])[:, 1]
    XA["list_mi"] = XA["T"] + 1
    ev = rb[(rb.day_init >= mi_to_day(T0)) & (rb.day_init < mi_to_day(T0 + 12))].copy()
    ev["init_mi"] = ev.day_init.map(day_to_mi)
    YEAR[yr] = (XA, ev)
    print(yr, "scored", XA["T"].nunique(), "months", flush=True)


def jan_slots(XA, T0, N):
    X = XA[XA["T"] == T0 - 1]
    exp_h, exp_n = X.p[X.has_hist].sum(), X.p[~X.has_hist].sum()
    nn = round(N * exp_n / (exp_h + exp_n))
    return min(N - nn, int(X.has_hist.sum())), nn


def evaluate(XA, ev, on, T0, name, N):
    """on: boolean Series over XA rows = device on the list of month list_mi."""
    L = XA.loc[on, [*BOX, "list_mi", "has_hist"]]
    e = ev.merge(XA[[*BOX, "list_mi", "has_hist"]], left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])   # reachable then
    e["on"] = pd.MultiIndex.from_frame(e[[*BOX, "list_mi"]]).isin(pd.MultiIndex.from_frame(L[[*BOX, "list_mi"]]))
    per = e.groupby("res_event_number").agg(on=("on", "any"), hh=("has_hist", "any"))
    jan = set(map(tuple, XA[XA["T"] == T0 - 1][BOX].values))
    per["jan_univ"] = e.groupby("res_event_number").apply(lambda g: any(tuple(b) in jan for b in g[BOX].values))
    size = L.groupby("list_mi").size().reindex(range(T0, T0 + 12), fill_value=0)
    entering = L.assign(k=list(zip(L.firm_key, L.product_code))).groupby("list_mi").k.apply(set)
    churn = np.mean([len(entering.get(m, set()) - entering.get(m - 1, set())) for m in range(T0 + 1, T0 + 12)])
    return {"design": name, "N": N, "caught_all": per.on.mean(), "caught_hist": per.on[per.hh].mean(),
            "caught_nohist": per.on[~per.hh].mean(), "caught_jan_univ": per.on[per.jan_univ].mean(),
            "events": len(per), "avg_size": size.mean(), "max_size": size.max(), "nohist_share": (~L.has_hist).mean(),
            "entering_per_month": churn}, per


rows, thr, DIAG = [], {}, {}
for N in NS:
    for yr, (XA, ev) in YEAR.items():
        T0 = yr * 12
        nh, nn = jan_slots(XA, T0, N)
        r = XA.groupby(["T", "has_hist"]).p.rank(ascending=False, method="first")
        slots = np.where(XA.has_hist, nh, nn)
        jan_on = (XA["T"] == T0 - 1) & (r <= slots)
        jan_set = pd.MultiIndex.from_frame(XA.loc[jan_on, BOX])
        yearly_on = pd.MultiIndex.from_frame(XA[BOX]).isin(jan_set)          # the January list held all year
        rows.append(evaluate(XA, ev, yearly_on, T0, "yearly (January list)", N)[0] | {"cohort": yr})
        rows.append(evaluate(XA, ev, r <= slots, T0, "monthly ranked (same slots)", N)[0] | {"cohort": yr})
        if yr == 2017:          # tune: average monthly count above the threshold = January slots, per side
            thr[N] = {h: np.sort(XA.p[XA.has_hist == h].values)[::-1][12 * s - 1] for h, s in ((True, nh), (False, nn))}
        on = XA.p >= np.where(XA.has_hist, thr[N][True], thr[N][False])
        res, per = evaluate(XA, ev, on, T0, "living threshold (tuned 2017)", N)
        rows.append(res | {"cohort": yr})
        if N == 2000:
            DIAG[yr] = (XA, ev, on, per)
    print("thresholds", N, {k: round(v, 4) for k, v in thr[N].items()}, flush=True)

R = pd.DataFrame(rows)
R.to_csv(S + "living_list_eval.csv", index=False)
pd.set_option("display.width", 240)
for c in ("caught_all", "caught_hist", "caught_nohist", "caught_jan_univ", "avg_size", "max_size", "nohist_share", "entering_per_month"):
    print(f"\n{c}")
    print(R.pivot_table(index=["N", "design"], columns="cohort", values=c, sort=False).round(3).to_string())

# miss diagnostics on the living list, N = 2,000
out = []
for yr, (XA, ev, on, per) in DIAG.items():
    miss = per[~per.on].index
    e = ev[ev.res_event_number.isin(miss)].merge(XA[[*BOX, "list_mi", "vol12", "p", "has_hist"]], left_on=[*BOX, "init_mi"],
                                                  right_on=[*BOX, "list_mi"])
    e = e.sort_values("p", ascending=False).drop_duplicates("res_event_number")
    j = J[J.res_event_number.isin(miss)].merge(e[["res_event_number", "init_mi"]], on="res_event_number")
    warned = set(j[j.day < j.init_mi.map(mi_to_day)].res_event_number)
    e["warn_before"] = e.res_event_number.isin(warned)
    e["no_report12"] = e.vol12 == 0
    e["cohort"] = yr
    out.append(e)
M = pd.concat(out)
print("\nmissed events, living list N = 2,000: share with a confirmed warning before the list of the initiation month / no report in 12 months")
print(M.groupby(["cohort", "has_hist"])[["warn_before", "no_report12"]].mean().round(3).unstack().to_string())
print("n missed:", M.groupby(["cohort", "has_hist"]).size().unstack().to_string())
