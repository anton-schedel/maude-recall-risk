"""EXPLORATORY (Anton 2026-11-02: "the threshold has to adjust and learn from phases with more or fewer recalls; a
fixed 2,000 cannot improve"). Design and bar: baselines section 28.
Side models and monthly scores as in 66. Each January the side scores are recalibrated (isotonic) on the newest year
whose 12-month outcomes are known, scored by an auxiliary model that did not train on that year; a device is listed
in a month if its recalibrated probability >= c_side. Compared with the monthly ranked list at the same average size.
Usage: .venv/bin/python scripts/prediction/exploratory/67_adaptive_threshold.py"""
import ctypes
import glob
import sys

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
ctypes.CDLL(glob.glob(ROOT + "/.venv/lib/python3.9/site-packages/torch/lib/libomp.dylib")[0], mode=ctypes.RTLD_GLOBAL)
import lightgbm as lgb  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402

sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402
from wl_features import BOX, TRAIN_START, known_label, load  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
H = 365
START = TRAIN_START
D, COLS = load()
D["has_hist"] = D.hist36 > 0
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number").drop_duplicates(["res_event_number", *BOX])
FULL = rb.assign(day_public=0)            # evaluation only: every recall counted as known (true outcome)
mk = lambda: lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, random_state=0)


def side_models(tr, y):
    return {h: mk().fit(tr.loc[tr.has_hist.values == h, COLS], y[tr.has_hist.values == h]) for h in (True, False)}


def predict(models, X):
    p = pd.Series(np.nan, index=X.index)
    for h, m in models.items():
        p[X.has_hist == h] = m.predict_proba(X.loc[X.has_hist == h, COLS])[:, 1]
    return p


YEAR = {}
for yr in (2017, 2018, 2019):
    T0 = yr * 12
    tr = D[(D["T"] >= START) & (D["T"] + 13 <= T0)]
    main = side_models(tr, known_label(tr, rb, T0, H))
    trA = D[(D["T"] >= START) & (D["T"] + 25 <= T0)]
    aux = side_models(trA, known_label(trA, rb, T0 - 12, H))
    W = D[(D["T"] >= T0 - 24) & (D["T"] <= T0 - 13)]
    wy = known_label(W, rb, T0, H)
    ws = predict(aux, W)
    iso = {h: IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(ws[W.has_hist == h], wy[W.has_hist == h]) for h in (True, False)}
    XA = D[(D["T"] >= T0 - 1) & (D["T"] <= T0 + 10)].copy()
    XA["p"] = predict(main, XA)
    XA["q"] = np.nan
    for h in (True, False):
        XA.loc[XA.has_hist == h, "q"] = iso[h].predict(XA.loc[XA.has_hist == h, "p"])
    XA["y"] = label_known_at(XA.assign(T=XA["T"] + 1), FULL, cutoff_day=10 ** 7, horizon_days=H).values
    XA["list_mi"] = XA["T"] + 1
    ev = rb[(rb.day_init >= mi_to_day(T0)) & (rb.day_init < mi_to_day(T0 + 12))].copy()
    ev["init_mi"] = ev.day_init.map(day_to_mi)
    YEAR[yr] = (XA, ev)
    g = XA.groupby("has_hist")
    print(yr, "calibration window rate (hist / no hist):", wy[W.has_hist].mean().round(4), wy[~W.has_hist].mean().round(4),
          "| predicted vs actual recalled devices per month:",
          {h: (round(x.q.sum() / 12), round(x.y.sum() / 12)) for h, x in g}, flush=True)


def evaluate(XA, ev, on, T0):
    L = XA.loc[on, [*BOX, "list_mi", "has_hist"]]
    e = ev.merge(XA[[*BOX, "list_mi", "has_hist"]], left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])
    e["on"] = pd.MultiIndex.from_frame(e[[*BOX, "list_mi"]]).isin(pd.MultiIndex.from_frame(L[[*BOX, "list_mi"]]))
    per = e.groupby("res_event_number").agg(on=("on", "any"), hh=("has_hist", "any"))
    size = L.groupby("list_mi").size().reindex(range(T0, T0 + 12), fill_value=0)
    return {"caught_all": per.on.mean(), "caught_hist": per.on[per.hh].mean(), "caught_nohist": per.on[~per.hh].mean(),
            "avg_size": size.mean(), "min_size": size.min(), "max_size": size.max(), "nohist_share": (~L.has_hist).mean()}


def ranked_same_avg(XA, size_side):
    """Monthly ranked list with constant per-side slots = the adaptive list's average per-side size."""
    r = XA.groupby(["T", "has_hist"]).p.rank(ascending=False, method="first")
    return r <= np.where(XA.has_hist, size_side[True], size_side[False])


# c tuned on 2017 to an average of 2,000 with the side split of the January dynamic split (as 66)
XA17 = YEAR[2017][0]
J17 = XA17[XA17["T"] == 2017 * 12 - 1]
nn = round(2000 * J17.p[~J17.has_hist].sum() / J17.p.sum())
C_TUNED = {h: np.sort(XA17.q[XA17.has_hist == h].values)[::-1][12 * s - 1] for h, s in ((True, 2000 - nn), (False, nn))}
RULES = {"c = 0.05": {True: 0.05, False: 0.05}, "c = 0.10": {True: 0.10, False: 0.10}, "c = 0.20": {True: 0.20, False: 0.20},
         "c tuned on 2017 (avg 2,000)": C_TUNED}
print("c tuned on 2017:", {k: round(v, 4) for k, v in C_TUNED.items()})
rows = []
for yr, (XA, ev) in YEAR.items():
    T0 = yr * 12
    for nm, c in RULES.items():
        on = XA.q >= np.where(XA.has_hist, c[True], c[False])
        rows.append({"cohort": yr, "rule": nm, "design": "adaptive threshold", **evaluate(XA, ev, on, T0)})
        avg_side = {h: max(1, round(on[XA.has_hist == h].sum() / 12)) for h in (True, False)}
        rows.append({"cohort": yr, "rule": nm, "design": "monthly ranked, same average size", **evaluate(XA, ev, ranked_same_avg(XA, avg_side), T0)})
R = pd.DataFrame(rows)
R.to_csv(S + "adaptive_threshold_eval.csv", index=False)
pd.set_option("display.width", 240)
for c in ("caught_all", "caught_hist", "caught_nohist", "avg_size", "min_size", "max_size", "nohist_share"):
    print(f"\n{c}")
    print(R.pivot_table(index=["rule", "design"], columns="cohort", values=c, sort=False).round(3).to_string())

# Variant (added after the first run, same bar): list size from the recent recall volume, updated every month.
# Per side and month: k_side x number of distinct devices of that side (side in the month before their recall) with a
# recall initiated in the last 12 months and public by the list date; k_side tuned on 2017 to the January slots.
RB = rb.assign(init_mi=rb.day_init.map(day_to_mi), pub_mi=rb.day_public.map(day_to_mi))
side_at = D.set_index([*BOX, "T"]).has_hist
RB["side"] = side_at.reindex(pd.MultiIndex.from_arrays([RB.firm_key, RB.product_code, RB.init_mi - 1])).values
RB = RB[RB.side.notna()]


def recent_count(m, h):
    """Distinct devices of side h with a recall initiated in [m-12, m) and public before list month m."""
    x = RB[(RB.init_mi >= m - 12) & (RB.init_mi < m) & (RB.pub_mi < m) & (RB.side == h)]
    return x[BOX].drop_duplicates().shape[0]


slots17 = {True: 2000 - nn, False: nn}
k = {h: slots17[h] / np.mean([recent_count(m, h) for m in range(2017 * 12, 2017 * 12 + 12)]) for h in (True, False)}
print("\nk tuned on 2017 (devices listed per recently recalled device):", {h: round(v, 2) for h, v in k.items()})
rows2 = []
for yr, (XA, ev) in YEAR.items():
    T0 = yr * 12
    size = {(m, h): round(k[h] * recent_count(m, h)) for m in range(T0, T0 + 12) for h in (True, False)}
    r = XA.groupby(["T", "has_hist"]).p.rank(ascending=False, method="first")
    lim = np.array([size[(m, h)] for m, h in zip(XA.list_mi, XA.has_hist)])
    on = r <= lim
    avg_side = {h: round(np.mean([size[(m, h)] for m in range(T0, T0 + 12)])) for h in (True, False)}
    rows2.append({"cohort": yr, "design": "size from recent recall volume (monthly)", **evaluate(XA, ev, on, T0)})
    rows2.append({"cohort": yr, "design": "monthly ranked, same average size", **evaluate(XA, ev, ranked_same_avg(XA, avg_side), T0)})
    for h in (True, False):
        act = XA[XA.has_hist == h].groupby("list_mi").y.sum().mean()
        rc = np.mean([recent_count(m, h) for m in range(T0, T0 + 12)])
        print(yr, "history" if h else "no history", f"recent 12-month count {rc:.0f} vs actual next-12-month recalled devices {act:.0f} "
              f"({100 * (rc / act - 1):+.0f}%)")
R2 = pd.DataFrame(rows2)
for c in ("caught_all", "caught_hist", "caught_nohist", "avg_size", "min_size", "max_size"):
    print(f"\n{c}")
    print(R2.pivot_table(index="design", columns="cohort", values=c, sort=False).round(3).to_string())
