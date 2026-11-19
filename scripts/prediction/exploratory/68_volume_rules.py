"""EXPLORATORY (Anton 2026-11-02: "yes, both"): the list-size rule for the test years. Design and bar: baselines
section 29. Monthly re-ranked side lists (side models as in 66); per-side size = k_side x a volume predictor; volume
predictors are time-correct counts of recently recalled devices, optionally corrected for the publication delay.
Usage: .venv/bin/python scripts/prediction/exploratory/68_volume_rules.py"""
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
START = TRAIN_START
D, COLS = load()
D["has_hist"] = D.hist36 > 0
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number").drop_duplicates(["res_event_number", *BOX])
FULL = rb.assign(day_public=0)
RB = rb.assign(init_mi=rb.day_init.map(day_to_mi), pub_mi=rb.day_public.map(day_to_mi))
RB["delay"] = (RB.pub_mi - RB.init_mi).clip(lower=0)
RB["side"] = D.set_index([*BOX, "T"]).has_hist.reindex(pd.MultiIndex.from_arrays([RB.firm_key, RB.product_code, RB.init_mi - 1])).values
RB = RB[RB.side.notna()].copy()
RB["side"] = RB.side.astype(bool)
mk = lambda: lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, random_state=0)


def delay_cdf(m, h):
    """F(x) = P(public within x months of initiation), from recalls initiated 24-60 months before m (side h)."""
    old = RB[(RB.init_mi >= m - 60) & (RB.init_mi < m - 24) & (RB.pub_mi < m) & (RB.side == h)].delay.values   # public by m only
    return lambda x: np.maximum(np.searchsorted(np.sort(old), np.maximum(x, 0), side="right") / len(old), 0.05)


def count(m, lo, hi, h, corrected):
    """Distinct devices of side h with a recall initiated in [lo, hi), public before list month m."""
    x = RB[(RB.init_mi >= lo) & (RB.init_mi < hi) & (RB.pub_mi < m) & (RB.side == h)]
    if not corrected:
        return x[BOX].drop_duplicates().shape[0]
    w = 1 / delay_cdf(m, h)(m - 1 - x.init_mi.values)
    return x.assign(w=w).groupby(BOX).w.min().sum()


def full_count(lo, hi, h):
    x = RB[(RB.init_mi >= lo) & (RB.init_mi < hi) & (RB.side == h)]
    return x[BOX].drop_duplicates().shape[0]


PRED_RULES = {
    "last calendar year, public by Jan 1": lambda m, T0, h: count(T0, T0 - 12, T0, h, False),
    "last calendar year, delay-corrected": lambda m, T0, h: count(T0, T0 - 12, T0, h, True),
    "last 12 months, public by m (monthly)": lambda m, T0, h: count(m, m - 12, m, h, False),
    "last 12 months, delay-corrected (monthly)": lambda m, T0, h: count(m, m - 12, m, h, True),
    "reference: last calendar year, full knowledge (section 19, not time-correct)": lambda m, T0, h: full_count(T0 - 12, T0, h),
}

YEAR = {}
for yr in (2017, 2018, 2019):
    T0 = yr * 12
    tr = D[(D["T"] >= START) & (D["T"] + 13 <= T0)]
    y = known_label(tr, rb, T0, H)
    XA = D[(D["T"] >= T0 - 1) & (D["T"] <= T0 + 10)].copy()
    XA["p"] = np.nan
    for h in (True, False):
        m = tr.has_hist.values == h
        XA.loc[XA.has_hist == h, "p"] = mk().fit(tr.loc[m, COLS], y[m]).predict_proba(XA.loc[XA.has_hist == h, COLS])[:, 1]
    XA["y"] = label_known_at(XA.assign(T=XA["T"] + 1), FULL, cutoff_day=10 ** 7, horizon_days=H).values
    XA["list_mi"] = XA["T"] + 1
    XA["r"] = XA.groupby(["T", "has_hist"]).p.rank(ascending=False, method="first")
    ev = rb[(rb.day_init >= mi_to_day(T0)) & (rb.day_init < mi_to_day(T0 + 12))].copy()
    ev["init_mi"] = ev.day_init.map(day_to_mi)
    YEAR[yr] = (XA, ev)
    print(yr, "scored", flush=True)

# volume error per rule, side, cohort (averaged over the 12 list months)
V = []
for yr, (XA, ev) in YEAR.items():
    T0 = yr * 12
    for h in (True, False):
        actual = XA[XA.has_hist == h].groupby("list_mi").y.sum().reindex(range(T0, T0 + 12))
        # the same target counted like the predictors (side in the month before the recall, boxes entering later included)
        actual_c = np.mean([full_count(m, m + 12, h) for m in range(T0, T0 + 12)])
        for nm, f in PRED_RULES.items():
            pred = pd.Series([f(m, T0, h) for m in range(T0, T0 + 12)], index=actual.index)
            V.append({"rule": nm, "side": "history" if h else "no history", "cohort": yr, "pred": pred.mean(), "actual": actual.mean(),
                      "err_pct": 100 * (pred.mean() / actual.mean() - 1),
                      "actual_consistent": actual_c, "err_pct_consistent": 100 * (pred.mean() / actual_c - 1), "monthly_mape": 100 * (pred / actual - 1).abs().mean()})
V = pd.DataFrame(V)
pd.set_option("display.width", 260)
print("\nvolume error (%), average predicted vs actual devices with a recall in the next 12 months")
print(V.pivot_table(index=["rule", "side"], columns="cohort", values="err_pct", sort=False).round(1).to_string())
print("\nvolume error (%) against the target counted like the predictors (review 2026-11-09)")
print(V.pivot_table(index=["rule", "side"], columns="cohort", values="err_pct_consistent", sort=False).round(1).to_string())
print("\nactual per side:", V.drop_duplicates(["side", "cohort"]).pivot_table(index="side", columns="cohort", values="actual").round(0).to_string())


def evaluate(XA, ev, on, T0):
    L = XA.loc[on, [*BOX, "list_mi", "has_hist"]]
    e = ev.merge(XA[[*BOX, "list_mi", "has_hist"]], left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])
    e["on"] = pd.MultiIndex.from_frame(e[[*BOX, "list_mi"]]).isin(pd.MultiIndex.from_frame(L[[*BOX, "list_mi"]]))
    per = e.groupby("res_event_number").agg(on=("on", "any"), hh=("has_hist", "any"))
    size = L.groupby("list_mi").size().reindex(range(T0, T0 + 12), fill_value=0)
    return {"caught_all": per.on.mean(), "caught_hist": per.on[per.hh].mean(), "caught_nohist": per.on[~per.hh].mean(),
            "avg_size": size.mean(), "min_size": size.min(), "max_size": size.max()}


# lists: k_side tuned on 2017 to the January dynamic-split slots (average 2,000)
XA17 = YEAR[2017][0]
J17 = XA17[XA17["T"] == 2017 * 12 - 1]
nn = round(2000 * J17.p[~J17.has_hist].sum() / J17.p.sum())
slots17 = {True: 2000 - nn, False: nn}
rows = []
for nm, f in PRED_RULES.items():
    k = {h: slots17[h] / np.mean([f(m, 2017 * 12, h) for m in range(2017 * 12, 2017 * 12 + 12)]) for h in (True, False)}
    for yr, (XA, ev) in YEAR.items():
        T0 = yr * 12
        size = {(m, h): round(k[h] * f(m, T0, h)) for m in range(T0, T0 + 12) for h in (True, False)}
        on = XA.r <= np.array([size[(m, h)] for m, h in zip(XA.list_mi, XA.has_hist)])
        avg = {h: round(np.mean([size[(m, h)] for m in range(T0, T0 + 12)])) for h in (True, False)}
        const = XA.r <= np.where(XA.has_hist, avg[True], avg[False])
        rows.append({"rule": nm, "cohort": yr, **evaluate(XA, ev, on, T0),
                     "caught_const_same_avg": evaluate(XA, ev, const, T0)["caught_all"]})
for yr, (XA, ev) in YEAR.items():
    rows.append({"rule": "constant 2,000 (monthly ranked)", "cohort": yr,
                 **evaluate(XA, ev, XA.r <= np.where(XA.has_hist, slots17[True], slots17[False]), yr * 12)})
R = pd.DataFrame(rows)
R.to_csv(S + "volume_rules_eval.csv", index=False)
V.to_csv(S + "volume_rules_counts.csv", index=False)
for c in ("caught_all", "caught_const_same_avg", "caught_nohist", "avg_size", "min_size", "max_size"):
    print(f"\n{c}")
    print(R.pivot_table(index="rule", columns="cohort", values=c, sort=False).round(3).to_string())
