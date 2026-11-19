"""EXPLORATORY (Anton 2026-10-30: "then we do the miss analysis"). Which recall events does the yearly list not reach,
and why? List = section 23 ensemble over all devices (5 LightGBM seeds + HistGB + poisson, rank average), January 1,
horizon 12 months, N = 1,000, cohorts 2017 / 2018 / 2019. Questions and decision rule: baselines section 25.
  1. funnel over ALL events initiated in the year: mapped to a box -> box in the universe -> on the list
  2. outside the universe: company known in MAUDE, clearance visible on the list date, first report before the recall
  3. inside but missed: descriptors of the event's best-ranked box, caught vs missed vs non-recalled devices
Usage: .venv/bin/python scripts/prediction/exploratory/64_miss_analysis.py"""
import ctypes
import glob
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
H, N = 365, 1000
D, COLS = load()
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public", "cls", "root_cause"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", *BOX]].drop_duplicates()
clr = pd.read_parquet(S + "clearances.parquet", columns=[*BOX, "day"])
first_seen = D.groupby(BOX)["T"].min().rename("T_first").reset_index()
PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.6, reg_lambda=1.0, verbose=-1)


def count_known_at(panel, cutoff_day):
    """As 63: recall events of the box initiated within H days from T and public by the cutoff."""
    known = rb.merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
    known = known[known.day_public <= cutoff_day]
    m = panel[BOX].assign(t0=(panel["T"] + 1).map(mi_to_day).values, row=np.arange(len(panel))).merge(known[[*BOX, "day_init"]], on=BOX, how="left")
    m["hit"] = (m.day_init >= m.t0) & (m.day_init <= m.t0 + H)
    return m.groupby("row").hit.sum().reindex(range(len(panel)), fill_value=0).values


def ensemble(tr, X):
    yc = count_known_at(tr, mi_to_day(T0))
    yb = (yc > 0).astype(int)
    rk = lambda a: pd.Series(a).rank().values
    s = sum(rk(lgb.LGBMClassifier(**PARAMS, random_state=k).fit(tr[COLS], yb).predict_proba(X[COLS])[:, 1]) for k in range(5)) / 5
    s += rk(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[COLS], yb).predict_proba(X[COLS])[:, 1])
    s += rk(lgb.LGBMRegressor(**{**PARAMS, "objective": "poisson", "random_state": 0}).fit(tr[COLS], yc).predict(X[COLS]))
    return s


funnel, boxes_out, events_in = [], [], []
for yr in (2017, 2018, 2019):
    T0 = yr * 12
    d0 = mi_to_day(T0)
    tr = D[(D["T"] >= TRAIN_START) & (D["T"] + 13 <= T0)]
    X = D[D["T"] == T0 - 1].copy()
    X["score"] = ensemble(tr, X)
    X["rank"] = X.score.rank(ascending=False, method="first")
    X["recalled"] = X.set_index(BOX).index.isin(rb.set_index(BOX).index[rb.res_event_number.isin(
        rec.res_event_number[(rec.day_init >= d0) & (rec.day_init < d0 + H)])])
    ev = rec[(rec.day_init >= d0) & (rec.day_init < d0 + H)]
    eb = ev.merge(rb, on="res_event_number", how="left").merge(X[[*BOX, "rank"]], on=BOX, how="left")
    per = eb.groupby("res_event_number").agg(mapped=("firm_key", lambda s: s.notna().any()), best=("rank", "min"))
    per["in_univ"] = per.best.notna()
    per["caught"] = per.best <= N
    funnel.append({"cohort": yr, "events": len(per), "mapped": int(per.mapped.sum()), "in_universe": int(per.in_univ.sum()),
                   "caught": int(per.caught.sum())})
    # 2. mapped events with no box in the universe
    out_ev = per.index[per.mapped & ~per.in_univ]
    ob = eb[eb.res_event_number.isin(out_ev) & eb.firm_key.notna()][["res_event_number", *BOX, "day_init"]].drop_duplicates()
    ob["firm_known"] = ob.firm_key.isin(X.firm_key)
    seen = clr[clr.day + 30 <= d0].groupby(BOX).size().rename("n_clr").reset_index()
    ob = ob.merge(seen, on=BOX, how="left").merge(first_seen, on=BOX, how="left")
    ob["clearance"] = ob.n_clr.fillna(0) > 0
    ob["report_before_recall"] = ob.T_first.notna() & (ob.T_first.map(lambda t: mi_to_day(t) if t == t else np.nan) <= ob.day_init)
    boxes_out.append(ob.groupby("res_event_number")[["firm_known", "clearance", "report_before_recall"]].any().assign(cohort=yr))
    # 3. events inside the universe: descriptors of the best-ranked box
    bb = eb[eb["rank"].notna()].sort_values("rank").drop_duplicates("res_event_number")[["res_event_number", "cls", "root_cause", *BOX, "rank"]]
    bb = bb.merge(X.drop(columns=["rank"]), on=BOX, how="left").assign(cohort=yr, group=lambda d: np.where(d["rank"] <= N, "caught", "missed"))
    ctrl = X[~X.recalled].sample(5000, random_state=0).assign(cohort=yr, group="not recalled")
    events_in.append(pd.concat([bb, ctrl], ignore_index=True))
    print(funnel[-1], flush=True)

F = pd.DataFrame(funnel)
for c in ("mapped", "in_universe", "caught"):
    F[c + "_%"] = (100 * F[c] / F.events).round(1)
F["caught_of_reachable_%"] = (100 * F.caught / F.in_universe).round(1)
O = pd.concat(boxes_out)
E = pd.concat(events_in, ignore_index=True)
E.to_parquet(S + "miss_events.parquet", index=False)
pd.set_option("display.width", 220)
print("\n1. funnel over all recall events initiated in the year\n" + F.to_string(index=False))
print("\n2. mapped but outside the universe (share of these events)")
print(O.groupby("cohort")[["firm_known", "clearance", "report_before_recall"]].mean().round(3).to_string(), "\nn =", O.groupby("cohort").size().to_dict())

E["has_hist"] = E.hist36 > 0
E["no_reports12"] = E.vol12 == 0
E["reports12_1_2"] = E.vol12.between(1, 2)
E["young_lt24m"] = E.l_age < 24
E["small_company"] = E.co_reports12 < 10
E["clearance_24m"] = E.clr_n24 > 0
E["dev_class3"] = E.k_class == 3
E["implant"] = E.k_implant == 1
E["rank_1001_2000"] = E["rank"].between(N + 1, 2000)
E["rank_gt_5000"] = E["rank"] > 5000
desc = ["has_hist", "no_reports12", "reports12_1_2", "young_lt24m", "small_company", "clearance_24m", "dev_class3", "implant",
        "rank_1001_2000", "rank_gt_5000"]
print("\n3. inside the universe: share with each property (pooled 2017-2019)")
print(E.groupby("group")[desc].mean().T.round(3).to_string(), "\nn =", E.groupby("group").size().to_dict())
print("\nmissed, split by history")
M = E[E.group == "missed"]
print(M.groupby("has_hist")[desc[1:]].mean().T.round(3).to_string(), "\nn =", M.groupby("has_hist").size().to_dict())
print("\nper cohort: missed with no report in 12 months / young / rank 1,001-2,000")
print(M.groupby("cohort")[["no_reports12", "young_lt24m", "rank_1001_2000"]].mean().round(3).to_string())
print("\nrecall class and root cause (descriptive, root cause is set after the fact)")
R = E[E.group != "not recalled"]
print(pd.crosstab(R.cls, R.group, normalize="columns").round(3).to_string())
print(pd.crosstab(R.root_cause, R.group, normalize="columns").round(3).sort_values("missed", ascending=False).head(10).to_string())
