"""EXPLORATORY (Anton 2026-11-02: "why are the ones that are in MAUDE not on our lists? this is the easy lift; keep it
by device"). Same list as 64 (ensemble over all devices, N = 1,000, 12 months, cohorts 2017 / 2018 / 2019), events
whose device box is in the universe on January 1. Questions and bar: baselines section 26.
  1. timing: quarterly refresh (same model, features of the latest month, N = 1,000 at any time); reports and judge
     warnings of missed events before vs after January 1
  2. signal present but unused: judge-confirmed warning report visible before the list date (diagnostic only)
  3. neighbours: another box of the same company on the list (same review panel / any); link by FEI vs name
  4. rank gap; concentration in product codes / companies
Usage: .venv/bin/python scripts/prediction/exploratory/65_miss_deep.py"""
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
REFRESH = (0, 3, 6, 9)            # list dates: January 1, April 1, July 1, October 1 (features of the month before)
D, COLS = load()
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public", "cls"])
rbv = pd.read_parquet(PRED / "recall_boxes.parquet").drop_duplicates(["res_event_number", *BOX])
rb = rbv[["res_event_number", *BOX]]
panel = pd.read_csv(ROOT + "/data/linking/product_code_classification.csv", usecols=["product_code", "review_panel"]).drop_duplicates("product_code")
J = pd.concat([pd.read_csv(S + f, dtype={"res_event_number": str}).assign(run=r) for f, r in
               (("judge_confirmed_pairs_core_t1t3.csv.gz", "t1t3"), ("judge_confirmed_pairs_core_t4_snapshot_2026-11-02.csv.gz", "t4"))])
J["day"] = pd.to_numeric(J.day, errors="coerce")
PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.6, reg_lambda=1.0, verbose=-1)


def count_known_at(panel_rows, cutoff_day):
    """As 63 / 64: recall events of the box initiated within H days from the first day of T+1 and public by the cutoff."""
    known = rb.merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
    known = known[known.day_public <= cutoff_day]
    m = panel_rows[BOX].assign(t0=(panel_rows["T"] + 1).map(mi_to_day).values, row=np.arange(len(panel_rows))).merge(known[[*BOX, "day_init"]], on=BOX, how="left")
    m["hit"] = (m.day_init >= m.t0) & (m.day_init <= m.t0 + H)
    return m.groupby("row").hit.sum().reindex(range(len(panel_rows)), fill_value=0).values


def fit(tr, T0):
    yc = count_known_at(tr, mi_to_day(T0))
    yb = (yc > 0).astype(int)
    ms = [lgb.LGBMClassifier(**PARAMS, random_state=k).fit(tr[COLS], yb) for k in range(5)]
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[COLS], yb)
    poi = lgb.LGBMRegressor(**{**PARAMS, "objective": "poisson", "random_state": 0}).fit(tr[COLS], yc)
    rk = lambda a: pd.Series(a).rank().values
    return lambda X: (sum(rk(m.predict_proba(X[COLS])[:, 1]) for m in ms) / 5 + rk(hgb.predict_proba(X[COLS])[:, 1])
                      + rk(poi.predict(X[COLS])))


rows, keep = [], []
for yr in (2017, 2018, 2019):
    T0 = yr * 12
    d0 = mi_to_day(T0)
    score = fit(D[(D["T"] >= TRAIN_START) & (D["T"] + 13 <= T0)], T0)
    lists = {}
    for r in REFRESH:
        X = D[D["T"] == T0 - 1 + r].copy()
        X["rank"] = pd.Series(score(X)).rank(ascending=False, method="first").values
        lists[r] = X
    X0 = lists[0]
    ev = rec[(rec.day_init >= d0) & (rec.day_init < d0 + H)]
    eb = ev.merge(rbv, on="res_event_number").merge(X0[[*BOX, "rank"]], on=BOX)          # boxes in the universe on Jan 1
    per = eb.sort_values("rank").drop_duplicates("res_event_number").set_index("res_event_number")
    per["caught"] = per["rank"] <= N
    # 1. quarterly refresh: on the list at the last refresh before initiation / at any refresh before initiation
    allb = ev.merge(rbv, on="res_event_number")[["res_event_number", "day_init", *BOX]]
    for r in REFRESH:
        top = lists[r][lists[r]["rank"] <= N][BOX].assign(on=1)
        hit = allb.merge(top, on=BOX, how="left").assign(ok=lambda d: d.on.fillna(0).astype(bool) & (d.day_init >= mi_to_day(T0 + r)))
        per[f"on_q{r}"] = hit.groupby("res_event_number").ok.any().reindex(per.index, fill_value=False)
        per[f"before_q{r}"] = per.day_init >= mi_to_day(T0 + r)
    last = np.select([per.before_q9, per.before_q6, per.before_q3], [per.on_q9, per.on_q6, per.on_q3], per.on_q0)
    per["caught_refresh_last"] = last.astype(bool)
    per["caught_refresh_any"] = per[[f"on_q{r}" for r in REFRESH]].any(axis=1)
    # reports of the box before / after the list date (counts of the panel month before initiation vs Jan 1)
    mi = per.day_init.map(lambda d: int(np.searchsorted([mi_to_day(m) for m in range(T0, T0 + 13)], d, side="right")) - 1 + T0)
    vi = per[BOX].assign(T=mi.values - 1).merge(D[[*BOX, "T", "vol12"]], on=[*BOX, "T"], how="left").vol12.fillna(0).values
    per["vol12_list"] = X0.set_index(BOX).vol12.reindex(pd.MultiIndex.from_frame(per[BOX])).values
    per["vol12_init"] = vi
    # 2. judge-confirmed warning reports (any tier) before the list date / between list date and initiation
    j = J[J.res_event_number.isin(per.index)].merge(per[["day_init"]], left_on="res_event_number", right_index=True)
    for nm, m in (("warn_before_list", j.day < d0), ("warn_after_list", (j.day >= d0) & (j.day < j.day_init))):
        for run in ("t1t3", "t4"):
            per[f"{nm}_{run}"] = per.index.isin(j[m & (j.run == run)].res_event_number)
    # 3. neighbours on the Jan 1 list
    top0 = X0[X0["rank"] <= N].merge(panel, on="product_code", how="left")
    p = per.reset_index().merge(panel, on="product_code", how="left")
    per["firm_on_list"] = p.firm_key.isin(top0.firm_key).values
    per["firm_panel_on_list"] = pd.MultiIndex.from_frame(p[["firm_key", "review_panel"]]).isin(pd.MultiIndex.from_frame(top0[["firm_key", "review_panel"]]))
    per["code_other_firm_on_list"] = [((top0.product_code == c) & (top0.firm_key != f)).any() for f, c in per[BOX].values]
    per["has_hist"] = X0.set_index(BOX).hist36.reindex(pd.MultiIndex.from_frame(per[BOX])).values > 0
    per["cohort"] = yr
    top0[[*BOX, "rank"]].assign(cohort=yr).to_parquet(S + f"miss_deep_list_{yr}.parquet", index=False)
    keep.append(per.reset_index())
    print(yr, "reachable", len(per), "caught Jan list", int(per.caught.sum()), "| refresh last", int(per.caught_refresh_last.sum()),
          "| refresh any", int(per.caught_refresh_any.sum()), flush=True)

E = pd.concat(keep, ignore_index=True)
E.to_parquet(S + "miss_deep_events.parquet", index=False)
pd.set_option("display.width", 220)
print("\n1. caught of reachable events: January list vs quarterly refresh (N = 1,000 at any time)")
print((100 * E.groupby("cohort")[["caught", "caught_refresh_last", "caught_refresh_any"]].mean()).round(1).to_string())
print((100 * E.groupby(["cohort", "has_hist"])[["caught", "caught_refresh_last"]].mean()).round(1).unstack().to_string())
M = E[~E.caught].copy()
M["no_report_at_list"] = M.vol12_list == 0
M["reports_grew"] = M.vol12_init > M.vol12_list
cols = ["no_report_at_list", "reports_grew", "warn_before_list_t1t3", "warn_before_list_t4", "warn_after_list_t1t3", "warn_after_list_t4",
        "firm_on_list", "firm_panel_on_list", "code_other_firm_on_list"]
M["link_fei"] = M.via == "fei"
cols += ["link_fei"]
E["link_fei"] = E.via == "fei"
print("\n2-3. missed events (Jan list): share with each property, by history | caught events for comparison")
print(M.groupby("has_hist")[cols].mean().T.round(3).assign(caught=E[E.caught][[c for c in cols if c in E]].mean().round(3)).to_string())
print("n missed:", M.groupby("has_hist").size().to_dict())
M["any_warn_before"] = M.warn_before_list_t1t3 | M.warn_before_list_t4
print("\nmissed with a confirmed warning before the list date, by rank bucket")
M["bucket"] = pd.cut(M["rank"], [N, 2000, 5000, 10000, 1e9], labels=["1-2k", "2-5k", "5-10k", ">10k"])
print(M.groupby("bucket", observed=True).agg(n=("any_warn_before", "size"), warn=("any_warn_before", "mean"),
                                             no_report=("no_report_at_list", "mean")).round(3).to_string())
print("\n4. concentration: top product codes / companies among missed events")
print(M.product_code.value_counts().head(12).to_dict())
print(M.firm_key.value_counts().head(12).to_dict())
print("share of missed events in the 20 most frequent codes:", round(M.product_code.value_counts().head(20).sum() / len(M), 3))
M["any_warn_before"] = M.warn_before_list_t1t3 | M.warn_before_list_t4
print("\nmissed events with any confirmed warning before the list date:", int(M.any_warn_before.sum()), "of", len(M),
      "| per cohort", M.groupby("cohort").any_warn_before.sum().to_dict())
print("missed by link: code on the list under another firm key (fei vs name link)")
print(M.groupby("via")[["code_other_firm_on_list", "firm_on_list"]].mean().round(3).assign(n=M.groupby("via").size()).to_string())
