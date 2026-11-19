"""EXPLORATORY (premise check for the clearance signal, 2026-10-27): is a device box without recall history more likely
to start a recall in the next 12 months shortly after a new clearance (510(k), PMA original or supplement)?
Device-months of boxes with hist36 == 0; label = a recall of the box initiated in months T+1 .. T+12.
(a) which: any clearance visible in the last 24 months vs none, Mantel-Haenszel risk ratio stratified by product code;
(b) when: recall rate by months since the last clearance, and the MH risk ratio 0-12 vs 25-60 months stratified by BOX
    (same device, different time); placebo = the same with clearance dates shifted 36 months earlier.
Periods: premise 2014-2016 (training era), replication 2018-2019 (labels end 2020-12).
Usage: .venv/bin/python scripts/prediction/exploratory/56_clearance_premise.py"""
import sys

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
sys.path.insert(0, ROOT + "/scripts/prediction")
from pred_rules import PRED, day_to_mi  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
BOX = ["firm_key", "product_code"]
D = pd.read_parquet(PRED / "panel_D_all.parquet", columns=[*BOX, "T", "hist36"]).drop_duplicates([*BOX, "T"])
D = D[(D.hist36 == 0) & (D["T"] >= 2014 * 12) & (D["T"] < 2020 * 12)].drop(columns="hist36")
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
rb["m"] = rb.day_init.map(day_to_mi)
pos = pd.concat([rb[BOX].assign(T=rb.m - k) for k in range(1, 13)]).drop_duplicates()
D = D.merge(pos.assign(y=1), on=[*BOX, "T"], how="left")
D["y"] = D.y.fillna(0)
K = pd.read_parquet(S + "clearances.parquet")
K["vm"] = K.day.map(day_to_mi)        # visible from this month on


def since(D, K, kinds, shift=0):
    """months since the last clearance of the given kinds visible at the end of month T (NaN = none)"""
    k = K[K.kind.isin(kinds)][[*BOX, "vm"]].assign(vm=lambda d: d.vm - shift).drop_duplicates().sort_values("vm")
    d = D[[*BOX, "T"]].reset_index().sort_values("T")
    m = pd.merge_asof(d, k, left_on="T", right_on="vm", by=BOX, direction="backward")
    return (m.set_index("index").sort_index()["T"] - m.set_index("index").sort_index().vm).reindex(D.index)


def mh_rr(df, expo, strata):
    """Mantel-Haenszel risk ratio of y for expo (bool) stratified by strata columns"""
    g = df.groupby(strata + [expo]).y.agg(["sum", "size"]).unstack(expo).dropna()
    if not len(g):
        return np.nan
    a, n1, c, n0 = g[("sum", True)], g[("size", True)], g[("sum", False)], g[("size", False)]
    n = n1 + n0
    return float((a * n0 / n).sum() / (c * n1 / n).sum())


KINDS = {"any": ["510k", "pma_orig", "pma_supp"], "510k": ["510k"],
         "pma design/process": ["pma_supp"]}
bins = [-1, 6, 12, 24, 36, 60, 1e9]
labs = ["0-6", "7-12", "13-24", "25-36", "37-60", "> 60"]
for per, (a, b) in (("premise 2014-2016", (2014, 2017)), ("replication 2018-2019", (2018, 2020))):
    P = D[(D["T"] >= a * 12) & (D["T"] < b * 12)].copy()
    print(f"\n== {per}: device-months {len(P):,}, base rate {P.y.mean():.3%}")
    for kn, kinds in KINDS.items():
        if kn == "pma design/process":
            kinds_k = K[(K.kind == "pma_supp") & K.reason.str.contains("Design|Process|Location")]
            s = since(P, kinds_k, ["pma_supp"])
        else:
            s = since(P, K, kinds)
        P["s"] = s
        P["recent"] = P.s <= 24
        tab = P.assign(b=pd.cut(P.s, bins, labels=labs).cat.add_categories("never").fillna("never")).groupby("b", observed=True).y.agg(["size", "mean"])
        w = P[P.s.notna()].copy()
        w["near"] = w.s <= 12
        w = w[(w.s <= 12) | ((w.s >= 25) & (w.s <= 60))]
        ps = since(P, K if kn != "pma design/process" else kinds_k, kinds if kn != "pma design/process" else ["pma_supp"], shift=36)
        pl = P.assign(s=ps)[ps.notna()].copy()
        pl["near"] = pl.s <= 12
        pl = pl[(pl.s <= 12) | ((pl.s >= 25) & (pl.s <= 60))]
        print(f"-- {kn}: which (recent <= 24 m vs none, by code) RR {mh_rr(P.assign(recent=P.recent), 'recent', ['product_code']):.2f}; "
              f"when (0-12 vs 25-60 m, same box) RR {mh_rr(w, 'near', BOX):.2f}, placebo (dates -36 m) {mh_rr(pl, 'near', BOX):.2f}")
        print("   rate by months since last clearance: " + ", ".join(f"{i} {r['mean']:.2%} (n={int(r['size']):,})" for i, r in tab.iterrows()))
