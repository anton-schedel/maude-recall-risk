"""EXPLORATORY (premise check B, laptop): analysis of emergence_scores.parquet (38_...).
B1 (which reports): within the 12 months before a no-history recall (2014-2016), are the judge-confirmed precursor
    reports more novel against the device's own past (low max_past) and more recurring (rec7) than the other reports of
    the same device in the same window?  (AUC, shares)
B2 (when): share of device-months with >= 1 EMERGENT report in the last 3 months (novel: max_past < 0.7 or no past
    report; recurring: >= 2 other reports with similarity >= 0.7 within [month-2, month]) and emergent reports per
    report, by months before initiation (same devices), against control devices 2014-2016.
Usage: .venv/bin/python scripts/prediction/exploratory/39_emergence_premise.py"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

S = "/Users/antonschedel/Documents/projects/thesis/data/prediction/exploratory/"
BOX = ["firm_key", "product_code"]
E = pd.read_parquet(S + "emergence_scores.parquet")
E["novel"] = E.max_past < 0.7
E["emergent"] = E.novel & (E.rec7 >= 2)
cases = pd.read_parquet(S + "emergence_cases.parquet")
prec = pd.read_parquet(S + "emergence_precursors.parquet")
# B1
x = E.merge(cases, on=BOX)
x = x[(x.mi >= x.init_mi - 12) & (x.mi < x.init_mi) & x.res_event_number.isin(set(prec.res_event_number))]
pk = set(map(tuple, prec[["mdr_report_key", "res_event_number"]].values))
x["prec"] = [(k, e) in pk for k, e in zip(x.mdr_report_key, x.res_event_number)]
print(f"B1: reports in the 12 m before {x.res_event_number.nunique()} recalls with a confirmed precursor: {len(x):,}, precursors {x.prec.sum():,}")
print(f"   AUC novelty (1 - max_past): {roc_auc_score(x.prec, -x.max_past):.3f}; AUC recurrence rec7: {roc_auc_score(x.prec, x.rec7):.3f}")
print(x.groupby("prec").agg(novel=("novel", "mean"), emergent=("emergent", "mean"), max_past_median=("max_past", "median"), rec7_median=("rec7", "median")).round(3).to_string())
# within-recall: only recalls whose window holds both kinds
both = x.groupby("res_event_number").prec.transform(lambda s: s.any() and not s.all())
xb = x[both]
print(f"   same recall, both kinds ({xb.res_event_number.nunique()} recalls): AUC novelty {roc_auc_score(xb.prec, -xb.max_past):.3f}")
# B2
mon = E.groupby([*BOX, "mi"]).agg(n=("emergent", "size"), em=("emergent", "sum")).reset_index()


def window_stats(mon, T_list_by_box):
    rows = []
    for (fk, pc), g in mon.groupby(BOX):
        if (fk, pc) not in T_list_by_box:
            continue
        s_n = g.set_index("mi").n
        s_e = g.set_index("mi").em
        for T, lab in T_list_by_box[(fk, pc)]:
            w = (s_n.index >= T - 3) & (s_n.index < T)
            rows.append({"bin": lab, "n3": int(s_n[w].sum()), "em3": int(s_e[w].sum())})
    return pd.DataFrame(rows)


tl = {}
for r in cases.itertuples():
    for k in range(1, 37):
        lab = "01-06 m before" if k <= 6 else "07-12 m" if k <= 12 else "13-24 m" if k <= 24 else "25-36 m"
        tl.setdefault((r.firm_key, r.product_code), []).append((r.init_mi - k + 1, lab))
ctrl = pd.read_parquet(S + "emergence_controls.parquet")
for r in ctrl.itertuples():
    tl.setdefault((r.firm_key, r.product_code), []).extend((T, "control 2014-2016") for T in range(2014 * 12, 2017 * 12))
W = window_stats(mon, tl)
W = W[W.n3 > 0]
W["vol"] = pd.cut(W.n3, [0, 2, 10, 50, 10**9], labels=["1-2 reports", "3-10", "11-50", ">50"])
print("\nB2: device-months with reports in the last 3 months; share with >= 1 emergent report / emergent per report")
print(W.groupby("bin").apply(lambda g: pd.Series({"device-months": len(g), "any emergent": (g.em3 > 0).mean(), "emergent per report": g.em3.sum() / g.n3.sum()})).round(4).to_string())
print(W.pivot_table(index="bin", columns="vol", values="em3", aggfunc=lambda s: (s > 0).mean(), observed=True).round(3).to_string())
