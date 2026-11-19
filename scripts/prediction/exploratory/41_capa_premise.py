"""EXPLORATORY (premise check A, laptop): analysis of capa_llm_results.jsonl (36_...) on capa_sample.parquet (35_...).
Share of manufacturer narratives with each answer by bin (near 0-6 m, mid 6-12 m, far 24-48 m before a no-history
recall of the same device; control devices), with Wilson 95% intervals. Timing test = near vs far (same devices);
"which" test = near vs control. Go criterion: a clear near > far difference (intervals apart) on a manufacturer-decision
answer (beyond_unit, action, confirmed defect with a named cause).
Usage: .venv/bin/python scripts/prediction/exploratory/41_capa_premise.py"""
import json

import numpy as np
import pandas as pd

S = "/Users/antonschedel/Documents/projects/thesis/data/prediction/exploratory/"
smp = pd.read_parquet(S + "capa_sample.parquet")
res = pd.DataFrame([json.loads(l) for l in open(S + "capa_llm_results.jsonl")],
                   columns=["item_id", "evaluated", "finding", "cause", "beyond_unit", "action"]).drop_duplicates("item_id")
x = smp.merge(res, on="item_id")
print(f"answered {len(x):,} of {len(smp):,}")
x["confirmed"] = x.finding.eq("CONFIRMED_DEFECT")
x["named_cause"] = x.cause.isin(["DESIGN", "MANUFACTURING", "SOFTWARE", "LABELING"])
x["confirmed_cause"] = x.confirmed & x.named_cause
x["beyond"] = x.beyond_unit.eq("YES")
x["act"] = x.action.eq("YES")
x["evald"] = x.evaluated.eq("EVALUATED")
for c in ("DESIGN", "MANUFACTURING", "SOFTWARE"):
    x["cause_" + c.lower()] = x.cause.eq(c)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - hw, c + hw


cols = ["evald", "confirmed", "named_cause", "confirmed_cause", "cause_design", "cause_manufacturing", "cause_software", "beyond", "act"]
order = ["near", "mid", "far", "control"]
rows = []
for b in order:
    g = x[x.bin == b]
    r = {"bin": b, "n": len(g)}
    for c in cols:
        p, lo, hi = wilson(int(g[c].sum()), len(g))
        r[c] = f"{100 * p:.1f} [{100 * lo:.1f}-{100 * hi:.1f}]"
    rows.append(r)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).set_index("bin").T.to_string())
# paired within recall: recalls with both near and far items
pr = x[x.bin.isin(["near", "far"])].groupby(["res_event_number", "bin"])[["beyond", "act", "confirmed_cause"]].mean().unstack("bin").dropna()
print(f"\npaired recalls with near and far items: {len(pr)}")
for c in ("beyond", "act", "confirmed_cause"):
    d = pr[(c, "near")] - pr[(c, "far")]
    print(f"  {c}: mean near-far {100 * d.mean():+.1f} pp (recalls near > far {float((d > 0).mean()):.0%}, near < far {float((d < 0).mean()):.0%})")
