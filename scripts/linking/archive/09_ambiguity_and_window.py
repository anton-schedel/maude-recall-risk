#!/usr/bin/env python3
"""Two design questions for the deterministic layer:

 A. Ambiguity - could a report belong to MORE THAN ONE recall of the same device?
    A1 recall side (full universe, 2013+): for each event, how many OTHER events of
       the same firm+code (FEI or fuzzy-matched name), or sharing a K/PMA number,
       or sharing a GTIN, were initiated within +-36 months?  If several recalls
       compete for the same device pool, the identifier layer cannot separate
       them - only reason text + timing can.
    A2 report side (sampled pools): share of pooled reports that sit in T1-T3
       pools of >1 sampled event (lower bound - only 310 events sampled).

 B. Window - is 36 months long enough / too long?
    B1 lead time of strong candidates (sim >= 0.60) in the sampled pools, by tier.
    B2 pool growth 24m -> 36m from the coverage table (and 12..60m once
       identifier_coverage_events_windows.csv exists).

Output: data/linking/ambiguity_window_summary.json (+ printed tables)
Run: .venv/bin/python scripts/linking/09_ambiguity_and_window.py
"""
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rules import LINK, SEM, build_event, load_recalls  # noqa: E402

W = 1095
cov = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
cov_ev = set(cov.res_event_number)
firm_matches = dict(zip(cov.res_event_number, cov.firm_matches))
by_event, _ = load_recalls()
E = {ev: build_event(rs, firm_matches.get(ev, "")) for ev, rs in by_event.items() if ev in cov_ev}
E = {ev: e for ev, e in E.items() if e["init"]}
out = {"n_events": len(E)}

# ---------------------------------------------------------------- A1 recall-side ambiguity
def competitors(keyfun):
    """for each event: number of other events sharing a key, initiated within +-W days"""
    idx = defaultdict(list)
    for ev, e in E.items():
        for k in keyfun(e):
            idx[k].append((e["init"], ev))
    n = {}
    for ev, e in E.items():
        others = set()
        for k in keyfun(e):
            for d, o in idx[k]:
                if o != ev and abs(d - e["init"]) <= W:
                    others.add(o)
        n[ev] = len(others)
    return pd.Series(n)


firm_code = competitors(lambda e: {(c, f) for c in e["codes"] for f in ({e["fei"]} if e["fei"] else set()) | set(e["names"])})
premarket = competitors(lambda e: e["ks"])
gtin = competitors(lambda e: e["gtins"])
A1 = {}
for name, s in (("same_firm_same_code", firm_code), ("same_premarket_number", premarket), ("same_gtin", gtin)):
    A1[name] = {"events_with_>=1_competitor_pct": round(100 * (s > 0).mean(), 1),
                "events_with_>=3_competitors_pct": round(100 * (s >= 3).mean(), 1),
                "median_competitors_if_any": int(s[s > 0].median()) if (s > 0).any() else 0,
                "p90_competitors": int(s.quantile(.9))}
# by class for the firm+code view
cls = cov.set_index("res_event_number")["class"]
A1["same_firm_same_code_by_class"] = {c: round(100 * (firm_code[cls[cls == c].index.intersection(firm_code.index)] > 0).mean(), 1)
                                      for c in sorted(cls.unique()) if c}
out["A1_recall_side_ambiguity_36m"] = A1

# ---------------------------------------------------------------- A2 report-side (sampled pools)
sc = pd.read_csv(SEM / "scores.csv.gz", dtype={"mdr_report_key": str, "res_event_number": str})
spec = sc[sc.tier.isin(["T1", "T2", "T3"])]
per_report = spec.groupby("mdr_report_key").res_event_number.nunique()
out["A2_report_side_sampled_pools"] = {
    "reports_in_T1_T3_pools": int(len(per_report)),
    "share_in_>1_event_pool_pct": round(100 * (per_report > 1).mean(), 2),
    "note": "lower bound: only 310 sampled events; the full-universe view is A1"}

# ---------------------------------------------------------------- B1 lead time of strong candidates
strong = sc[(sc.sim >= .6) & (sc.tier != "T5")]
lead = strong.days_before_recall / 30.44
B1 = {"n_candidates_sim_ge_060_T1_T4": int(len(strong)),
      "lead_months_quantiles": {q: round(float(lead.quantile(q)), 1) for q in (.1, .25, .5, .75, .9)},
      "share_within_12m_pct": round(100 * (lead <= 12).mean(), 1),
      "share_12_24m_pct": round(100 * ((lead > 12) & (lead <= 24)).mean(), 1),
      "share_24_36m_pct": round(100 * (lead > 24).mean(), 1),
      "by_tier_median_lead_months": {t: round(float((g.days_before_recall / 30.44).median()), 1) for t, g in strong.groupby("tier")}}
# per event: months between the FIRST strong candidate and the recall (earliest warning)
first = strong.groupby("res_event_number").days_before_recall.max() / 30.44
B1["earliest_strong_candidate_per_event_months_quantiles"] = {q: round(float(first.quantile(q)), 1) for q in (.25, .5, .75)}
# the same for the background pool (T5), to show whether "strong" T5 hits are time-structured at all
bg = sc[(sc.sim >= .6) & (sc.tier == "T5")]
B1["T5_background_share_within_12m_pct"] = round(100 * ((bg.days_before_recall / 30.44) <= 12).mean(), 1)
out["B1_lead_time_strong_candidates"] = B1

# ---------------------------------------------------------------- B2 pool growth by window
def growth(frame, windows):
    res = {}
    for w in windows:
        b = f"{w}_best_tier"
        res[w] = {"T1_pct": round(100 * (frame[b] == "T1").mean(), 1),
                  "T1_T2_pct": round(100 * frame[b].isin(["T1", "T2"]).mean(), 1),
                  "T1_T4_pct": round(100 * frame[b].isin(["T1", "T2", "T3", "T4"]).mean(), 1),
                  "T0_pct": round(100 * (frame[b] == "T0").mean(), 1),
                  "median_pool_T1_udi": int(pd.to_numeric(frame[f"{w}_T1_udi"]).replace(0, np.nan).median()),
                  "median_pool_T2": int(pd.to_numeric(frame[f"{w}_T3_premarket"]).replace(0, np.nan).median()),
                  "median_pool_T5": int(pd.to_numeric(frame[f"{w}_T5_code"]).replace(0, np.nan).median())}
    return res


out["B2_coverage_by_window"] = growth(cov, ["24m", "36m"])
wpath = LINK / "identifier_coverage_events_windows.csv"
if wpath.exists():
    cw = pd.read_csv(wpath, dtype=str, keep_default_na=False)
    ws = sorted({c.split("_")[0] for c in cw.columns if c.endswith("_best_tier")}, key=lambda s: int(s[:-1]))
    out["B2_coverage_by_window"] = growth(cw, ws)
    out["B2_windows_source"] = "identifier_coverage_events_windows.csv"

json.dump(out, open(LINK / "ambiguity_window_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
