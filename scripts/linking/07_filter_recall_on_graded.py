#!/usr/bin/env python3
"""RECALL of the deterministic filter on hand-verified truth.

The 94 June-graded report-recall pairs (24 PLAUSIBLE precursors, 37 BORDERLINE,
33 SPURIOUS) were found by semantic similarity alone, without identifiers. If the
identifier layer is used as a pre-filter, which of these pairs survive, and at
which tier?  A PLAUSIBLE pair that lands in T5/T0 is a true precursor the
deterministic layer would throw away (or bury in the category haystack).

Also reports the pair's position relative to the 36m window (before / inside /
after initiation), since June pairs were not window-restricted.

Inputs : audit_labels graded CSV, semantic/narratives.csv.gz (report_number -> key),
         semantic/pool_index_rows.csv.gz, identifier_coverage_events.csv (firm names)
Output : data/linking/semantic/graded_pairs_tiers.csv + printed table
Run: .venv/bin/python scripts/linking/07_filter_recall_on_graded.py
"""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rules import LINK, ROOT, SEM, TIER_ORDER, best_tier, build_event, load_recalls, pair_subtiers, to_ord  # noqa: E402

g = pd.read_csv(ROOT / "data" / "audit_labels" / "extended_precision_graded_reason_only_stale.csv", dtype=str, keep_default_na=False)
narr = pd.read_csv(SEM / "narratives.csv.gz", dtype=str, keep_default_na=False).drop_duplicates("report_number").set_index("report_number")
rows_idx = pd.read_csv(SEM / "pool_index_rows.csv.gz", dtype=str, keep_default_na=False).set_index("mdr_report_key")
cov = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
firm_matches = dict(zip(cov.res_event_number, cov.firm_matches))
by_event, res2ev = load_recalls()

out = []
for r in g.itertuples(index=False):
    ev = res2ev.get(r.product_res_number)
    if not ev or r.report_number not in narr.index:
        out.append({"product_res_number": r.product_res_number, "report_number": r.report_number, "grade": r.grade, "best_tier": "n/a"})
        continue
    e = build_event(by_event[ev], firm_matches.get(ev, ""))
    key = narr.loc[r.report_number, "mdr_report_key"]
    row = rows_idx.loc[key].to_dict() if key in rows_idx.index else {}
    subs = pair_subtiers(e, row) if row else set()
    day = to_ord(row.get("date_received", "")) if row else None
    pos = "" if not (day and e["init"]) else ("inside_36m" if e["init"] - 1095 <= day < e["init"] else "before_36m" if day < e["init"] - 1095 else "after_initiation")
    out.append({"product_res_number": r.product_res_number, "res_event_number": ev, "report_number": r.report_number, "grade": r.grade,
                "sim_june": r.sim, "best_tier": best_tier(subs), "subtiers": ";".join(sorted(subs)), "window_position": pos,
                "report_brand": row.get("brand", ""), "report_mfr": row.get("mfr", ""), "recall_firm": e["firm"],
                "report_udi": row.get("udi", ""), "report_pma": row.get("pma_pmn", ""), "recall_has_gtin": int(bool(e["gtins"])),
                "recall_has_k": int(bool(e["ks"]))})
df = pd.DataFrame(out)
df.to_csv(SEM / "graded_pairs_tiers.csv", index=False)

print(f"graded pairs: {len(df)}; resolvable: {(df.best_tier != 'n/a').sum()}\n")
tab = pd.crosstab(df.grade, df.best_tier).reindex(columns=[t for t in TIER_ORDER + ["n/a"] if t in df.best_tier.unique()], fill_value=0)
print("best tier by grade:\n", tab, "\n")
pl = df[df.grade == "PLAUSIBLE"]
print("PLAUSIBLE kept by T1-T4 filter: {}/{}  ({:.0f}%)".format(pl.best_tier.isin(["T1", "T2", "T3", "T4"]).sum(), len(pl), 100 * pl.best_tier.isin(["T1", "T2", "T3", "T4"]).mean()))
print("PLAUSIBLE kept by T1-T2 filter: {}/{}".format(pl.best_tier.isin(["T1", "T2"]).sum(), len(pl)))
print("\nwindow position by grade:\n", pd.crosstab(df.grade, df.window_position), "\n")
print("PLAUSIBLE pairs outside T1-T4 (what the filter would lose):")
print(pl[~pl.best_tier.isin(["T1", "T2", "T3", "T4"])][["product_res_number", "report_number", "best_tier", "window_position", "report_brand", "report_mfr", "recall_firm", "report_udi", "report_pma", "recall_has_gtin", "recall_has_k"]].to_string(index=False))
