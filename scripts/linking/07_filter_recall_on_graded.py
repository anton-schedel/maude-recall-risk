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

import sys
from pathlib import Path
from typing import Any, cast

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import (  # noqa: E402
    FORWARD_WINDOW,
    LINK,
    ROOT,
    SEM,
    TIER_ORDER,
    Day,
    RecallEvent,
    best_tier,
    build_event,
    load_recalls,
    pair_subtiers,
    to_ord,
)

GRADED_PAIRS = ROOT / "data" / "audit_labels" / "extended_precision_graded_reason_only_stale.csv"
OUT = SEM / "graded_pairs_tiers.csv"
FIRM_TIERS = ["T1", "T2", "T3", "T4"]  # the tiers the deterministic filter keeps
LOST_PAIR_COLUMNS = [
    "product_res_number",
    "report_number",
    "best_tier",
    "window_position",
    "report_brand",
    "report_mfr",
    "recall_firm",
    "report_udi",
    "report_pma",
    "recall_has_gtin",
    "recall_has_k",
]


def window_position(day: Day | None, event: RecallEvent) -> str:
    """Where the report was received relative to the 36 months before initiation; '' if a date is missing."""
    init = event["init"]
    if not (day and init):
        return ""
    if init - FORWARD_WINDOW <= day < init:
        return "inside_36m"
    return "before_36m" if day < init - FORWARD_WINDOW else "after_initiation"


def tier_rows() -> pd.DataFrame:
    """One row per graded pair with the best identifier tier between its report and its recall."""
    graded = pd.read_csv(GRADED_PAIRS, dtype=str, keep_default_na=False)
    narratives = (
        pd.read_csv(SEM / "narratives.csv.gz", dtype=str, keep_default_na=False)
        .drop_duplicates("report_number")
        .set_index("report_number")
    )
    index_rows = pd.read_csv(SEM / "pool_index_rows.csv.gz", dtype=str, keep_default_na=False).set_index(
        "mdr_report_key"
    )
    coverage = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
    firm_matches = dict(zip(coverage.res_event_number, coverage.firm_matches))
    by_event, event_of_product = load_recalls()

    rows: list[dict[str, Any]] = []
    for pair in graded.itertuples(index=False):
        event_number = event_of_product.get(pair.product_res_number)  # pyright: ignore[reportArgumentType]
        if not event_number or pair.report_number not in narratives.index:
            rows.append(
                {
                    "product_res_number": pair.product_res_number,
                    "report_number": pair.report_number,
                    "grade": pair.grade,
                    "best_tier": "n/a",
                }
            )
            continue
        event = build_event(by_event[event_number], firm_matches.get(event_number, ""))
        report_key = cast(str, narratives.loc[str(pair.report_number), "mdr_report_key"])
        report: dict[str, Any] = {}
        if report_key in index_rows.index:
            report = cast(dict[str, Any], cast(pd.Series, index_rows.loc[report_key]).to_dict())
        subtiers = pair_subtiers(event, report) if report else set()
        day = to_ord(report.get("date_received", "")) if report else None
        rows.append(
            {
                "product_res_number": pair.product_res_number,
                "res_event_number": event_number,
                "report_number": pair.report_number,
                "grade": pair.grade,
                "sim_june": pair.sim,
                "best_tier": best_tier(subtiers),
                "subtiers": ";".join(sorted(subtiers)),
                "window_position": window_position(day, event),
                "report_brand": report.get("brand", ""),
                "report_mfr": report.get("mfr", ""),
                "recall_firm": event["firm"],
                "report_udi": report.get("udi", ""),
                "report_pma": report.get("pma_pmn", ""),
                "recall_has_gtin": int(bool(event["gtins"])),
                "recall_has_k": int(bool(event["ks"])),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Write the tier of every graded pair and print what the filter keeps of the plausible pairs."""
    pairs = tier_rows()
    pairs.to_csv(OUT, index=False)

    print(f"graded pairs: {len(pairs)}; resolvable: {(pairs.best_tier != 'n/a').sum()}\n")
    tiers_present = [tier for tier in [*TIER_ORDER, "n/a"] if tier in pairs.best_tier.unique()]
    by_grade = pd.crosstab(pairs.grade, pairs.best_tier).reindex(columns=tiers_present, fill_value=0)
    print("best tier by grade:\n", by_grade, "\n")
    plausible = pairs[pairs.grade == "PLAUSIBLE"]
    kept = plausible.best_tier.isin(FIRM_TIERS)
    print(f"PLAUSIBLE kept by T1-T4 filter: {kept.sum()}/{len(plausible)}  ({100 * kept.mean():.0f}%)")
    print(f"PLAUSIBLE kept by T1-T2 filter: {plausible.best_tier.isin(['T1', 'T2']).sum()}/{len(plausible)}")
    print("\nwindow position by grade:\n", pd.crosstab(pairs.grade, pairs.window_position), "\n")
    print("PLAUSIBLE pairs outside T1-T4 (what the filter would lose):")
    print(plausible[~kept][LOST_PAIR_COLUMNS].to_string(index=False))


if __name__ == "__main__":
    main()
