#!/usr/bin/env python3
"""Can pre-recall reports be used reliably, and which reports are recall responses?

Joins the report-integrity index (10) with the candidate table (03, EVENTS=all) and the
recall events, and answers:

 A. Corpus: how common are follow-ups, late modifications (date_changed), the remedial
    'Recall' flag, a filled removal_correction_number, and recall language in the event
    description vs the manufacturer narrative - by year.
 B. Candidate pairs (report received BEFORE the matched recall's initiation):
    share whose record was modified after initiation (date_changed > init), share with
    the remedial 'Recall' flag, share whose EVENT DESCRIPTION mentions a recall (the text
    we embed), share whose manufacturer narrative does - by tier.
    -> if desc_recall is ~0 before initiation, the embedded text is clean.
 C. Recall flag semantics: among flagged reports matched to a recall by exact key
    (GTIN / premarket number), how many were received before vs after initiation
    (trigger reports vs echo), and how well the flag + removal_correction_number cover
    the post-initiation echo.
 D. removal_correction_number: fill, format (Z-xxxx-yyyy vs other), and whether it names
    the matched recall (direct report->recall link).
 E. Echo attribution by time alone: share of candidate pairs received after an earlier
    same-firm+code recall (rules.prior_recalls), recall-mark rates with vs without such a prior,
    first-recall event count.
 F. (echo design E1, docs/echo-attribution-2026-09-13.md) REPORT -> RECALL LINKS from the
    correction number and from recall ids in the text blocks (rules.parse_recall_ids):
    Z number -> product_res_number -> event; 'RES n' -> event; firm 806 number (registration
    number + report date) -> the firm's recall initiated within +-45 days of that date.
    A link whose recall was initiated on/before date_received = the report is a recall response
    or continuation of that recall ('echo'); initiated after date_received = the manufacturer's
    own retrospective attribution ('precursor_label', evaluation label only, never a feature).
    -> data/linking/report_recall_links.parquet + section F of the summary.
    ONLY=links runs section F alone.

Output: data/linking/report_integrity_summary.json (+ printed tables)
Run: .venv/bin/python scripts/linking/11_report_integrity_analysis.py
     ONLY=links .venv/bin/python scripts/linking/11_report_integrity_analysis.py
"""

import glob
import gzip
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import IDX, LINK, Day, load_recalls, parse_recall_ids, prior_recalls, to_ord  # noqa: E402

type Summary = dict[str, Any]
type EventNumber = str
type Link = tuple[str, str]  # (link type "z" | "res" | "f806", source "rcn" | "text")
type FirmRecalls = dict[str, set[tuple[Day, EventNumber]]]  # FEI -> (initiation day, event) of the firm's recalls

INT = LINK / "report_integrity"
CAND = LINK / "candidates" / "candidate_table.parquet"
SUMMARY = LINK / "report_integrity_summary.json"
LINKS = LINK / "report_recall_links.parquet"
# legacy pattern for sections C/D (names-this-recall check); section F uses rules.parse_recall_ids
ZPAT = re.compile(r"Z-?\d{4}-?\d{4}", re.I)
RESPAT = re.compile(r"RES\s*-?\s*(\d{4,7})", re.I)
ONLY = os.environ.get("ONLY", "")
F806_TOL = int(os.environ.get("F806_TOL", 45))  # days between an 806 report date and the recall's initiation

INDEX_COLUMNS = [
    "mdr_report_key",
    "date_received",
    "date_changed",
    "report_source_code",
    "n_suppl_fda",
    "followup",
    "remedial_recall",
    "removal_correction_number",
    "desc_recall",
    "desc_recall_broad",
    "mfr_recall",
    "mfr_recall_broad",
    "n_text_mfr",
    "desc_len",
]
INDEX_DTYPES = {
    "mdr_report_key": str,
    "removal_correction_number": str,
    "text_recall_ids": str,
    "date_received": str,
    "date_changed": str,
    "report_source_code": "category",
}
NO_CORRECTION_NUMBER = ["", "NA", "N/A", "NONE", "UNK", "UNKNOWN", "N.A.", "NOT APPLICABLE", "0"]
DAYS_PER_MONTH = 30.44
FIRST_YEAR = "2013"
FLAGS = [
    "followup",
    "remedial_recall",
    "rcn_filled",
    "rcn_z",
    "desc_recall",
    "desc_recall_broad",
    "mfr_recall",
    "mfr_recall_broad",
]
FIRM_TIERS = ["T1", "T2", "T3", "T4"]
EXACT_KEY_WINDOW_DAYS = 730
MIN_REPORTS_PER_SOURCE = 10000
MIN_PAIRS_PER_SOURCE = 1000
NEVER = 10**9  # a day after every report, for pairs without an earlier recall


def to_day(dates: pd.Series) -> pd.Series:
    """Dates written as YYYYMMDD as ordinal days; -1 for anything that is not a date."""
    parsed = pd.to_datetime(dates, format="%Y%m%d", errors="coerce")
    epoch = pd.Timestamp("1970-01-01")
    return ((parsed - epoch).dt.days + epoch.toordinal()).fillna(-1).astype(np.int64)


def load_integrity_index() -> tuple[pd.DataFrame, bool]:
    """The report-integrity index of all reports with a valid day of receipt.

    Adds day, changed (ordinal days), year, rcn_filled (a real correction number) and rcn_z (it looks like a recall
    number). The second value says whether the index has the column text_recall_ids (v2).
    """
    shard_files = sorted(glob.glob(str(INT / "*.csv.gz")))
    columns = list(INDEX_COLUMNS)
    has_text_ids = "text_recall_ids" in pd.read_csv(shard_files[0], nrows=0).columns
    if has_text_ids:
        columns.append("text_recall_ids")
    parts: list[pd.DataFrame] = []
    for shard_file in shard_files:
        shard = pd.read_csv(shard_file, dtype=INDEX_DTYPES, usecols=columns, keep_default_na=False)  # pyright: ignore[reportArgumentType]
        shard["day"] = to_day(shard.date_received)
        shard["changed"] = to_day(shard.date_changed)
        shard["year"] = shard.date_received.str[:4]
        correction_number = shard.removal_correction_number.str.strip().str.upper()
        shard["rcn_filled"] = (~correction_number.isin(NO_CORRECTION_NUMBER)).astype(np.int8)
        shard["rcn_z"] = shard.removal_correction_number.str.contains(ZPAT, regex=True).astype(np.int8)
        parts.append(shard.drop(columns=["date_received", "date_changed"]))
    reports = pd.concat(parts, ignore_index=True)
    del parts
    return reports[reports.day > 0], has_text_ids


# ---------------------------------------------------------------- F. report -> recall links (E1)
def recalls_by_firm(by_event: dict[Any, list[dict[str, Any]]], event_init: dict[Any, Day | None]) -> FirmRecalls:
    """Firm registration/FEI -> [(init, ev)] for the 806-number date match."""
    firm_recalls: FirmRecalls = {}
    for event, product_rows in by_event.items():
        for row in product_rows:
            fei = re.sub(r"\D", "", row.get("firm_fei_number") or "")
            if fei:
                firm_recalls.setdefault(fei, set()).add((event_init[event], event))  # pyright: ignore[reportArgumentType]
    return firm_recalls


def resolve_links(
    source: pd.DataFrame, has_text_ids: bool, by_event: dict[Any, Any], event_of_product: dict[Any, Any]
) -> tuple[pd.DataFrame, Summary]:
    """Turn the recall numbers in correction numbers and texts into (report, recall event) links.

    Returns the links (mdr_report_key, day, res_event_number, link_type, source, init, relation) and the counts of
    what was parsed and resolved.
    """
    event_init = {
        event: to_ord(min((row.get("event_date_initiated") or "9") for row in product_rows))
        for event, product_rows in by_event.items()
    }
    firm_recalls = recalls_by_firm(by_event, event_init)
    rows = []
    parsed_numbers: dict[str, Any] = {}
    stats: Summary = {
        "rcn_z": 0,
        "rcn_res": 0,
        "rcn_806": 0,
        "rcn_806_resolved": 0,
        "rcn_806_unmatched_fei": 0,
        "rcn_806_no_recall_near_date": 0,
        "rcn_unparsed": 0,
        "text_z": 0,
        "text_res": 0,
        "z_unknown_in_recall_db": 0,
    }
    unparsed: dict[str, int] = {}
    # distinct 806 number -> days between its date and the nearest recall initiation of that firm (data for the
    # tolerance)
    nearest_distance: dict[tuple[str, Day, str], int] = {}
    text_ids_column = source.text_recall_ids if has_text_ids else [""] * len(source)
    for report_key, day, correction_number, text_ids in zip(
        source.mdr_report_key, source.day, source.removal_correction_number, text_ids_column
    ):
        links: dict[EventNumber, Link] = {}
        if correction_number not in parsed_numbers:
            parsed_numbers[correction_number] = parse_recall_ids(correction_number)
        parsed = parsed_numbers[correction_number]
        if correction_number.strip() and not (parsed["z"] or parsed["res"] or parsed["f806"]):
            stats["rcn_unparsed"] += 1
            unparsed_text = correction_number.strip().upper()
            if unparsed_text not in NO_CORRECTION_NUMBER:
                unparsed[unparsed_text] = unparsed.get(unparsed_text, 0) + 1
        for recall_number in parsed["z"]:
            stats["rcn_z"] += 1
            event = event_of_product.get(recall_number)
            if event:
                links.setdefault(event, ("z", "rcn"))
            else:
                stats["z_unknown_in_recall_db"] += 1
        for event_number in parsed["res"]:
            stats["rcn_res"] += 1
            if event_number in by_event:
                links.setdefault(event_number, ("res", "rcn"))
        for registration_number, report_day, sequence, _ in parsed["f806"]:
            stats["rcn_806"] += 1
            candidates = firm_recalls.get(registration_number)
            if not candidates:
                stats["rcn_806_unmatched_fei"] += 1
                continue
            if report_day is None:
                continue
            # signed distance to the NEAREST initiation (negative = recall initiated before the 806 report)
            nearest_distance[(registration_number, report_day, sequence)] = min(
                (init - report_day for init, _ in candidates), key=abs
            )
            near = sorted(
                (abs(init - report_day), init, event)
                for init, event in candidates
                if abs(init - report_day) <= F806_TOL
            )
            if near:
                stats["rcn_806_resolved"] += 1
                links.setdefault(near[0][2], ("f806", "rcn"))
            else:
                stats["rcn_806_no_recall_near_date"] += 1
        if text_ids:
            for text_id in text_ids.split(";"):
                if text_id.startswith("RES"):
                    stats["text_res"] += 1
                    if text_id[3:] in by_event:
                        links.setdefault(text_id[3:], ("res", "text"))
                else:
                    stats["text_z"] += 1
                    event = event_of_product.get(text_id)
                    if event:
                        links.setdefault(event, ("z", "text"))
        for event, (link_type, link_source) in links.items():
            init = event_init[event]
            relation = "echo" if init <= day else "precursor_label"  # pyright: ignore[reportOptionalOperand]
            rows.append((report_key, day, event, link_type, link_source, init, relation))
    link_table = pd.DataFrame(
        rows,
        columns=["mdr_report_key", "day", "res_event_number", "link_type", "source", "init", "relation"],  # pyright: ignore[reportArgumentType]
    )
    stats["unparsed_examples"] = dict(sorted(unparsed.items(), key=lambda item: -item[1])[:15])
    if nearest_distance:
        distances = pd.Series(list(nearest_distance.values()))
        stats["f806_tolerance_days"] = F806_TOL
        stats["f806_distinct_numbers_with_firm_match"] = int(len(distances))
        stats["f806_signed_days_init_minus_806date_quantiles"] = {
            q: int(distances.quantile(q)) for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
        }
        stats["f806_share_within_days_pct"] = {
            days: round(100 * float((distances.abs() <= days).mean()), 1) for days in (14, 30, 45, 60, 90, 180, 365)
        }
    return link_table, stats


def links_against_candidates(echo: pd.DataFrame, labels: pd.DataFrame) -> Summary:
    """Cross the links with the candidate table.

    Which candidate pairs carry a manufacturer label for their own recall B, and which are hard-attributed to an
    EARLIER recall (echo of A inside B's window).
    """
    candidates = (
        pd.read_parquet(CAND, columns=["res_event_number", "tier", "mdr_report_key", "day"])
        .sort_values("tier")
        .drop_duplicates(["res_event_number", "mdr_report_key"])
    )
    labelled_pairs = candidates.merge(
        labels[["mdr_report_key", "res_event_number"]].drop_duplicates(), on=["mdr_report_key", "res_event_number"]
    )
    echo_keys = echo[["mdr_report_key", "res_event_number", "init"]].rename(
        columns={"res_event_number": "earlier_recall", "init": "earlier_init"}
    )
    after_earlier = candidates.merge(echo_keys, on="mdr_report_key")
    after_earlier = after_earlier[
        (after_earlier.earlier_recall != after_earlier.res_event_number)
        & (after_earlier.earlier_init <= after_earlier.day)
    ]
    attributed_pairs = after_earlier.drop_duplicates(["res_event_number", "mdr_report_key"])
    return {
        "candidate_pairs_labelled_for_own_recall": {
            "pairs": int(len(labelled_pairs)),
            "events": int(labelled_pairs.res_event_number.nunique()),
            "by_tier": labelled_pairs.tier.value_counts().to_dict(),
            "share_of_candidate_pairs_pct": round(100 * len(labelled_pairs) / len(candidates), 3),
        },
        "candidate_pairs_hard_attributed_to_earlier_recall": {
            "pairs": int(attributed_pairs.shape[0]),
            "share_of_candidate_pairs_pct": round(100 * attributed_pairs.shape[0] / len(candidates), 2),
            "events_B_affected": int(after_earlier.res_event_number.nunique()),
            "by_tier_pct": {
                tier: round(100 * float(attributed_pairs.tier.eq(tier).sum() / (candidates.tier == tier).sum()), 2)
                for tier in FIRM_TIERS
            },
        },
    }


def report_recall_links(reports: pd.DataFrame, has_text_ids: bool) -> Summary:
    """Section F: write the links from reports to the recalls they name, and summarise them."""
    by_event, event_of_product = load_recalls()
    coverage = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
    event_class = dict(zip(coverage.res_event_number, coverage["class"]))
    source = reports[(reports.rcn_filled == 1) | (reports.text_recall_ids != "" if has_text_ids else False)]
    print(f"  reports with a correction number or text recall id: {len(source):,}", flush=True)
    links, stats = resolve_links(source, has_text_ids, by_event, event_of_product)
    links["class"] = links.res_event_number.map(event_class).fillna("")
    links["months_from_init"] = ((links.day - links.init) / DAYS_PER_MONTH).round(1)
    links.to_parquet(LINKS, index=False)

    echo, labels = links[links.relation == "echo"], links[links.relation == "precursor_label"]
    summary: Summary = {
        "parse_counts": stats,
        "links": int(len(links)),
        "reports_linked": int(links.mdr_report_key.nunique()),
        "events_linked": int(links.res_event_number.nunique()),
        "links_by_type": links.link_type.value_counts().to_dict(),
        "links_by_source": links.source.value_counts().to_dict(),
        "links_by_relation": links.relation.value_counts().to_dict(),
        "echo": {
            "links": int(len(echo)),
            "events": int(echo.res_event_number.nunique()),
            "months_after_init_quantiles": {
                q: float(echo.months_from_init.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
            }
            if len(echo)
            else None,
            "share_within_12m_pct": round(100 * float((echo.months_from_init <= 12).mean()), 1) if len(echo) else None,
            "share_within_24m_pct": round(100 * float((echo.months_from_init <= 24).mean()), 1) if len(echo) else None,
            "top_events": echo.res_event_number.value_counts().head(10).to_dict(),
        },
        "precursor_labels": {
            "links": int(len(labels)),
            "reports": int(labels.mdr_report_key.nunique()),
            "events": int(labels.res_event_number.nunique()),
            "events_by_class": labels.drop_duplicates("res_event_number")["class"].value_counts().to_dict(),
            "lead_months_quantiles": {
                q: float((-labels.months_from_init).quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
            }
            if len(labels)
            else None,
            "share_more_than_12m_before_pct": round(100 * float((labels.months_from_init < -12).mean()), 1)
            if len(labels)
            else None,
            "labels_per_event_quantiles": {
                q: int(labels.groupby("res_event_number").size().quantile(q)) for q in (0.5, 0.75, 0.9)
            }
            if len(labels)
            else None,
            "top_events": labels.res_event_number.value_counts().head(10).to_dict(),
        },
    }
    summary.update(links_against_candidates(echo, labels))
    return summary


# ---------------------------------------------------------------- A. corpus
def share_pct(frame: pd.DataFrame, columns: list[str], digits: int = 2) -> dict[str, float]:
    """Share of the rows with each 0/1 flag, in percent."""
    return {column: round(100 * float(frame[column].mean()), digits) for column in columns}


def corpus_summary(reports: pd.DataFrame) -> Summary:
    """Section A: how common the follow-up, recall and correction marks are in the whole corpus."""
    reports["changed_after_1y"] = ((reports.changed - reports.day) > 365).astype(np.int8)
    reports["has_suppl"] = (reports.n_suppl_fda > 0).astype(np.int8)
    yearly_columns = ["followup", "remedial_recall", "rcn_filled", "desc_recall", "mfr_recall", "changed_after_1y"]
    by_year: dict[Any, dict[str, float]] = {}
    changed_after_receipt_by_year: dict[Any, float] = {}
    for year, group in reports.groupby("year"):
        if str(year) >= FIRST_YEAR:
            by_year[year] = share_pct(group, yearly_columns)
            changed_after_receipt_by_year[year] = round(100 * float((group.changed > group.day).mean()), 1)
    return {
        "n_reports": int(len(reports)),
        "share_pct": share_pct(reports, [*FLAGS, "changed_after_1y", "has_suppl"]),
        "by_year_pct": by_year,
        "by_source_pct": {
            str(source): share_pct(group, ["remedial_recall", "rcn_filled", "desc_recall", "mfr_recall"])
            for source, group in reports.groupby("report_source_code", observed=True)
            if len(group) > MIN_REPORTS_PER_SOURCE
        },
        "desc_recall_given_remedial_recall_pct": round(
            100 * float(reports.loc[reports.remedial_recall == 1, "desc_recall"].mean()), 2
        ),
        "mfr_recall_given_remedial_recall_pct": round(
            100 * float(reports.loc[reports.remedial_recall == 1, "mfr_recall"].mean()), 2
        ),
        "days_received_to_changed_quantiles": {
            q: int((reports.changed - reports.day)[reports.changed > 0].quantile(q)) for q in (0.25, 0.5, 0.75, 0.9)
        },
        # is date_changed informative, or does a bulk re-touch stamp most records with the same recent date?
        "share_changed_gt_received_pct": round(100 * float((reports.changed > reports.day).mean()), 2),
        "top_date_changed_values_pct": {
            str(pd.Timestamp.fromordinal(int(day)).date()): round(100 * count / len(reports), 2)  # pyright: ignore[reportArgumentType]
            for day, count in reports.changed.value_counts().head(6).items()
            if day > 0  # pyright: ignore[reportOperatorIssue]
        },
        "share_changed_gt_received_by_year_pct": changed_after_receipt_by_year,
    }


# ---------------------------------------------------------------- B. candidate pairs (pre-initiation by construction)
def candidate_pairs(reports: pd.DataFrame) -> pd.DataFrame:
    """One row per candidate pair (report received before the recall) with the integrity marks of the report."""
    candidates = pd.read_parquet(
        CAND, columns=["res_event_number", "tier", "subtier", "mdr_report_key", "day", "days_before_recall"]
    )
    candidates["init"] = candidates.day + candidates.days_before_recall
    marks = [
        "mdr_report_key",
        "changed",
        "remedial_recall",
        "rcn_filled",
        "rcn_z",
        "removal_correction_number",
        "desc_recall",
        "desc_recall_broad",
        "mfr_recall",
        "mfr_recall_broad",
        "report_source_code",
    ]
    candidates = candidates.merge(reports[marks], on="mdr_report_key", how="left")
    candidates["changed_after_init"] = (candidates.changed > candidates.init).astype(np.int8)
    return candidates.drop_duplicates(["res_event_number", "mdr_report_key"])


def candidate_pairs_summary(pairs: pd.DataFrame, reports: pd.DataFrame) -> tuple[Summary, pd.DataFrame]:
    """Section B: marks of the pre-initiation candidate pairs. Returns the summary and the pairs with n_suppl_fda."""
    flagged = pairs.remedial_recall == 1
    described = pairs.desc_recall == 1
    summary: Summary = {
        "n_pairs": int(len(pairs)),
        "share_pct_all": share_pct(
            pairs,
            [
                "changed_after_init",
                "remedial_recall",
                "rcn_filled",
                "desc_recall",
                "desc_recall_broad",
                "mfr_recall",
                "mfr_recall_broad",
            ],
        ),
        "share_pct_by_tier": {
            tier: share_pct(group, ["changed_after_init", "remedial_recall", "rcn_filled", "desc_recall", "mfr_recall"])
            for tier, group in pairs.groupby("tier")
        },
        # pre-initiation reports that already carry the recall flag: was the record modified after initiation
        # (overwrite) or not?
        "flagged_pre_init_pairs": int(pairs.remedial_recall.sum()),
        "flagged_pre_init_modified_after_init_pct": round(
            100 * float(pairs.loc[flagged, "changed_after_init"].mean()), 1
        )
        if pairs.remedial_recall.sum()
        else None,
        "desc_recall_pre_init_modified_after_init_pct": round(
            100 * float(pairs.loc[described, "changed_after_init"].mean()), 1
        )
        if pairs.desc_recall.sum()
        else None,
        # lead time of flagged pre-init pairs (are they clustered right before initiation?)
        "flagged_pre_init_days_before_quantiles": {
            q: int(pairs.loc[flagged, "days_before_recall"].quantile(q)) for q in (0.25, 0.5, 0.75)
        }
        if pairs.remedial_recall.sum()
        else None,
        "events_with_any_flagged_pre_init_candidate_pct": round(
            100 * float(pairs.groupby("res_event_number").remedial_recall.max().mean()), 1
        ),
    }
    # overwrite vs echo: a pre-initiation report whose description mentions a recall either had that text
    # from its initial submission (-> echo of an EARLIER recall) or received it through a follow-up (-> overwrite)
    pairs = pairs.merge(reports[["mdr_report_key", "n_suppl_fda"]], on="mdr_report_key", how="left")
    summary["desc_recall_pre_init_with_followup_pct"] = (
        round(100 * float((pairs.loc[pairs.desc_recall == 1, "n_suppl_fda"] > 0).mean()), 1)
        if pairs.desc_recall.sum()
        else None
    )
    summary["flagged_pre_init_with_followup_pct"] = (
        round(100 * float((pairs.loc[pairs.remedial_recall == 1, "n_suppl_fda"] > 0).mean()), 1)
        if pairs.remedial_recall.sum()
        else None
    )
    summary["all_pre_init_with_followup_pct"] = round(100 * float((pairs.n_suppl_fda > 0).mean()), 1)
    return summary, pairs


# ---------------------------------------------------------------- E. echo attribution
def echo_attribution(pairs: pd.DataFrame, event_keys: dict[str, Any]) -> Summary:
    """Section E: candidates received after an EARLIER recall of the same firm and product code."""
    # earliest same-firm+code recall inside the back window
    first_prior = prior_recalls(event_keys).groupby("ev").init_p.min()
    pairs["first_prior_init"] = pairs.res_event_number.map(first_prior)
    pairs["has_prior"] = pairs.first_prior_init.notna()
    pairs["after_prior_recall"] = (pairs.has_prior & (pairs.day >= pairs.first_prior_init.fillna(NEVER))).astype(
        np.int8
    )
    event_has_prior = pairs.groupby("res_event_number").has_prior.first()
    after_prior, not_after_prior = pairs.after_prior_recall == 1, pairs.after_prior_recall == 0
    return {
        "events_with_prior_same_firm_code_recall_in_36m_pct": round(100 * float(event_has_prior.mean()), 1),
        "candidate_pairs_after_a_prior_recall_pct": round(100 * float(pairs.after_prior_recall.mean()), 1),
        "candidate_pairs_after_prior_by_tier_pct": {
            tier: round(100 * float(group.after_prior_recall.mean()), 1) for tier, group in pairs.groupby("tier")
        },
        "flag_rate_pct_after_prior_vs_not": {
            "after_prior": round(100 * float(pairs.loc[after_prior, "remedial_recall"].mean()), 2),
            "no_prior_recall_before_report": round(
                100 * float(pairs.loc[not_after_prior, "remedial_recall"].mean()), 2
            ),
        },
        "desc_recall_rate_pct_after_prior_vs_not": {
            "after_prior": round(100 * float(pairs.loc[after_prior, "desc_recall"].mean()), 2),
            "no_prior_recall_before_report": round(100 * float(pairs.loc[not_after_prior, "desc_recall"].mean()), 2),
        },
        "share_of_flagged_pre_init_pairs_that_follow_a_prior_recall_pct": round(
            100 * float(pairs.loc[pairs.remedial_recall == 1, "after_prior_recall"].mean()), 1
        )
        if pairs.remedial_recall.sum()
        else None,
        "share_of_desc_recall_pre_init_pairs_that_follow_a_prior_recall_pct": round(
            100 * float(pairs.loc[pairs.desc_recall == 1, "after_prior_recall"].mean()), 1
        )
        if pairs.desc_recall.sum()
        else None,
        "first_recall_events_n": int((~event_has_prior).sum()),
        "first_recall_events_pairs": int((~pairs.has_prior).sum()),
    }


# ---------------------------------------------------------------- C/D. exact-key matched reports
def rcn_ids(correction_number: str | None) -> set[str]:
    """Recall numbers and recall event numbers in a correction number, without dashes ("Z12342020", "RES88058")."""
    ids = {match.group(0).replace("-", "").upper() for match in ZPAT.finditer(correction_number or "")}
    ids |= {f"RES{match.group(1)}" for match in RESPAT.finditer(correction_number or "")}
    return ids


def exact_key_matches(reports: pd.DataFrame, event_keys: dict[str, Any]) -> pd.DataFrame:
    """Reports that share a GTIN or a premarket number with a recall, received within two years of its initiation.

    Columns: the integrity marks, rel (days from initiation), phase (before / after) and whether the correction
    number names this recall or any recall.
    """
    _, event_of_product = load_recalls()
    # event -> its Z numbers and its RES event number (both appear in removal_correction_number)
    numbers_of_event: dict[Any, set[str]] = {}
    for recall_number, event in event_of_product.items():
        numbers_of_event.setdefault(event, set()).add(recall_number.replace("-", "").upper())  # pyright: ignore[reportOptionalMemberAccess]
        numbers_of_event[event].add(f"RES{event}")
    udi_keys = pd.DataFrame(
        [(gtin, event) for event, keys in event_keys.items() for gtin in keys["gtins"]],
        columns=["udi", "ev"],  # pyright: ignore[reportArgumentType]
    ).drop_duplicates()
    premarket_keys = pd.DataFrame(
        [(number, event) for event, keys in event_keys.items() for number in keys["ks"]],
        columns=["pma_pmn", "ev"],  # pyright: ignore[reportArgumentType]
    ).drop_duplicates()
    init = pd.Series({event: keys["init"] for event, keys in event_keys.items()}, name="init")
    udi_values, premarket_values = set(udi_keys.udi), set(premarket_keys.pma_pmn)
    parts: list[pd.DataFrame] = []
    for shard_file in sorted(glob.glob(str(IDX / "*.csv.gz"))):
        shard = pd.read_csv(shard_file, dtype=str, keep_default_na=False, usecols=["mdr_report_key", "udi", "pma_pmn"])
        shard = shard[shard.udi.isin(udi_values) | shard.pma_pmn.isin(premarket_values)]
        parts.append(
            pd.concat(
                [
                    shard.merge(udi_keys, on="udi")[["mdr_report_key", "ev"]],
                    shard.merge(premarket_keys, on="pma_pmn")[["mdr_report_key", "ev"]],
                ]
            ).drop_duplicates()
        )
    matches = pd.concat(parts, ignore_index=True).join(init, on="ev")
    marks = [
        "mdr_report_key",
        "day",
        "changed",
        "remedial_recall",
        "rcn_filled",
        "rcn_z",
        "removal_correction_number",
        "desc_recall",
        "mfr_recall",
        "report_source_code",
    ]
    matches = matches.merge(reports[marks], on="mdr_report_key")
    matches["rel"] = matches.day - matches.init
    matches = matches[(matches.rel >= -EXACT_KEY_WINDOW_DAYS) & (matches.rel < EXACT_KEY_WINDOW_DAYS)]
    matches["phase"] = np.where(matches.rel < 0, "before", "after")
    matches["rcn_names_this_recall"] = [
        int(bool(rcn_ids(number) & numbers_of_event.get(event, set())))
        for number, event in zip(matches.removal_correction_number, matches.ev)
    ]
    matches["rcn_names_any_recall"] = [int(bool(rcn_ids(number))) for number in matches.removal_correction_number]
    return matches


def exact_key_summary(matches: pd.DataFrame) -> Summary:
    """Section C: the recall flag before and after initiation, on reports matched by an exact key."""
    flagged_before = matches[(matches.remedial_recall == 1) & (matches.phase == "before")]
    return {
        "n_report_event_pairs_within_2y": int(len(matches)),
        "by_phase_pct": {
            phase: share_pct(
                group,
                [
                    "remedial_recall",
                    "rcn_filled",
                    "rcn_z",
                    "rcn_names_any_recall",
                    "rcn_names_this_recall",
                    "desc_recall",
                    "mfr_recall",
                ],
            )
            for phase, group in matches.groupby("phase")
        },
        "flagged_reports_split_pct": {
            phase: round(100 * float(count / matches.remedial_recall.sum()), 1)
            for phase, count in matches[matches.remedial_recall == 1].groupby("phase").size().items()
        }
        if matches.remedial_recall.sum()
        else None,
        "flagged_before_init_modified_after_init_pct": round(
            100 * float((flagged_before.changed > flagged_before.init).mean()), 1
        ),
        "after_init_share_caught_by_flag_or_rcn_pct": round(
            100 * float(((matches.remedial_recall == 1) | (matches.rcn_filled == 1))[matches.phase == "after"].mean()),
            1,
        ),
        "after_init_by_source_pct_flagged": {
            str(source): round(100 * float(group.remedial_recall.mean()), 1)
            for source, group in matches[matches.phase == "after"].groupby("report_source_code", observed=True)
            if len(group) > MIN_PAIRS_PER_SOURCE
        },
        "monthly_flag_rate_pct": {
            str(int(month)): round(100 * float(group.remedial_recall.mean()), 1)  # pyright: ignore[reportArgumentType]
            for month, group in matches.groupby(np.floor(matches.rel / DAYS_PER_MONTH))
            if -12 <= month < 12  # pyright: ignore[reportOperatorIssue]
        },
    }


def correction_number_summary(reports: pd.DataFrame, corpus: Summary, exact_keys: Summary) -> Summary:
    """Section D: fill and format of removal_correction_number, and whether it names the matched recall."""
    not_a_recall_number = (reports.rcn_filled == 1) & (reports.rcn_z == 0)
    return {
        "corpus_rcn_filled_pct": corpus["share_pct"]["rcn_filled"],
        "corpus_rcn_z_format_pct": corpus["share_pct"]["rcn_z"],
        "rcn_examples_non_z": reports.loc[not_a_recall_number, "removal_correction_number"]
        .value_counts()
        .head(10)
        .to_dict(),
        "exact_key_pairs_after_init_rcn_names_matched_recall_pct": exact_keys["by_phase_pct"]
        .get("after", {})
        .get("rcn_names_this_recall"),
        "exact_key_pairs_before_init_rcn_names_matched_recall_pct": exact_keys["by_phase_pct"]
        .get("before", {})
        .get("rcn_names_this_recall"),
    }


def write_summary(out: Summary) -> None:
    """Write the summary of all sections computed so far."""
    with open(SUMMARY, "w") as handle:
        json.dump(out, handle, indent=1, default=str)


def main() -> None:
    """Run section F, then (unless ONLY=links) sections A, B, E, C and D; every section goes into one summary."""
    print("loading integrity index ...", flush=True)
    reports, has_text_ids = load_integrity_index()
    print(f"  {len(reports):,} reports", flush=True)
    out: Summary = {}
    if SUMMARY.exists():
        with open(SUMMARY) as handle:
            out = json.load(handle)

    if ONLY in ("", "links"):
        print("F. report -> recall links ...", flush=True)
        links = report_recall_links(reports, has_text_ids)
        out["F_report_recall_links"] = links
        write_summary(out)
        print(json.dumps(links, indent=1, default=str), flush=True)
        print("links ->", LINKS, flush=True)
        if ONLY == "links":
            sys.exit(0)

    corpus = corpus_summary(reports)
    out["A_corpus"] = corpus
    print(json.dumps(corpus["share_pct"], indent=1), flush=True)

    print("joining candidate table ...", flush=True)
    pre_initiation, pairs = candidate_pairs_summary(candidate_pairs(reports), reports)
    out["B_candidate_pairs_pre_initiation"] = pre_initiation

    print("echo attribution ...", flush=True)
    with gzip.open(LINK / "event_keys.json.gz", "rt", encoding="utf-8") as handle:
        event_keys = json.load(handle)
    echo = echo_attribution(pairs, event_keys)
    out["E_echo_attribution"] = echo
    print(json.dumps(echo, indent=1), flush=True)
    print(
        json.dumps({name: value for name, value in pre_initiation.items() if name != "share_pct_by_tier"}, indent=1),
        flush=True,
    )

    print("exact-key before/after view ...", flush=True)
    exact_keys = exact_key_summary(exact_key_matches(reports, event_keys))
    out["C_exact_key_before_after"] = exact_keys
    correction_numbers = correction_number_summary(reports, corpus, exact_keys)
    out["D_removal_correction_number"] = correction_numbers
    write_summary(out)
    print(json.dumps(exact_keys, indent=1))
    print(json.dumps(correction_numbers, indent=1, default=str))
    print("DONE ->", SUMMARY)


if __name__ == "__main__":
    main()
