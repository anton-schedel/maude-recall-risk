#!/usr/bin/env python3
"""Exact corpus statistics from the frozen event_all view (no sampling).

Replaces the sample-based estimates from scripts/profiling/02+04+06 with
exact numbers over all 22.7M records (2013q1-2026q2), per year of
date_received:
  - field fill (non-empty values): udi_di, model/catalog/lot, pma_pmn_number,
    brand/generic/manufacturer/product_code, date_of_event, product_problems
  - event_type distribution, Followup-tag share, summary_report_flag=Y count,
    noe_summarized sum + max
  - reporting lag (date_of_event -> date_received): exact percentiles via
    day-histogram
  - narrative: presence, length percentiles, redaction-marker share,
    within-quarter exact-duplicate share (dup = identical Description text
    appearing >=2x in the same quarterly partition)
  - in-scope infusion count (verify against freeze manifest)
Global: total records, unique mdr_report_key across ALL partitions
(double-counting check).

Output: data/freeze/2026-08-31/exact_corpus_stats.json  (~20-40 min)
"""

import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

type Record = dict[str, Any]  # one MAUDE report as openFDA delivers it
type Year = str  # first four characters of date_received; "?" when the date is too short
type Histogram = Counter[int]  # bucket -> number of records

BASE = Path(__file__).resolve().parents[2] / "data" / "freeze" / "2026-08-31"
EVENT_VIEW_DIR = BASE / "filtered" / "event_all"
OUT = BASE / "exact_corpus_stats.json"

INFUSION_PRODUCT_CODES = {
    "FRN",
    "QFG",
    "OYC",
    "LZG",
    "LKK",
    "MEA",
    "MEB",
    "LZH",
    "QJY",
    "MRH",
    "LDR",
    "OPP",
    "FIH",
    "LZF",
}
EMPTY_VALUES = {"", "N/A", "NA", "UNK", "UNKNOWN", "*"}
DEVICE_FIELDS = [
    "udi_di",
    "model_number",
    "catalog_number",
    "lot_number",
    "brand_name",
    "generic_name",
    "manufacturer_d_name",
    "device_report_product_code",
]
NARRATIVE_TEXT_TYPE = "Description of Event or Problem"
REDACTION_MARKERS = ("(B)(4)", "(B)(6)")
MAX_LAG_DAYS = 3650  # a longer or a negative lag counts as a bad date
LENGTH_BUCKET_CHARS = 50  # narrative lengths are counted in buckets of 50 characters
LAST_LENGTH_BUCKET = 100  # everything from 5,000 characters on
TOP_EVENT_TYPES = 6
PROGRESS_EVERY_FILES = 20


@dataclass
class YearCounts:
    """Running counts of the reports received in one year."""

    reports: int = 0
    filled: Counter[str] = field(default_factory=Counter)  # device field -> reports with a value
    event_types: Counter[str] = field(default_factory=Counter)
    followups: int = 0
    summary_reports: int = 0
    summarized_events: int = 0  # sum of noe_summarized over the summary reports
    largest_summary: int = 0
    with_clearance_number: int = 0
    with_event_date: int = 0
    with_product_problems: int = 0
    lag_days: Histogram = field(default_factory=Counter)
    bad_lags: int = 0
    narratives: int = 0
    narrative_lengths: Histogram = field(default_factory=Counter)
    redacted: int = 0
    duplicate_narratives: int = 0  # narratives whose text occurs at least twice in the same quarter file
    in_scope: int = 0  # reports with an infusion product code


@dataclass
class CorpusCounts:
    """Running counts over the whole corpus."""

    years: defaultdict[Year, YearCounts] = field(default_factory=lambda: defaultdict(YearCounts))
    report_keys: set[int] = field(default_factory=set)
    records: int = 0
    records_without_key: int = 0


def nonempty(value: object) -> bool:
    """Whether a field holds a real value (not missing, blank or a placeholder)."""
    return value is not None and str(value).strip() not in EMPTY_VALUES


def to_date(text: str | None) -> date | None:
    """Parse a date written as YYYYMMDD; None if it is not a valid date."""
    if text and len(text) == 8 and text.isdigit():
        try:
            return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
        except ValueError:
            return None
    return None


def percentile(histogram: Histogram, share: float) -> int | None:
    """Smallest bucket at which the running count reaches the given share of all records."""
    total = sum(histogram.values())
    if not total:
        return None
    running = 0
    for bucket in sorted(histogram):
        running += histogram[bucket]
        if running >= share * total:
            return bucket
    return max(histogram)


def bucket_middle_chars(bucket: int | None) -> int:
    """Narrative length in the middle of a length bucket (the first bucket if there is none)."""
    return (bucket or 0) * LENGTH_BUCKET_CHARS + LENGTH_BUCKET_CHARS // 2


def count_report_key(record: Record, corpus: CorpusCounts) -> None:
    """Remember the report key, for the check that no report is counted twice."""
    key = record.get("mdr_report_key")
    if key:
        try:
            corpus.report_keys.add(int(key))
        except ValueError:
            corpus.report_keys.add(hash(key))
    else:
        corpus.records_without_key += 1


def count_fields(record: Record, counts: YearCounts) -> None:
    """Count the filled fields, the event type and the report flags of one report."""
    first_device = (record.get("device") or [{}])[0]
    for name in DEVICE_FIELDS:
        if nonempty(first_device.get(name)):
            counts.filled[name] += 1
    if nonempty(record.get("pma_pmn_number")):
        counts.with_clearance_number += 1
    if nonempty(record.get("date_of_event")):
        counts.with_event_date += 1
    if nonempty(record.get("product_problems")):
        counts.with_product_problems += 1
    counts.event_types[record.get("event_type") or ""] += 1
    if "Followup" in (record.get("type_of_report") or []):
        counts.followups += 1
    if record.get("summary_report_flag") == "Y":
        counts.summary_reports += 1
        summarized = str(record.get("noe_summarized", ""))
        if summarized.isdigit():
            counts.summarized_events += int(summarized)
            counts.largest_summary = max(counts.largest_summary, int(summarized))
    if any(
        (device.get("device_report_product_code") or "").strip().upper() in INFUSION_PRODUCT_CODES
        for device in record.get("device") or []
    ):
        counts.in_scope += 1


def count_lag(record: Record, received: str, counts: YearCounts) -> None:
    """Count the days from the event to the receipt of the report."""
    event_day, received_day = to_date(record.get("date_of_event")), to_date(received)
    if event_day and received_day:
        lag = (received_day - event_day).days
        if 0 <= lag <= MAX_LAG_DAYS:
            counts.lag_days[lag] += 1
        else:
            counts.bad_lags += 1


def count_narrative(record: Record, counts: YearCounts) -> int | None:
    """Count the first event description of a report; return the hash of its text, None if there is none."""
    for text in record.get("mdr_text") or []:
        if text.get("text_type_code") == NARRATIVE_TEXT_TYPE and nonempty(text.get("text")):
            narrative = text["text"].strip().upper()
            counts.narratives += 1
            counts.narrative_lengths[min(len(narrative) // LENGTH_BUCKET_CHARS, LAST_LENGTH_BUCKET)] += 1
            if any(marker in narrative for marker in REDACTION_MARKERS):
                counts.redacted += 1
            return hash(narrative)
    return None


def count_file(path: Path, corpus: CorpusCounts) -> None:
    """Add all reports of one quarter file to the counts, then count the duplicate narratives of the quarter."""
    text_counts: Counter[int] = Counter()
    narratives_of_file: list[tuple[Year, int]] = []  # (first four characters of date_received, text hash)
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            corpus.records += 1
            received = record.get("date_received") or ""
            counts = corpus.years[received[:4] if len(received) >= 4 else "?"]
            counts.reports += 1

            count_report_key(record, corpus)
            count_fields(record, counts)
            count_lag(record, received, counts)
            text_hash = count_narrative(record, counts)
            if text_hash is not None:
                text_counts[text_hash] += 1
                narratives_of_file.append((received[:4], text_hash))

    for year, text_hash in narratives_of_file:
        if text_counts[text_hash] >= 2:
            corpus.years[year].duplicate_narratives += 1


def year_summary(counts: YearCounts) -> dict[str, Any]:
    """The published numbers of one year."""
    reports = counts.reports or 1
    narratives = max(1, counts.narratives)
    return {
        "n": counts.reports,
        "fill_pct": {name: round(100 * counts.filled[name] / reports, 2) for name in DEVICE_FIELDS},
        "pma_pmn_pct": round(100 * counts.with_clearance_number / reports, 2),
        "date_of_event_pct": round(100 * counts.with_event_date / reports, 2),
        "product_problems_pct": round(100 * counts.with_product_problems / reports, 2),
        "event_type": dict(counts.event_types.most_common(TOP_EVENT_TYPES)),
        "followup_pct": round(100 * counts.followups / reports, 2),
        "summary_Y": counts.summary_reports,
        "noe_sum": counts.summarized_events,
        "noe_max": counts.largest_summary,
        "in_scope": counts.in_scope,
        "lag_median_d": percentile(counts.lag_days, 0.5),
        "lag_p90_d": percentile(counts.lag_days, 0.9),
        "lag_n": sum(counts.lag_days.values()),
        "narrative_share_pct": round(100 * counts.narratives / reports, 2),
        "narr_median_chars": bucket_middle_chars(percentile(counts.narrative_lengths, 0.5)),
        "narr_p90_chars": bucket_middle_chars(percentile(counts.narrative_lengths, 0.9)),
        "redacted_pct_of_narr": round(100 * counts.redacted / narratives, 2),
        "dup_in_quarter_pct_of_narr": round(100 * counts.duplicate_narratives / narratives, 2),
    }


def main() -> None:
    """Count every frozen report and write the statistics per year."""
    files = sorted(EVENT_VIEW_DIR.glob("*.jsonl.gz"))
    corpus = CorpusCounts()
    for position, path in enumerate(files):
        count_file(path, corpus)
        if position % PROGRESS_EVERY_FILES == 0:
            print(f"[{position + 1}/{len(files)}] {path.name} total={corpus.records:,}", flush=True)

    out = {
        "files": len(files),
        "total_records": corpus.records,
        "unique_mdr_report_key": len(corpus.report_keys),
        "key_missing": corpus.records_without_key,
        "per_year": {year: year_summary(corpus.years[year]) for year in sorted(corpus.years)},
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(f"DONE total={corpus.records:,} unique_keys={len(corpus.report_keys):,} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
