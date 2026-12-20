#!/usr/bin/env python3
"""Phase B of the semantic step: fetch narratives for all pooled reports (from
03_pool_members.py) plus the June hand-graded pairs (by report_number) from the
frozen corpus in one streaming pass.

Output: data/linking/semantic/narratives.csv.gz
  mdr_report_key, report_number, date_received, product_code, brand, mfr,
  event_type, narrative ("Description of Event or Problem", else first text)
Run: .venv/bin/python scripts/linking/04_fetch_pool_narratives.py   (~20 min)

Default: the sampled pools (03, EVENTS=sample). KEYS=<csv/parquet with mdr_report_key> OUT=<path>
fetches narratives for any other key set (e.g. the first-recall T1 candidates for the judge).
"""

import csv
import gzip
import json
import os
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

type Record = dict[str, Any]  # one MAUDE report as openFDA delivers it

ROOT = Path(__file__).resolve().parents[2]
SEM = ROOT / "data" / "linking" / "semantic"
SOURCE_DIR = ROOT / "data" / "freeze" / "2026-08-31" / "filtered" / "event_all"

COLUMNS = [
    "mdr_report_key",
    "report_number",
    "date_received",
    "product_code",
    "brand",
    "mfr",
    "event_type",
    "narrative",
]
NARRATIVE_TEXT_TYPE = "Description of Event or Problem"
MAX_NAME_CHARS = 80  # brand and manufacturer
MAX_NARRATIVE_CHARS = 4000
PROGRESS_EVERY_FILES = 40


class Wanted(NamedTuple):
    """Which reports to fetch and where to write them."""

    keys: set[str]  # mdr_report_key
    report_numbers: set[str]  # the hand-graded pairs are known by report number only
    out_path: Path


def wanted_reports() -> Wanted:
    """The reports of the key file given in KEYS, or of the sampled pools plus the hand-graded pairs."""
    if os.environ.get("KEYS"):
        key_file = Path(os.environ["KEYS"])
        key_table = pd.read_parquet(key_file) if key_file.suffix == ".parquet" else pd.read_csv(key_file, dtype=str)
        return Wanted(
            keys=set(key_table.mdr_report_key.astype(str)),
            report_numbers=set(),
            out_path=Path(os.environ.get("OUT", SEM / "narratives_custom.csv.gz")),
        )
    with open(SEM / "graded_report_numbers.json") as handle:
        report_numbers = set(json.load(handle))
    return Wanted(
        keys=set(pd.read_csv(SEM / "pool_members.csv.gz", dtype=str).mdr_report_key),
        report_numbers=report_numbers,
        out_path=SEM / "narratives.csv.gz",
    )


def narrative_row(record: Record) -> list[str]:
    """The output columns of one report; the narrative is the event description, else the first text block."""
    texts = record.get("mdr_text") or []
    narrative = next(
        (
            text.get("text", "")
            for text in texts
            if text.get("text_type_code") == NARRATIVE_TEXT_TYPE and text.get("text")
        ),
        "",
    )
    if not narrative and texts:
        narrative = texts[0].get("text", "")
    device = (record.get("device") or [{}])[0]
    return [
        record.get("mdr_report_key", ""),
        record.get("report_number", ""),
        record.get("date_received", ""),
        device.get("device_report_product_code", ""),
        (device.get("brand_name") or "")[:MAX_NAME_CHARS],
        (device.get("manufacturer_d_name") or "")[:MAX_NAME_CHARS],
        record.get("event_type", ""),
        (narrative or "").replace("\n", " ")[:MAX_NARRATIVE_CHARS],
    ]


def main() -> None:
    """Stream the frozen corpus once and write the narrative of every wanted report."""
    wanted = wanted_reports()
    sources = sorted(SOURCE_DIR.glob("*.jsonl.gz"))
    print(
        f"fetching {len(wanted.keys):,} report keys + {len(wanted.report_numbers)} graded report numbers "
        f"-> {wanted.out_path}",
        flush=True,
    )
    found = 0
    with gzip.open(wanted.out_path, "wt", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(COLUMNS)
        for position, source in enumerate(sources):
            with gzip.open(source, "rt", encoding="utf-8") as reports:
                for line in reports:
                    record = json.loads(line)
                    if (
                        record.get("mdr_report_key", "") not in wanted.keys
                        and record.get("report_number", "") not in wanted.report_numbers
                    ):
                        continue
                    writer.writerow(narrative_row(record))
                    found += 1
            if position % PROGRESS_EVERY_FILES == 0:
                print(f"  [{position + 1}/{len(sources)}] found {found:,}", flush=True)
    print(f"DONE: {found:,} narratives -> {wanted.out_path}", flush=True)


if __name__ == "__main__":
    main()
