#!/usr/bin/env python3
"""Report-integrity index: can a report received BEFORE a recall carry knowledge of the
recall (follow-up overwrites), and which reports are recall-response reports?

One streaming pass over the frozen corpus -> per-partition shards with, per report:
  mdr_report_key, date_received, date_added, date_changed, date_report, date_of_event,
  report_source_code, event_type, summary_report_flag,
  n_suppl_fda   number of supplemental (follow-up) submissions FDA received
  followup      1 if type_of_report contains 'Followup'
  remedial_recall   1 if remedial_action contains 'Recall'
  removal_correction_number   the recall / correction number the manufacturer filled in (raw)
  desc_recall / desc_recall_broad   recall language in the 'Description of Event or Problem' block
  mfr_recall  / mfr_recall_broad    recall language in the 'Additional Manufacturer Narrative' block(s)
  n_text_desc, n_text_mfr           number of text blocks of each type
  desc_len                          length of the event description
  text_recall_ids                   FDA recall numbers (Z-xxxx-yyyy) and recall event numbers (RESnnnnn) found in ANY
                                    text block, ';'-joined (echo design E1, rules.parse_recall_ids); v2 2026-09-13

Output: data/linking/report_integrity/<partition>.csv.gz
Run: .venv/bin/python scripts/linking/10_report_integrity_index.py     (~25 min, WORKERS=6)
"""

import csv
import gzip
import json
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import FREEZE, LINK, parse_recall_ids  # noqa: E402

type Record = dict[str, Any]  # one MAUDE report as openFDA delivers it

SOURCE_DIR = FREEZE / "filtered" / "event_all"
OUT = LINK / "report_integrity"
STRICT = re.compile(r"\bRECALL(?:ED|S|ING)?\b", re.I)
BROAD = re.compile(
    r"\bRECALL(?:ED|S|ING)?\b|FIELD (?:SAFETY )?(?:CORRECTION|NOTICE|ACTION)|SAFETY (?:ALERT|NOTICE|COMMUNICATION)|"
    r"URGENT (?:MEDICAL DEVICE|FIELD|PRODUCT)|MARKET WITHDRAWAL|PRODUCT (?:CORRECTION|WITHDRAWAL)|\bFSCA\b|\bFSN\b",
    re.I,
)
ZHINT = re.compile(r"\bZ\s*-?\s*\d{4}|\bRES\s*-?\s*#?\s*\d{4,7}", re.I)  # cheap pre-check before the full parser
COLS = [
    "mdr_report_key",
    "date_received",
    "date_added",
    "date_changed",
    "date_report",
    "date_of_event",
    "report_source_code",
    "event_type",
    "summary_report_flag",
    "n_suppl_fda",
    "followup",
    "remedial_recall",
    "removal_correction_number",
    "desc_recall",
    "desc_recall_broad",
    "mfr_recall",
    "mfr_recall_broad",
    "n_text_desc",
    "n_text_mfr",
    "desc_len",
    "text_recall_ids",
]
DESCRIPTION_TEXT_TYPE = "Description of Event or Problem"
MANUFACTURER_TEXT_TYPE = "Additional Manufacturer Narrative"
MAX_CORRECTION_NUMBER_CHARS = 120
MAX_TEXT_RECALL_IDS = 20
DEFAULT_WORKERS = 6
PROGRESS_EVERY_FILES = 20


def integrity_row(record: Record) -> list[str | int]:
    """The index columns of one report (COLS)."""
    descriptions: list[str] = []
    manufacturer_narratives: list[str] = []
    all_texts: list[str] = []
    for block in record.get("mdr_text") or []:
        text_type = block.get("text_type_code") or ""
        text = block.get("text") or ""
        all_texts.append(text)
        if text_type == DESCRIPTION_TEXT_TYPE:
            descriptions.append(text)
        elif text_type == MANUFACTURER_TEXT_TYPE:
            manufacturer_narratives.append(text)
    description, manufacturer_text = " ".join(descriptions), " ".join(manufacturer_narratives)
    all_text = " ".join(all_texts)
    recall_ids = parse_recall_ids(all_text) if ZHINT.search(all_text) else None
    text_recall_ids = ""
    if recall_ids:
        text_recall_ids = ";".join(
            (recall_ids["z"] + [f"RES{number}" for number in recall_ids["res"]])[:MAX_TEXT_RECALL_IDS]
        )
    remedial_actions = record.get("remedial_action") or []
    report_types = record.get("type_of_report") or []
    return [
        record.get("mdr_report_key", ""),
        record.get("date_received", ""),
        record.get("date_added", ""),
        record.get("date_changed", ""),
        record.get("date_report", ""),
        record.get("date_of_event", ""),
        record.get("report_source_code", ""),
        record.get("event_type", ""),
        record.get("summary_report_flag", ""),
        len(record.get("suppl_dates_fda_received") or []),
        int(any("follow" in str(report_type).lower() for report_type in report_types)),
        int(any("recall" in str(action).lower() for action in remedial_actions)),
        (record.get("removal_correction_number") or "")[:MAX_CORRECTION_NUMBER_CHARS],
        int(bool(STRICT.search(description))),
        int(bool(BROAD.search(description))),
        int(bool(STRICT.search(manufacturer_text))),
        int(bool(BROAD.search(manufacturer_text))),
        len(descriptions),
        len(manufacturer_narratives),
        len(description),
        text_recall_ids,
    ]


def process(path: Path) -> str:
    """Write the integrity index of one quarter file unless it exists; returns the name of the file."""
    out_path = OUT / (path.name.replace(".jsonl.gz", ".csv.gz"))
    if out_path.exists():
        return path.name
    temporary = out_path.with_suffix(".tmp.gz")
    with (
        gzip.open(path, "rt", encoding="utf-8") as reports,
        gzip.open(temporary, "wt", encoding="utf-8", newline="") as out,
    ):
        writer = csv.writer(out)
        writer.writerow(COLS)
        for line in reports:
            writer.writerow(integrity_row(json.loads(line)))
    temporary.rename(out_path)
    return path.name


def main() -> None:
    """Index every quarter file of the frozen corpus, several files at a time."""
    OUT.mkdir(parents=True, exist_ok=True)
    sources = sorted(SOURCE_DIR.glob("*.jsonl.gz"))
    workers = int(os.environ.get("WORKERS", DEFAULT_WORKERS))
    with Pool(workers) as pool:
        for position, name in enumerate(pool.imap_unordered(process, sources)):
            if position % PROGRESS_EVERY_FILES == 0:
                print(f"  [{position + 1}/{len(sources)}] {name}", flush=True)
    print("DONE ->", OUT, flush=True)


if __name__ == "__main__":
    main()
