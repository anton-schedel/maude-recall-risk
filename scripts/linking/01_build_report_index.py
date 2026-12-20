#!/usr/bin/env python3
"""Build a compact report index from the frozen corpus (stdlib only).

One row per MAUDE report with only the fields needed for deterministic
identifier matching (no narratives):
  mdr_report_key, date_received (YYYYMMDD), event_type,
  product_code, pma_pmn (normalized; PMA supplement suffix S### stripped),
  udi (GTIN-14: right-aligned, zero-padded from GTIN-8/12/13, or parsed from
  udi_public "(01)..."), reg_no (first segment of report_number = reporter's
  FDA registration number), mfr (normalized manufacturer name), brand, model,
  catalog, lot (normalized), n_devices

Normalization: upper-case, strip, collapse whitespace; pma/model/catalog
additionally drop all non-alphanumerics. Multi-device reports contribute the
FIRST device (device[0]); n_devices records how many there were.

Output: data/linking/report_index/<partition>.csv.gz   (~20-30 min)
"""

import csv
import gzip
import json
import re
from pathlib import Path
from typing import Any

type Record = dict[str, Any]  # one MAUDE report as openFDA delivers it

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "data" / "freeze" / "2026-08-31" / "filtered" / "event_all"
OUT = ROOT / "data" / "linking" / "report_index"

NON_ALNUM = re.compile(r"[^A-Z0-9]")
WS = re.compile(r"\s+")
PMA_SUPP = re.compile(r"^(P\d{6})S\d+$")
GTIN14 = re.compile(r"(?<!\d)(\d{14})(?!\d)")
EMPTY = {"", "N/A", "NA", "UNK", "UNKNOWN", "*", "NONE"}
COLS = [
    "mdr_report_key",
    "date_received",
    "event_type",
    "product_code",
    "pma_pmn",
    "udi",
    "reg_no",
    "mfr",
    "brand",
    "model",
    "catalog",
    "lot",
    "n_devices",
]
MAX_EVENT_TYPE_CHARS = 12
MAX_BRAND_CHARS = 80
MAX_ID_CHARS = 40  # model, catalog and lot
GTIN_LENGTHS = (8, 12, 13, 14)
PROGRESS_EVERY_FILES = 20


def norm_text(text: str | None) -> str:
    """Upper case with single blanks; a placeholder (N/A, UNK ...) becomes empty."""
    text = WS.sub(" ", (text or "").upper().strip())
    return "" if text in EMPTY else text


def norm_id(text: str | None) -> str:
    """Upper case, letters and digits only; a placeholder (N/A, UNK ...) becomes empty."""
    text = NON_ALNUM.sub("", (text or "").upper())
    return "" if text in EMPTY else text


def norm_pma(text: str | None) -> str:
    """A K / PMA number as an identifier; the supplement suffix of a PMA number (S001) is dropped."""
    number = norm_id(text)
    supplement = PMA_SUPP.match(number)
    return supplement.group(1) if supplement else number


def reg_no(report_number: str | None) -> str:
    """The reporter's FDA registration number: the first segment of the report number, if it is 5-12 digits."""
    segment = (report_number or "").split("-")[0].strip()
    return segment if segment.isdigit() and 5 <= len(segment) <= 12 else ""


def norm_udi(udi_di: str | None, udi_public: str | None) -> str:
    """GTIN-14 normalization.

    (01) AI from udi_public wins; else udi_di digits right-aligned/zero-padded to 14
    (GTIN-8/12/13 -> 14; longer -> last 14).
    """
    application_identifier = re.search(r"\(01\)(\d{14})", udi_public or "")
    if application_identifier:
        return application_identifier.group(1)
    digits = re.sub(r"\D", "", udi_di or "")
    if len(digits) in GTIN_LENGTHS:
        return digits.zfill(14)
    if len(digits) > 14:
        return digits[-14:].zfill(14) if digits.strip("0") else ""
    gtin = GTIN14.search(udi_public or "")
    return gtin.group(1) if gtin else ""


def index_row(record: Record) -> list[str | int]:
    """The index columns of one report (COLS), taken from the report and its first device."""
    devices = record.get("device") or [{}]
    device = devices[0]
    return [
        record.get("mdr_report_key", ""),
        (record.get("date_received") or "")[:8],
        (record.get("event_type") or "")[:MAX_EVENT_TYPE_CHARS],
        norm_id(device.get("device_report_product_code")),
        norm_pma(record.get("pma_pmn_number")),
        norm_udi(device.get("udi_di"), device.get("udi_public")),
        reg_no(record.get("report_number")),
        norm_text(device.get("manufacturer_d_name")),
        norm_text(device.get("brand_name"))[:MAX_BRAND_CHARS],
        norm_id(device.get("model_number"))[:MAX_ID_CHARS],
        norm_id(device.get("catalog_number"))[:MAX_ID_CHARS],
        norm_id(device.get("lot_number"))[:MAX_ID_CHARS],
        len(devices),
    ]


def index_file(source: Path, destination: Path) -> int:
    """Write the index of one quarter file; returns the number of reports."""
    temporary = destination.with_suffix(".tmp")
    rows = 0
    with (
        gzip.open(source, "rt", encoding="utf-8") as reports,
        gzip.open(temporary, "wt", encoding="utf-8", newline="") as out,
    ):
        writer = csv.writer(out)
        writer.writerow(COLS)
        for line in reports:
            writer.writerow(index_row(json.loads(line)))
            rows += 1
    temporary.rename(destination)
    return rows


def main() -> None:
    """Index every quarter file that has no index yet."""
    OUT.mkdir(parents=True, exist_ok=True)
    sources = sorted(SOURCE_DIR.glob("*.jsonl.gz"))
    total = 0
    for position, source in enumerate(sources):
        destination = OUT / (source.name.replace(".jsonl.gz", ".csv.gz"))
        if destination.exists():
            continue
        total += index_file(source, destination)
        if position % PROGRESS_EVERY_FILES == 0:
            print(f"[{position + 1}/{len(sources)}] {source.name} rows so far {total:,}", flush=True)
    print(f"DONE {total:,} rows -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
