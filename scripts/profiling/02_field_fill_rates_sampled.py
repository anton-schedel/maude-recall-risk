#!/usr/bin/env python3
"""Value-level fill rates for device/event (and enforcement spot-check).

Why: openFDA serializes many MAUDE fields as empty strings, so _exists_
queries report ~100% even when values are blank. This script samples up to
300 records per year (3 skip offsets x limit=100) and measures the share of
records with a NON-EMPTY value per field.

Sampling caveat (documented on purpose): openFDA ordering is deterministic,
so offsets are not a random sample. Good enough for a fill-rate profile;
the thesis pull uses proper partitioned draws.

Output: data/profile/fill_sampled_<date>.json  (~30 API calls)
"""

import datetime
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

type Record = dict[str, Any]  # one record of the openFDA API

BASE = "https://api.fda.gov"
OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "profile"
SNAPSHOT = datetime.date.today().isoformat()
OUT_FILE = OUT_DIR / f"fill_sampled_{SNAPSHOT}.json"
SLEEP = 1.6
TIMEOUT_SECONDS = 30

EMPTY_VALUES = ("", "N/A", "NA", "UNK", "UNKNOWN", "*")
EVENT_YEARS = [1995, 2000, 2005, 2010, 2015, 2018, 2021, 2024]
ENFORCEMENT_YEARS = [2013, 2018, 2024]
NARRATIVE_TEXT_TYPE = "Description of Event or Problem"
# name in the output -> field of the first device of a report
DEVICE_FIELDS = {
    "device.brand_name": "brand_name",
    "device.generic_name": "generic_name",
    "device.model_number": "model_number",
    "device.catalog_number": "catalog_number",
    "device.lot_number": "lot_number",
    "device.udi_di": "udi_di",
    "device.product_code": "device_report_product_code",
    "device.manufacturer_d_name": "manufacturer_d_name",
    "device.openfda": "openfda",
}
ENFORCEMENT_FIELDS = [
    "classification",
    "reason_for_recall",
    "product_description",
    "code_info",
    "product_quantity",
    "distribution_pattern",
    "initial_firm_notification",
    "recalling_firm",
    "event_id",
    "more_code_info",
]


def fetch(endpoint: str, search: str, skip: int, limit: int = 100) -> list[Record]:
    """One page of records; an empty list if the call fails."""
    url = f"{BASE}/{endpoint}.json?" + urllib.parse.urlencode({"search": search, "skip": skip, "limit": limit})
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
            answer = json.load(response)
        time.sleep(SLEEP)
        return answer.get("results", [])
    except Exception as error:
        print(f"  {endpoint} skip={skip}: {error}", flush=True)
        time.sleep(SLEEP)
        return []


def nonempty(value: object) -> bool:
    """Whether a field holds a real value (not missing, blank, a placeholder or an empty list)."""
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() not in EMPTY_VALUES
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True


def first_device(record: Record) -> Record:
    """The first device of a report, an empty record if it has none."""
    return (record.get("device") or [{}])[0]


def filled_share(records: list[Record], name: str) -> float:
    """Share of the records with a real value in a field, rounded to three digits."""
    return round(sum(1 for record in records if nonempty(record.get(name))) / len(records), 3)


def field_shares(records: list[Record]) -> dict[str, float]:
    """Share of the reports with a real value, per field."""
    devices = [first_device(record) for record in records]
    summary_reports = sum(1 for record in records if record.get("summary_report_flag") == "Y")
    return {
        "event_type": filled_share(records, "event_type"),
        "date_of_event": filled_share(records, "date_of_event"),
        "product_problems": filled_share(records, "product_problems"),
        "summary_report_flag_Y": round(summary_reports / len(records), 3),
        **{output_name: filled_share(devices, name) for output_name, name in DEVICE_FIELDS.items()},
        "mdr_text_any": filled_share(records, "mdr_text"),
        "patient_any": filled_share(records, "patient"),
    }


def narrative_stats(records: list[Record]) -> dict[str, float | int]:
    """Share of the reports with an event description and the length of these descriptions."""
    lengths: list[int] = []
    for record in records:
        for text in record.get("mdr_text") or []:
            if text.get("text_type_code") == NARRATIVE_TEXT_TYPE and nonempty(text.get("text")):
                lengths.append(len(text["text"]))
                break
    lengths.sort()
    return {
        "share_with_description": round(len(lengths) / len(records), 3),
        "median_chars": lengths[len(lengths) // 2] if lengths else 0,
        "p90_chars": lengths[int(len(lengths) * 0.9)] if lengths else 0,
    }


def profile_event_year(year: int, volume: int) -> dict[str, Any]:
    """Sample the reports of one year at three offsets and measure the fill of their fields."""
    records: list[Record] = []
    for skip in [0, min(5000, max(0, volume - 200)), min(15000, max(0, volume - 100))]:
        records.extend(fetch("device/event", f"date_received:[{year}0101 TO {year}1231]", skip))
    report_keys = {record.get("mdr_report_key") for record in records}
    stats: dict[str, Any] = {"n": len(records), "n_unique": len(report_keys)}
    if not records:
        return stats
    stats["fields"] = field_shares(records)
    stats["narrative"] = narrative_stats(records)
    return stats


def main() -> None:
    """Profile the sampled years of the reports and spot-check the enforcement fields."""
    with open(OUT_DIR / f"profile_{SNAPSHOT}.json") as handle:
        profile = json.load(handle)
    volumes = {int(year): volume for year, volume in profile["event_per_year"].items()}
    out: dict[str, Any] = {"snapshot_date": SNAPSHOT, "event_by_year": {}}
    for year in EVENT_YEARS:
        print(f"== event {year}", flush=True)
        out["event_by_year"][year] = profile_event_year(year, volumes.get(year, 0))

    # enforcement spot-check: empty-string shares
    print("== enforcement", flush=True)
    records: list[Record] = []
    for year in ENFORCEMENT_YEARS:
        records.extend(fetch("device/enforcement", f"recall_initiation_date:[{year}0101 TO {year}1231]", 0))
    if records:
        out["enforcement_nonempty"] = {name: filled_share(records, name) for name in ENFORCEMENT_FIELDS}
        out["enforcement_n"] = len(records)

    OUT_FILE.write_text(json.dumps(out, indent=1))
    print(f"DONE -> {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
