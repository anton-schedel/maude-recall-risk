#!/usr/bin/env python3
"""Deep-dive additions to the data profile:

a) udi_di fill per year 2014-2026 (value-level, n<=200/yr)
b) complete field overview: every field path occurring in sampled records,
   with non-empty share, for device/event, device/recall, device/enforcement
c) top-5 product codes by MAUDE reports and by recalls, names resolved via
   device/classification, with the complementary count for each

Output: data/profile/field_overview_<date>.json  (~70 API calls)
"""

import datetime
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

type Record = dict[str, Any]  # one record, or one whole answer, of the openFDA API
type TermCount = dict[str, Any]  # {"term": value, "count": number of records}
type FieldPath = str  # e.g. "device[].udi_di"

BASE = "https://api.fda.gov"
OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "profile"
SNAPSHOT = datetime.date.today().isoformat()
OUT_FILE = OUT_DIR / f"field_overview_{SNAPSHOT}.json"
VOLUME_PROFILE = OUT_DIR / "profile_2026-08-30.json"  # output of 01, read for the recall counts per product code

SLEEP = 1.6
TRIES = 3
TIMEOUT_SECONDS = 30
BLOCKED_WAIT_SECONDS = 30  # after "forbidden" or "too many requests"
ERROR_WAIT_SECONDS = 5

EMPTY_VALUES = ("", "N/A", "NA", "UNK", "UNKNOWN", "*")
UDI_YEARS = range(2014, 2027)
UDI_SKIPS = (0, 5000)
EVENT_WALK_YEARS = (2018, 2024)
EVENT_WALK_SKIPS = (0, 5000, 15000)
RECALL_WALK_YEARS = (2012, 2018, 2024)
ENFORCEMENT_WALK_YEARS = (2013, 2018, 2024)
PRODUCT_CODE_FIELD = "device.device_report_product_code"
TOP_CODES_ASKED = 15
TOP_CODES_KEPT = 10
TOP_CODES_IN_TABLE = 6  # from each side: reports and recalls


class OpenFda:
    """The openFDA API without a key: every call is counted and followed by a wait."""

    def __init__(self) -> None:
        """Start with no calls made."""
        self.calls = 0

    def get(self, endpoint: str, **params: str | int) -> Record | None:
        """GET with retry; the parsed answer, None if nothing matches or every try fails."""
        url = f"{BASE}/{endpoint}.json?" + urllib.parse.urlencode(params)
        for attempt in range(TRIES):
            try:
                with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
                    answer = json.load(response)
                self.calls += 1
                time.sleep(SLEEP)
                return answer
            except urllib.error.HTTPError as error:
                self.calls += 1
                if error.code == 404:
                    time.sleep(SLEEP)
                    return None
                print(f"  HTTP {error.code} {endpoint} try{attempt}", flush=True)
                time.sleep(BLOCKED_WAIT_SECONDS if error.code in (403, 429) else ERROR_WAIT_SECONDS)
            except Exception as error:
                print(f"  {endpoint}: {error}", flush=True)
                time.sleep(ERROR_WAIT_SECONDS)
        return None

    def records(self, endpoint: str, search: str, skip: int = 0, limit: int = 100) -> list[Record]:
        """One page of the records that match a search."""
        answer = self.get(endpoint, search=search, skip=skip, limit=limit)
        return answer.get("results", []) if answer else []

    def total(self, endpoint: str, search: str) -> int:
        """Number of records that match a search."""
        answer = self.get(endpoint, search=search, limit=1)
        return answer["meta"]["results"]["total"] if answer else 0


def nonempty(value: object) -> bool:
    """Whether a field holds a real value (not missing, blank, a placeholder or an empty list)."""
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() not in EMPTY_VALUES
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True


def year_range(datefield: str, year: int) -> str:
    """Search term for all records of one calendar year."""
    return f"{datefield}:[{year}0101 TO {year}1231]"


def walk(node: object, prefix: FieldPath, presence: set[FieldPath]) -> None:
    """Record non-empty presence for every field path in one record."""
    if isinstance(node, dict):
        for name, value in node.items():
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(value, dict):
                walk(value, path, presence)
            elif isinstance(value, list):
                if value and isinstance(value[0], dict):
                    walk(value[0], path + "[]", presence)  # first element only
                elif nonempty(value):
                    presence.add(path)
            elif nonempty(value):
                presence.add(path)


def field_shares(record_sets: list[list[Record]]) -> tuple[dict[FieldPath, float], int]:
    """Share of the records in which each field path has a value, and the number of records."""
    counts: dict[FieldPath, int] = {}
    total = 0
    for records in record_sets:
        for record in records:
            total += 1
            presence: set[FieldPath] = set()
            walk(record, "", presence)
            for path in presence:
                counts[path] = counts.get(path, 0) + 1
    return {path: round(count / total, 3) for path, count in sorted(counts.items())}, total


def udi_by_year(api: OpenFda) -> dict[int, Record]:
    """Share of sampled reports with a device identifier, per year (years without a sample are left out)."""
    udi: dict[int, Record] = {}
    for year in UDI_YEARS:
        sample: list[Record] = []
        for skip in UDI_SKIPS:
            sample.extend(api.records("device/event", year_range("date_received", year), skip))
        size = len(sample)
        if size:
            devices = [(record.get("device") or [{}])[0] for record in sample]
            filled = sum(1 for device in devices if nonempty(device.get("udi_di")))
            public = sum(1 for device in devices if nonempty(device.get("udi_public")))
            udi[year] = {"n": size, "udi_di": round(filled / size, 3), "udi_public": round(public / size, 3)}
        print(f"  {year}: {udi.get(year)}", flush=True)
    return udi


def top_event_codes(api: OpenFda) -> list[TermCount]:
    """The product codes with the most reports."""
    answer = api.get("device/event", count=f"{PRODUCT_CODE_FIELD}.exact", limit=TOP_CODES_ASKED)
    if not answer:
        answer = api.get("device/event", count=PRODUCT_CODE_FIELD, limit=TOP_CODES_ASKED)
    return answer["results"][:TOP_CODES_KEPT] if answer else []


def code_table(api: OpenFda, event_top: list[TermCount], recall_top: list[TermCount]) -> dict[str, Record]:
    """Name, class, reports and recalls of the top product codes of both sides."""
    recall_count_by_code = {row["term"]: row["count"] for row in recall_top}
    interesting = [row["term"] for row in event_top[:TOP_CODES_IN_TABLE]]
    interesting += [row["term"] for row in recall_top[:TOP_CODES_IN_TABLE]]
    codes = list(dict.fromkeys(interesting))  # without repeats, order kept

    table: dict[str, Record] = {}
    for code in codes:
        answer = api.get("device/classification", search=f"product_code:{code}", limit=1)
        classification = (answer or {}).get("results", [{}])[0]
        reports = next((row["count"] for row in event_top if row["term"] == code), None)
        if reports is None:
            reports = api.total("device/event", f"{PRODUCT_CODE_FIELD}:{code}")
        recalls = recall_count_by_code.get(code)
        if recalls is None:
            recalls = api.total("device/recall", f"product_code:{code}")
        table[code] = {
            "device_name": classification.get("device_name"),
            "specialty": classification.get("medical_specialty_description"),
            "device_class": classification.get("device_class"),
            "regulation": classification.get("regulation_number"),
            "event_reports": reports,
            "recalls": recalls,
        }
        print(f"  {code}: {table[code]}", flush=True)
    return table


def main() -> None:
    """Run the three parts in order and write the field overview."""
    api = OpenFda()
    out: Record = {"snapshot_date": SNAPSHOT}

    # a) UDI per year
    print("== udi per year", flush=True)
    out["udi_by_year"] = udi_by_year(api)

    # b) full field overview
    print("== full field walk: event", flush=True)
    event_sets = [
        api.records("device/event", year_range("date_received", year), skip)
        for year in EVENT_WALK_YEARS
        for skip in EVENT_WALK_SKIPS
    ]
    out["event_fields"], out["event_fields_n"] = field_shares(event_sets)

    print("== full field walk: recall", flush=True)
    recall_sets = [
        api.records("device/recall", year_range("event_date_initiated", year), 0) for year in RECALL_WALK_YEARS
    ]
    out["recall_fields"], out["recall_fields_n"] = field_shares(recall_sets)

    print("== full field walk: enforcement", flush=True)
    enforcement_sets = [
        api.records("device/enforcement", year_range("recall_initiation_date", year), 0)
        for year in ENFORCEMENT_WALK_YEARS
    ]
    out["enforcement_fields"], out["enforcement_fields_n"] = field_shares(enforcement_sets)

    # c) top product codes, both directions
    print("== product code tops", flush=True)
    event_top = top_event_codes(api)
    out["event_top_codes_raw"] = event_top
    with open(VOLUME_PROFILE) as handle:
        recall_top = json.load(handle)["recall_top_product_codes"]
    out["code_table"] = code_table(api, event_top, recall_top)

    OUT_FILE.write_text(json.dumps(out, indent=1))
    print(f"DONE: {api.calls} calls -> {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
