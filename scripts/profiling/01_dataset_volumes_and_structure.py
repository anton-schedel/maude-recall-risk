#!/usr/bin/env python3
"""Profile the openFDA device datasets for the thesis data chapter.

Datasets: device/event (MAUDE), device/recall (RES), device/enforcement.
Only count / _exists_ / limit=1 queries - no bulk download.
~380 API calls; at 40 req/min (no API key) this takes ~11 min.

Output: data/profile/profile_<date>.json  (one JSON, sectioned)
Snapshot date is recorded inside the output.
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
type CountsPerYear = dict[int, int]

BASE = "https://api.fda.gov"
OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "profile"
SNAPSHOT = datetime.date.today().isoformat()
OUT_FILE = OUT_DIR / f"profile_{SNAPSHOT}.json"

SLEEP = 1.6  # stay under 40 req/min
TRIES = 4
TIMEOUT_SECONDS = 30
RATE_LIMIT_WAIT_SECONDS = 30
ERROR_WAIT_SECONDS = 5

EVENT = "device/event"
RECALL = "device/recall"
ENFORCEMENT = "device/enforcement"
DATE_FIELDS = {EVENT: "date_received", RECALL: "event_date_initiated", ENFORCEMENT: "recall_initiation_date"}

EVENT_YEARS = range(1991, 2027)
RECALL_YEARS = range(2000, 2027)
ENFORCEMENT_YEARS = range(2004, 2027)
EVENT_TYPE_DRIFT_YEARS = [2000, 2005, 2010, 2015, 2018, 2021, 2024]
CLASSIFICATION_DRIFT_YEARS = [2006, 2010, 2014, 2018, 2022, 2025]
INFUSION_CODES = ["FRN", "QFG", "OYC", "LZG", "LKK", "MEA", "MEB", "LZH", "QJY", "MRH", "LDR", "OPP", "FIH", "LZF"]

EVENT_FIELDS = [
    "event_type",
    "date_of_event",
    "source_type",
    "reporter_occupation_code",
    "product_problems",
    "summary_report_flag",
    "health_professional",
    "remedial_action",
    "number_devices_in_event",
    "adverse_event_flag",
    "device.brand_name",
    "device.generic_name",
    "device.model_number",
    "device.lot_number",
    "device.udi_di",
    "device.device_report_product_code",
    "device.manufacturer_d_name",
    "device.openfda.regulation_number",
    "mdr_text.text",
]
EVENT_FILL_YEARS = [1995, 2000, 2005, 2010, 2015, 2018, 2021, 2024, 2026]
RECALL_FIELDS = [
    "product_code",
    "product_description",
    "reason_for_recall",
    "root_cause_description",
    "recalling_firm",
    "code_info",
    "event_date_initiated",
    "event_date_terminated",
    "event_date_posted",
    "product_quantity",
    "distribution_pattern",
    "action",
    "openfda.k_number",
    "openfda.device_class",
    "firm_fda_number",
]
RECALL_FILL_YEARS = [2005, 2010, 2015, 2018, 2021, 2024]
ENFORCEMENT_FIELDS = [
    "classification",
    "recall_number",
    "reason_for_recall",
    "product_description",
    "recall_initiation_date",
    "center_classification_date",
    "report_date",
    "code_info",
    "product_quantity",
    "distribution_pattern",
    "voluntary_mandated",
    "initial_firm_notification",
    "event_id",
]
# (name in the output, endpoint, year of the sample record)
SAMPLE_RECORDS = [
    ("event_1996", EVENT, 1996),
    ("event_2010", EVENT, 2010),
    ("event_2025", EVENT, 2025),
    ("recall_2012", RECALL, 2012),
    ("recall_2024", RECALL, 2024),
    ("enforcement_2024", ENFORCEMENT, 2024),
]


class OpenFda:
    """The openFDA API without a key: every call is counted and followed by a wait."""

    def __init__(self) -> None:
        """Start with no calls made."""
        self.calls = 0

    def get(self, endpoint: str, params: dict[str, Any]) -> Record | None:
        """GET with retry; returns parsed JSON or None (404 = no matches)."""
        url = f"{BASE}/{endpoint}.json?" + urllib.parse.urlencode(params)
        for attempt in range(TRIES):
            try:
                with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
                    self.calls += 1
                    time.sleep(SLEEP)
                    return json.load(response)
            except urllib.error.HTTPError as error:
                self.calls += 1
                if error.code == 404:
                    time.sleep(SLEEP)
                    return None
                wait = RATE_LIMIT_WAIT_SECONDS if error.code == 429 else ERROR_WAIT_SECONDS
                print(f"  HTTP {error.code} on {endpoint} attempt {attempt}: wait {wait}s", flush=True)
                time.sleep(wait)
            except Exception as error:  # timeouts, resets
                print(f"  error on {endpoint}: {error}", flush=True)
                time.sleep(ERROR_WAIT_SECONDS)
        return None

    def total(self, endpoint: str, search: str | None = None) -> int:
        """Number of records that match a search (all records without one)."""
        params: dict[str, Any] = {"limit": 1}
        if search:
            params["search"] = search
        answer = self.get(endpoint, params)
        return answer["meta"]["results"]["total"] if answer else 0

    def count(self, endpoint: str, field: str, search: str | None = None, limit: int = 100) -> list[TermCount]:
        """The most frequent values of a field with their record counts."""
        params: dict[str, Any] = {"count": field, "limit": limit}
        if search:
            params["search"] = search
        answer = self.get(endpoint, params)
        return answer["results"] if answer else []

    def first_record(self, endpoint: str, datefield: str, order: str, search: str | None = None) -> Record | None:
        """The first record when sorted by a date field, ascending or descending."""
        params: dict[str, Any] = {"limit": 1, "sort": f"{datefield}:{order}"}
        if search:
            params["search"] = search
        answer = self.get(endpoint, params)
        return answer["results"][0] if answer else None


def year_range(datefield: str, year: int) -> str:
    """Search term for all records of one calendar year."""
    return f"{datefield}:[{year}0101 TO {year}1231]"


def section(name: str, api: OpenFda) -> None:
    """Print the start of a section with the calls made so far."""
    print(f"== {name} (calls so far: {api.calls})", flush=True)


def totals(api: OpenFda) -> dict[str, int]:
    """Number of records of each dataset."""
    return {
        "event": api.total(EVENT),
        "recall": api.total(RECALL),
        "enforcement": api.total(ENFORCEMENT),
    }


def date_bounds(api: OpenFda) -> dict[str, Record]:
    """Earliest and latest date of each dataset."""
    bounds: dict[str, Record] = {}
    for endpoint, datefield in DATE_FIELDS.items():
        earliest = api.first_record(endpoint, datefield, "asc")
        latest = api.first_record(endpoint, datefield, "desc")
        bounds[endpoint] = {
            "field": datefield,
            "earliest": (earliest or {}).get(datefield),
            "latest": (latest or {}).get(datefield),
        }
    return bounds


def records_per_year(api: OpenFda, endpoint: str, years: range) -> CountsPerYear:
    """Number of records of a dataset per year of its date field."""
    return {year: api.total(endpoint, year_range(DATE_FIELDS[endpoint], year)) for year in years}


def subgroups(api: OpenFda) -> dict[str, list[TermCount]]:
    """Most frequent values of the grouping fields of the three datasets."""
    return {
        "event_event_type": api.count(EVENT, "event_type.exact"),
        "event_source_type": api.count(EVENT, "source_type.exact"),
        "event_reporter_occupation": api.count(EVENT, "reporter_occupation_code.exact", limit=40),
        "event_top_product_codes": api.count(EVENT, "device.device_report_product_code.exact", limit=1000),
        "event_top_specialty": api.count(EVENT, "device.openfda.medical_specialty_description.exact", limit=60),
        "event_top_device_names": api.count(EVENT, "device.openfda.device_name.exact", limit=50),
        "recall_top_product_codes": api.count(RECALL, "product_code.exact", limit=1000),
        "recall_root_causes": api.count(RECALL, "root_cause_description.exact", limit=60),
        "recall_status": api.count(RECALL, "recall_status.exact"),
        "enforcement_classification": api.count(ENFORCEMENT, "classification.exact"),
        "enforcement_voluntary": api.count(ENFORCEMENT, "voluntary_mandated.exact", limit=20),
        "enforcement_notification": api.count(ENFORCEMENT, "initial_firm_notification.exact", limit=20),
        "enforcement_status": api.count(ENFORCEMENT, "status.exact"),
    }


def values_by_year(api: OpenFda, endpoint: str, field: str, years: list[int]) -> dict[int, list[TermCount]]:
    """Most frequent values of a field in each of the given years."""
    return {year: api.count(endpoint, field, search=year_range(DATE_FIELDS[endpoint], year)) for year in years}


def infusion_scope(api: OpenFda) -> dict[str, dict[str, int]]:
    """Reports and recalls of each infusion product code (thesis subgroup)."""
    return {
        code: {
            "event_total": api.total(EVENT, f"device.device_report_product_code:{code}"),
            "recall_total": api.total(RECALL, f"product_code:{code}"),
        }
        for code in INFUSION_CODES
    }


def fill_counts(api: OpenFda, endpoint: str, fields: list[str], years: list[int]) -> dict[str | int, dict[str, int]]:
    """Number of records in which each field exists: overall, then per year."""
    fill: dict[str | int, dict[str, int]] = {"_overall": {}}
    for name in fields:
        fill["_overall"][name] = api.total(endpoint, f"_exists_:{name}")
    for year in years:
        fill[year] = {}
        in_year = year_range(DATE_FIELDS[endpoint], year)
        for name in fields:
            fill[year][name] = api.total(endpoint, f"_exists_:{name} AND {in_year}")
    return fill


def fill_years_meta(years: list[int], records_of_year: CountsPerYear) -> Record:
    """The years of a fill table with the number of records of each year."""
    return {"years": years, "denominators": {year: records_of_year.get(year) for year in years}}


def sample_records(api: OpenFda) -> dict[str, Record | None]:
    """First record of selected years, for the field inventory."""
    return {
        name: api.first_record(endpoint, DATE_FIELDS[endpoint], "asc", year_range(DATE_FIELDS[endpoint], year))
        for name, endpoint, year in SAMPLE_RECORDS
    }


def main() -> None:
    """Query all sections in order and write the profile."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    api = OpenFda()
    profile: Record = {"snapshot_date": SNAPSHOT, "note": "counts via openFDA API; no API key; MAUDE updates weekly"}

    # 1. totals + earliest/latest
    section("totals", api)
    profile["totals"] = totals(api)
    section("earliest/latest records", api)
    profile["date_bounds"] = date_bounds(api)

    # 2. per-year volumes
    section("per-year volumes: event", api)
    events_per_year = records_per_year(api, EVENT, EVENT_YEARS)
    profile["event_per_year"] = events_per_year
    section("per-year volumes: recall", api)
    recalls_per_year = records_per_year(api, RECALL, RECALL_YEARS)
    profile["recall_per_year"] = recalls_per_year
    section("per-year volumes: enforcement", api)
    profile["enforcement_per_year"] = records_per_year(api, ENFORCEMENT, ENFORCEMENT_YEARS)

    # 3. subgroup structure
    section("subgroups", api)
    profile.update(subgroups(api))
    section("event_type drift", api)
    profile["event_type_by_year"] = values_by_year(api, EVENT, "event_type.exact", EVENT_TYPE_DRIFT_YEARS)
    section("classification drift", api)
    profile["enforcement_classification_by_year"] = values_by_year(
        api, ENFORCEMENT, "classification.exact", CLASSIFICATION_DRIFT_YEARS
    )
    section("infusion scope", api)
    profile["infusion_scope"] = infusion_scope(api)

    # 4. field fill rates
    section("fill rates: event overall + per year", api)
    profile["event_fill"] = fill_counts(api, EVENT, EVENT_FIELDS, EVENT_FILL_YEARS)
    profile["event_fill_years_meta"] = fill_years_meta(EVENT_FILL_YEARS, events_per_year)
    section("fill rates: recall", api)
    profile["recall_fill"] = fill_counts(api, RECALL, RECALL_FIELDS, RECALL_FILL_YEARS)
    profile["recall_fill_years_meta"] = fill_years_meta(RECALL_FILL_YEARS, recalls_per_year)
    section("fill rates: enforcement (overall only)", api)
    profile["enforcement_fill"] = fill_counts(api, ENFORCEMENT, ENFORCEMENT_FIELDS, [])["_overall"]

    # 5. sample records (field inventory)
    section("sample records", api)
    profile["samples"] = sample_records(api)

    profile["api_calls_used"] = api.calls
    OUT_FILE.write_text(json.dumps(profile, indent=1))
    print(f"DONE: {api.calls} API calls -> {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
