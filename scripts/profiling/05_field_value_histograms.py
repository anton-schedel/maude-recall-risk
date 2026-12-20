#!/usr/bin/env python3
"""Systematic value sweep: top values + bucket count for EVERY searchable
field in device/event, device/recall, device/enforcement (no judgment calls).

Skips only free-text/date/id fields where a value histogram is meaningless.
Output: data/profile/field_values_<date>.json
"""

import datetime
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from pathlib import Path
from typing import Any

type Record = dict[str, Any]
type TermCount = dict[str, Any]  # {"term": value, "count": number of records}

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://api.fda.gov"
SNAPSHOT = datetime.date.today().isoformat()
OUT = ROOT / "data" / "profile" / f"field_values_{SNAPSHOT}.json"
FIELD_OVERVIEW = ROOT / "data" / "profile" / "field_overview_2026-08-30.json"  # output of 03: the field paths

SLEEP = 0.35
TIMEOUT_SECONDS = 60
ERROR_WAIT_SECONDS = 3
MAX_BUCKETS = 1000
TOP_VALUES_KEPT = 6

# a field whose path contains one of these is free text, a date or an identifier and is skipped
SKIP_SUBSTRINGS = (
    "date",
    "text",
    "address",
    "zip",
    "postal",
    "phone",
    "contact",
    "_key",
    "report_number",
    "number_devices",
    "sequence_number",
    "udi_",
    "lot_number",
    "model_number",
    "catalog_number",
    "city",
    "product_description",
    "reason_for_recall",
    "code_info",
    "product_quantity",
    "distribution_pattern",
    "recalling_firm",
    "manufacturer_d_name",
    "manufacturer_g1_name",
    "brand_name",
    "generic_name",
    "device_name",
    "firm_fei",
    "fei_number",
    "cfres",
    "res_event",
    "product_res",
    "recall_number",
    "event_id",
    "registration_number",
    "k_number",
    "pma_number",
    "device_age",
)


class OpenFda:
    """Count requests to the openFDA API with a key: every call is counted and followed by a short wait."""

    def __init__(self, api_key: str) -> None:
        """Keep the key and start with no calls made."""
        self.api_key = api_key
        self.calls = 0

    def value_counts(self, endpoint: str, field: str) -> list[TermCount] | None:
        """Values of a field with their record counts: first with the exact form of the field, then the plain one."""
        buckets = None
        for variant in (field + ".exact", field):
            url = f"{BASE}/{endpoint}.json?" + urllib.parse.urlencode(
                {"count": variant, "limit": MAX_BUCKETS, "api_key": self.api_key}
            )
            try:
                with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
                    buckets = json.load(response).get("results")
                self.calls += 1
                time.sleep(SLEEP)
                if buckets:
                    break
            except urllib.error.HTTPError:
                self.calls += 1
                time.sleep(SLEEP)
            except Exception:
                time.sleep(ERROR_WAIT_SECONDS)
        return buckets

    def sweep(self, endpoint: str, fields: Iterable[str]) -> dict[str, Record]:
        """Number of distinct values and the top values of every field that is not skipped."""
        result: dict[str, Record] = {}
        for path in sorted(fields):
            if any(part in path.lower() for part in SKIP_SUBSTRINGS):
                continue
            field = path.replace("[]", "")
            buckets = self.value_counts(endpoint, field)
            if buckets:
                result[field] = {
                    "n_buckets": len(buckets),
                    "top": [(bucket["term"], bucket["count"]) for bucket in buckets[:TOP_VALUES_KEPT]],
                }
                print(f"  {endpoint} {field}: {len(buckets)} buckets, top {buckets[0]['term'][:40]!r}", flush=True)
            else:
                result[field] = {"n_buckets": 0, "top": [], "note": "not countable"}
        return result


def load_env() -> None:
    """Read the settings in .env into the environment (values already set stay)."""
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip().strip('"'))


def main() -> None:
    """Sweep the fields of the three datasets and write the result."""
    load_env()
    api = OpenFda(os.environ["FDA_API_KEY"])
    with open(FIELD_OVERVIEW) as handle:
        overview = json.load(handle)
    out: Record = {"snapshot_date": SNAPSHOT}
    out["event"] = api.sweep("device/event", overview["event_fields"].keys())
    out["recall"] = api.sweep("device/recall", overview["recall_fields"].keys())
    out["enforcement"] = api.sweep("device/enforcement", overview["enforcement_fields"].keys())
    out["api_calls"] = api.calls
    OUT.write_text(json.dumps(out, indent=1))
    print(f"DONE {api.calls} calls -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
