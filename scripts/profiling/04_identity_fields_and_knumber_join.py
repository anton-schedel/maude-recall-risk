#!/usr/bin/env python3
"""Deep verification pass with API key (bigger samples + new-field checks).

a) identity-field fill per year 2016-2026, n<=2000/yr (settles UDI curve jitter)
b) K-number join validation on named Class I anchor recalls:
   recall.k_numbers  <->  event.pma_pmn_number
c) new fields: patient outcome codes, product_problems for FRN,
   summary reports (VMSR) share + noe_summarized, type_of_report
d) reporting lag: date_of_event -> date_received on n=3000 (2024)

Output: data/profile/deep_checks_<date>.json
"""

import datetime
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

type Record = dict[str, Any]  # one record, or one whole answer, of the openFDA API

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://api.fda.gov"
SNAPSHOT = datetime.date.today().isoformat()
OUT = ROOT / "data" / "profile" / f"deep_checks_{SNAPSHOT}.json"

SLEEP = 0.3  # keyed tier: 240/min
TRIES = 3
TIMEOUT_SECONDS = 60
BLOCKED_WAIT_SECONDS = 30  # after "forbidden" or "too many requests"
ERROR_WAIT_SECONDS = 5

EMPTY_VALUES = ("", "N/A", "NA", "UNK", "UNKNOWN", "*")
IDENTITY_YEARS = range(2016, 2027)
IDENTITY_SKIPS = (0, 7000)
IDENTITY_DEVICE_FIELDS = ["udi_di", "model_number", "catalog_number", "lot_number"]
ANCHOR_RECALLS = [
    "Z-1667-2025",
    "Z-1609-2024",
    "Z-0427-2026",
    "Z-2334-2025",
    "Z-0120-2021",
    "Z-0610-2020",
    "Z-1285-2024",
    "Z-0094-2024",
    "Z-0002-2025",
    "Z-0154-2023",
]
K_NUMBERS_SHOWN = 5
K_NUMBERS_CHECKED = 3
LOOKBACK_YEARS = 2  # reports in the 24 months before the recall
CLEARANCE_FILL_CODES = ("FRN", "QFG", "MEA")
SUMMARY_REPORT_YEARS = range(2019, 2027)
LAG_SKIPS = (0, 20000, 40000)
MAX_LAG_DAYS = 3650
LONG_LAG_DAYS = 180


class OpenFda:
    """The openFDA API with a key: every call is counted and followed by a short wait."""

    def __init__(self, api_key: str | None) -> None:
        """Keep the key and start with no calls made."""
        self.api_key = api_key
        self.calls = 0

    def get(self, endpoint: str, **params: str | int | None) -> Record | None:
        """GET with retry; the parsed answer, None if nothing matches or every try fails."""
        params["api_key"] = self.api_key
        url = f"{BASE}/{endpoint}.json?" + urllib.parse.urlencode(params)
        for _ in range(TRIES):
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
                time.sleep(BLOCKED_WAIT_SECONDS if error.code in (403, 429) else ERROR_WAIT_SECONDS)
            except Exception:
                time.sleep(ERROR_WAIT_SECONDS)
        return None

    def records(self, endpoint: str, search: str, skip: int = 0, limit: int = 1000) -> list[Record]:
        """One page of the records that match a search."""
        answer = self.get(endpoint, search=search, skip=skip, limit=limit)
        return answer.get("results", []) if answer else []

    def total(self, endpoint: str, search: str) -> int:
        """Number of records that match a search."""
        answer = self.get(endpoint, search=search, limit=1)
        return answer["meta"]["results"]["total"] if answer else 0

    def top_values(self, field: str, limit: int, search: str | None = None) -> list[Record]:
        """The most frequent values of a report field with their record counts."""
        if search is None:
            answer = self.get("device/event", count=field, limit=limit)
        else:
            answer = self.get("device/event", count=field, limit=limit, search=search)
        return answer["results"] if answer else []


def load_env() -> None:
    """Read the settings in .env into the environment (values already set stay)."""
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip().strip('"'))


def nonempty(value: object) -> bool:
    """Whether a field holds a real value (not missing, blank, a placeholder or an empty list)."""
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() not in EMPTY_VALUES
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True


def year_range(year: int) -> str:
    """Search term for all reports received in one calendar year."""
    return f"date_received:[{year}0101 TO {year}1231]"


def first_device(record: Record) -> Record:
    """The first device of a report, an empty record if it has none."""
    return (record.get("device") or [{}])[0]


def identity_by_year(api: OpenFda) -> dict[int, Record]:
    """a) Share of sampled reports with each identity field, per year (years without a sample are left out)."""
    identity: dict[int, Record] = {}
    for year in IDENTITY_YEARS:
        sample: list[Record] = []
        for skip in IDENTITY_SKIPS:
            sample.extend(api.records("device/event", year_range(year), skip))
        size = len(sample)
        if not size:
            continue
        devices = [first_device(record) for record in sample]
        identity[year] = {
            "n": size,
            **{
                name: round(sum(nonempty(device.get(name)) for device in devices) / size, 3)
                for name in IDENTITY_DEVICE_FIELDS
            },
            "pma_pmn_number": round(sum(nonempty(record.get("pma_pmn_number")) for record in sample) / size, 3),
            "summary_flag_Y": round(sum(record.get("summary_report_flag") == "Y" for record in sample) / size, 3),
        }
        print(f"  {year}: {identity[year]}", flush=True)
    return identity


def reports_of_k_number(api: OpenFda, k_number: str, initiated: str) -> Record:
    """Reports that carry one K-number: all, those in the 24 months before the recall, and their top firms."""
    total = api.total("device/event", f'pma_pmn_number:"{k_number}"')
    before_recall = 0
    if initiated and total:
        window_start = str(int(initiated[:4]) - LOOKBACK_YEARS) + initiated[4:8]
        before_recall = api.total(
            "device/event", f'pma_pmn_number:"{k_number}" AND date_received:[{window_start} TO {initiated}]'
        )
    firms: list[tuple[str, int]] = []
    if total:
        sample = api.records("device/event", f'pma_pmn_number:"{k_number}"', limit=20)
        firms = list(Counter(first_device(record).get("manufacturer_d_name", "?") for record in sample).most_common(2))
    return {"maude_total": total, "maude_24mo_pre": before_recall, "top_firms": firms}


def k_number_join(api: OpenFda) -> dict[str, Record]:
    """b) For each anchor recall: its K-numbers and the reports that carry them."""
    checks: dict[str, Record] = {}
    for recall_number in ANCHOR_RECALLS:
        found = api.records("device/recall", f'product_res_number.exact:"{recall_number}"', limit=1) or api.records(
            "device/recall", f'product_res_number:"{recall_number}"', limit=1
        )
        if not found:
            checks[recall_number] = {"error": "recall not found"}
            continue
        recall = found[0]
        k_numbers = recall.get("k_numbers") or []
        openfda_k_numbers = (recall.get("openfda") or {}).get("k_number") or []
        if isinstance(openfda_k_numbers, str):
            openfda_k_numbers = [openfda_k_numbers]
        initiated = (recall.get("event_date_initiated") or "").replace("-", "")[:8]
        entry: Record = {
            "firm": recall.get("recalling_firm"),
            "code": recall.get("product_code"),
            "initiated": recall.get("event_date_initiated"),
            "k_numbers": k_numbers[:K_NUMBERS_SHOWN],
            "openfda_k": openfda_k_numbers[:K_NUMBERS_SHOWN],
            "per_k": {},
        }
        for k_number in (k_numbers or openfda_k_numbers)[:K_NUMBERS_CHECKED]:
            reports = reports_of_k_number(api, k_number, initiated)
            entry["per_k"][k_number] = reports
            print(
                f"  {recall_number} {k_number}: total {reports['maude_total']}, "
                f"24mo-pre {reports['maude_24mo_pre']}, firms {reports['top_firms']}",
                flush=True,
            )
        checks[recall_number] = entry
    return checks


def clearance_fill_by_code(api: OpenFda) -> dict[str, Record]:
    """How many infusion reports carry any pma_pmn_number, per key code (codes without a sample are left out)."""
    fill: dict[str, Record] = {}
    for code in CLEARANCE_FILL_CODES:
        sample = api.records(
            "device/event",
            f"device.device_report_product_code:{code} AND date_received:[20200101 TO 20261231]",
            limit=1000,
        )
        if sample:
            share = sum(nonempty(record.get("pma_pmn_number")) for record in sample) / len(sample)
            values = Counter(
                record.get("pma_pmn_number") for record in sample if nonempty(record.get("pma_pmn_number"))
            )
            fill[code] = {"n": len(sample), "share": round(share, 3), "top_values": values.most_common(5)}
            print(f"  {code}: pma_pmn fill {share:.0%}, top {values.most_common(3)}", flush=True)
    return fill


def summary_reports_per_year(api: OpenFda) -> dict[int, int]:
    """c) Number of summary reports received per year."""
    per_year: dict[int, int] = {}
    for year in SUMMARY_REPORT_YEARS:
        per_year[year] = api.total("device/event", f'summary_report_flag:"Y" AND {year_range(year)}')
        print(f"  summary reports {year}: {per_year[year]:,}", flush=True)
    return per_year


def summarized_events_2024(api: OpenFda) -> Record | None:
    """c) How many events one summary report of 2024 stands for; None if the sample has none."""
    sample = api.records("device/event", f'summary_report_flag:"Y" AND {year_range(2024)}', limit=500)
    counts = [
        int(record["noe_summarized"])
        for record in sample
        if str(record.get("noe_summarized", "")).isdigit() and int(record["noe_summarized"]) > 0
    ]
    counts.sort()
    if not counts:
        return None
    return {
        "n": len(counts),
        "median": counts[len(counts) // 2],
        "p90": counts[int(len(counts) * 0.9)],
        "max": counts[-1],
        "sum": sum(counts),
    }


def reporting_lag_2024(api: OpenFda) -> Record | None:
    """d) Days from the event to the receipt of the report, on a sample of 2024; None without valid dates."""
    sample: list[Record] = []
    for skip in LAG_SKIPS:
        sample.extend(api.records("device/event", year_range(2024), skip))
    lags: list[int] = []
    for record in sample:
        event_date, received_date = record.get("date_of_event"), record.get("date_received")
        if event_date and received_date and len(event_date) == 8 and len(received_date) == 8:
            try:
                event_day = datetime.date(int(event_date[:4]), int(event_date[4:6]), int(event_date[6:8]))
                received_day = datetime.date(int(received_date[:4]), int(received_date[4:6]), int(received_date[6:8]))
                lag = (received_day - event_day).days
                if 0 <= lag <= MAX_LAG_DAYS:
                    lags.append(lag)
            except ValueError:
                pass
    lags.sort()
    if not lags:
        return None
    return {
        "n": len(lags),
        "median": lags[len(lags) // 2],
        "p75": lags[int(len(lags) * 0.75)],
        "p90": lags[int(len(lags) * 0.9)],
        "share_gt_180d": round(sum(lag > LONG_LAG_DAYS for lag in lags) / len(lags), 3),
    }


def main() -> None:
    """Run the four checks in order and write the result."""
    load_env()
    api = OpenFda(os.environ.get("FDA_API_KEY"))
    out: Record = {"snapshot_date": SNAPSHOT}

    print("== a) identity fields per year (n=2000)", flush=True)
    out["identity_by_year"] = identity_by_year(api)

    print("== b) K-number join validation", flush=True)
    out["k_join"] = k_number_join(api)
    clearance_fill = clearance_fill_by_code(api)
    if clearance_fill:
        out["pma_fill_by_code"] = clearance_fill

    print("== c) new-field distributions", flush=True)
    out["patient_outcomes"] = api.top_values("patient.sequence_number_outcome.exact", 30)
    out["frn_product_problems"] = api.top_values(
        "product_problems.exact", 25, search="device.device_report_product_code:FRN"
    )
    out["type_of_report"] = api.top_values("type_of_report.exact", 15)
    out["summary_reports_per_year"] = summary_reports_per_year(api)
    summarized = summarized_events_2024(api)
    if summarized:
        out["noe_summarized_2024"] = summarized
        print(f"  noe_summarized 2024: {out['noe_summarized_2024']}", flush=True)

    print("== d) reporting lag", flush=True)
    lag = reporting_lag_2024(api)
    if lag:
        out["reporting_lag_days_2024"] = lag
        print(f"  lag 2024: {out['reporting_lag_days_2024']}", flush=True)

    out["api_calls"] = api.calls
    OUT.write_text(json.dumps(out, indent=1))
    print(f"DONE {api.calls} calls -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
