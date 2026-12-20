#!/usr/bin/env python3
"""Final overview checks:
a) MAUDE duplicate/follow-up factor (2024 sample): mdr_report_key vs
   report_number vs exact-duplicate narratives
b) narrative quality 2024: (b)(4) redaction share, duplicate-text share
c) mdr_text text_type distribution (exact counts)
d) 2022 volume-spike attribution: top product codes 2021 vs 2022
e) infusion-scope recall rows per year 2014-2026

Output: data/profile/last_checks_<date>.json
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
type TermCount = dict[str, Any]  # {"term": value, "count": number of records}

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://api.fda.gov"
SNAPSHOT = datetime.date.today().isoformat()
OUT = ROOT / "data" / "profile" / f"last_checks_{SNAPSHOT}.json"

SLEEP = 0.35
TRIES = 3
TIMEOUT_SECONDS = 60
HTTP_ERROR_WAIT_SECONDS = 20
ERROR_WAIT_SECONDS = 3

SAMPLE_SKIPS = (0, 8000, 16000)
NARRATIVE_TEXT_TYPE = "Description of Event or Problem"
REDACTION_MARKERS = ("(B)(4)", "(B)(6)")
SPIKE_YEARS = (2021, 2022)
SPIKE_CODES_ASKED = 15
SPIKE_CODES_PRINTED = 8
INFUSION_CODES = "(FRN QFG OYC LZG LKK MEA MEB LZH LDR OPP LZF)"
INFUSION_RECALL_YEARS = range(2014, 2027)


class OpenFda:
    """The openFDA API with a key: every answered call is followed by a short wait."""

    def __init__(self, api_key: str) -> None:
        """Keep the key."""
        self.api_key = api_key

    def get(self, endpoint: str, **params: str | int) -> Record | None:
        """GET with retry; the parsed answer, None if nothing matches or every try fails."""
        params["api_key"] = self.api_key
        url = f"{BASE}/{endpoint}.json?" + urllib.parse.urlencode(params)
        for _ in range(TRIES):
            try:
                with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
                    answer = json.load(response)
                time.sleep(SLEEP)
                return answer
            except urllib.error.HTTPError as error:
                time.sleep(SLEEP if error.code == 404 else HTTP_ERROR_WAIT_SECONDS)
                if error.code == 404:
                    return None
            except Exception:
                time.sleep(ERROR_WAIT_SECONDS)
        return None


def load_env() -> None:
    """Read the settings in .env into the environment (values already set stay)."""
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip().strip('"'))


def year_range(datefield: str, year: int) -> str:
    """Search term for all records of one calendar year."""
    return f"{datefield}:[{year}0101 TO {year}1231]"


def duplicates_and_narratives_2024(api: OpenFda) -> Record:
    """a+b) Duplicate factor and narrative quality on a sample of the reports of 2024."""
    sample: list[Record] = []
    for skip in SAMPLE_SKIPS:
        answer = api.get("device/event", search=year_range("date_received", 2024), skip=skip, limit=1000)
        if answer:
            sample.extend(answer["results"])
    report_keys = [record.get("mdr_report_key") for record in sample]
    report_numbers = [record.get("report_number") for record in sample]
    narratives: list[str] = []
    for record in sample:
        for text in record.get("mdr_text") or []:
            if text.get("text_type_code") == NARRATIVE_TEXT_TYPE and text.get("text"):
                narratives.append(text["text"].strip().upper())
                break
    narrative_counts = Counter(narratives)
    duplicate_rows = sum(count for _, count in narrative_counts.items() if count > 1)
    redacted = sum(1 for narrative in narratives if any(marker in narrative for marker in REDACTION_MARKERS))
    followups = sum(1 for record in sample if "Followup" in (record.get("type_of_report") or []))
    return {
        "n": len(sample),
        "unique_mdr_report_key": len(set(report_keys)),
        "unique_report_number": len(set(report_numbers)),
        "followup_tagged": followups,
        "narratives": len(narratives),
        "exact_duplicate_narrative_rows": duplicate_rows,
        "top_duplicate_narrative": narrative_counts.most_common(1)[0] if narrative_counts else None,
        "redaction_marker_share": round(redacted / max(1, len(narratives)), 3),
    }


def text_types(api: OpenFda) -> list[TermCount]:
    """c) The types of report texts with their counts."""
    answer = api.get("device/event", count="mdr_text.text_type_code.exact", limit=10)
    return answer["results"] if answer else []


def top_codes_of_spike_years(api: OpenFda) -> dict[int, list[TermCount]]:
    """d) The product codes with the most reports in 2021 and in 2022, with the change printed."""
    tops: dict[int, list[TermCount]] = {}
    for year in SPIKE_YEARS:
        answer = api.get(
            "device/event",
            count="device.device_report_product_code.exact",
            search=year_range("date_received", year),
            limit=SPIKE_CODES_ASKED,
        )
        tops[year] = answer["results"] if answer else []
    count_2021 = {row["term"]: row["count"] for row in tops[2021]}
    for row in tops[2022][:SPIKE_CODES_PRINTED]:
        delta = row["count"] - count_2021.get(row["term"], 0)
        print(f"  2022 {row['term']}: {row['count']:,} ({'+' if delta >= 0 else ''}{delta:,} vs 2021)", flush=True)
    return tops


def infusion_recall_rows_per_year(api: OpenFda) -> dict[int, int]:
    """e) Number of recall rows with an infusion product code, per year of initiation."""
    per_year: dict[int, int] = {}
    for year in INFUSION_RECALL_YEARS:
        answer = api.get(
            "device/recall",
            search=f"product_code:{INFUSION_CODES} AND {year_range('event_date_initiated', year)}",
            limit=1,
        )
        per_year[year] = answer["meta"]["results"]["total"] if answer else 0
    return per_year


def main() -> None:
    """Run the five checks in order and write the result."""
    load_env()
    api = OpenFda(os.environ["FDA_API_KEY"])
    out: Record = {"snapshot_date": SNAPSHOT}

    print("== a/b) dedup + narrative quality", flush=True)
    out["dedup_2024"] = duplicates_and_narratives_2024(api)
    print(f"  {out['dedup_2024']}", flush=True)

    out["mdr_text_types"] = text_types(api)

    print("== d) 2022 spike attribution", flush=True)
    out["top_codes_2021_2022"] = top_codes_of_spike_years(api)

    print("== e) infusion recall rows per year", flush=True)
    infusion_rows = infusion_recall_rows_per_year(api)
    print(f"  {infusion_rows}", flush=True)
    out["infusion_recall_rows_per_year"] = infusion_rows

    OUT.write_text(json.dumps(out, indent=1))
    print(f"DONE -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
