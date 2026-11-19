#!/usr/bin/env python3
"""Profile the openFDA device datasets for the thesis data chapter.

Datasets: device/event (MAUDE), device/recall (RES), device/enforcement.
Only count / _exists_ / limit=1 queries - no bulk download.
~380 API calls; at 40 req/min (no API key) this takes ~11 min.

Output: data/profile/profile_<date>.json  (one JSON, sectioned)
Snapshot date is recorded inside the output.
"""
import json
import time
import datetime
import pathlib
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://api.fda.gov"
OUT_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "profile"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SNAPSHOT = datetime.date.today().isoformat()
OUT_FILE = OUT_DIR / f"profile_{SNAPSHOT}.json"
SLEEP = 1.6  # stay under 40 req/min
N_CALLS = 0


def get(endpoint: str, params: dict):
    """GET with retry; returns parsed JSON or None (404 = no matches)."""
    global N_CALLS
    url = f"{BASE}/{endpoint}.json?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                N_CALLS += 1
                time.sleep(SLEEP)
                return json.load(r)
        except urllib.error.HTTPError as e:
            N_CALLS += 1
            if e.code == 404:
                time.sleep(SLEEP)
                return None
            wait = 30 if e.code == 429 else 5
            print(f"  HTTP {e.code} on {endpoint} attempt {attempt}: wait {wait}s", flush=True)
            time.sleep(wait)
        except Exception as e:  # timeouts, resets
            print(f"  error on {endpoint}: {e}", flush=True)
            time.sleep(5)
    return None


def total(endpoint: str, search=None) -> int:
    p = {"limit": 1}
    if search:
        p["search"] = search
    d = get(endpoint, p)
    return d["meta"]["results"]["total"] if d else 0


def count(endpoint: str, field: str, search=None, limit: int = 100):
    p = {"count": field, "limit": limit}
    if search:
        p["search"] = search
    d = get(endpoint, p)
    return d["results"] if d else []


def first_record(endpoint: str, datefield: str, order: str, search=None):
    p = {"limit": 1, "sort": f"{datefield}:{order}"}
    if search:
        p["search"] = search
    d = get(endpoint, p)
    return d["results"][0] if d else None


def year_range(datefield: str, year: int) -> str:
    return f"{datefield}:[{year}0101 TO {year}1231]"


profile: dict = {"snapshot_date": SNAPSHOT, "note": "counts via openFDA API; no API key; MAUDE updates weekly"}


def section(name):
    print(f"== {name} (calls so far: {N_CALLS})", flush=True)


# ---------------------------------------------------------------- 1. totals + earliest/latest
section("totals")
profile["totals"] = {
    "event": total("device/event"),
    "recall": total("device/recall"),
    "enforcement": total("device/enforcement"),
}

section("earliest/latest records")
profile["date_bounds"] = {}
for ep, datefield in [("device/event", "date_received"),
                      ("device/recall", "event_date_initiated"),
                      ("device/enforcement", "recall_initiation_date")]:
    lo = first_record(ep, datefield, "asc")
    hi = first_record(ep, datefield, "desc")
    profile["date_bounds"][ep] = {
        "field": datefield,
        "earliest": (lo or {}).get(datefield),
        "latest": (hi or {}).get(datefield),
    }

# ---------------------------------------------------------------- 2. per-year volumes
section("per-year volumes: event")
ev_years = {}
for y in range(1991, 2027):
    ev_years[y] = total("device/event", year_range("date_received", y))
profile["event_per_year"] = ev_years

section("per-year volumes: recall")
rc_years = {}
for y in range(2000, 2027):
    rc_years[y] = total("device/recall", year_range("event_date_initiated", y))
profile["recall_per_year"] = rc_years

section("per-year volumes: enforcement")
en_years = {}
for y in range(2004, 2027):
    en_years[y] = total("device/enforcement", year_range("recall_initiation_date", y))
profile["enforcement_per_year"] = en_years

# ---------------------------------------------------------------- 3. subgroup structure
section("subgroups")
profile["event_event_type"] = count("device/event", "event_type.exact")
profile["event_source_type"] = count("device/event", "source_type.exact")
profile["event_reporter_occupation"] = count("device/event", "reporter_occupation_code.exact", limit=40)
profile["event_top_product_codes"] = count("device/event", "device.device_report_product_code.exact", limit=1000)
profile["event_top_specialty"] = count("device/event", "device.openfda.medical_specialty_description.exact", limit=60)
profile["event_top_device_names"] = count("device/event", "device.openfda.device_name.exact", limit=50)

profile["recall_top_product_codes"] = count("device/recall", "product_code.exact", limit=1000)
profile["recall_root_causes"] = count("device/recall", "root_cause_description.exact", limit=60)
profile["recall_status"] = count("device/recall", "recall_status.exact")

profile["enforcement_classification"] = count("device/enforcement", "classification.exact")
profile["enforcement_voluntary"] = count("device/enforcement", "voluntary_mandated.exact", limit=20)
profile["enforcement_notification"] = count("device/enforcement", "initial_firm_notification.exact", limit=20)
profile["enforcement_status"] = count("device/enforcement", "status.exact")

# event_type drift over time
section("event_type drift")
drift = {}
for y in [2000, 2005, 2010, 2015, 2018, 2021, 2024]:
    drift[y] = count("device/event", "event_type.exact", search=year_range("date_received", y))
profile["event_type_by_year"] = drift

# classification per initiation year (enforcement)
section("classification drift")
cls_drift = {}
for y in [2006, 2010, 2014, 2018, 2022, 2025]:
    cls_drift[y] = count("device/enforcement", "classification.exact",
                         search=year_range("recall_initiation_date", y))
profile["enforcement_classification_by_year"] = cls_drift

# infusion-pump scope (thesis subgroup)
section("infusion scope")
INFUSION_CODES = ["FRN", "QFG", "OYC", "LZG", "LKK", "MEA", "MEB", "LZH", "QJY", "MRH", "LDR", "OPP", "FIH", "LZF"]
inf = {}
for code in INFUSION_CODES:
    inf[code] = {
        "event_total": total("device/event", f"device.device_report_product_code:{code}"),
        "recall_total": total("device/recall", f"product_code:{code}"),
    }
profile["infusion_scope"] = inf

# ---------------------------------------------------------------- 4. field fill rates
section("fill rates: event overall + per year")
EVENT_FIELDS = [
    "event_type", "date_of_event", "source_type", "reporter_occupation_code",
    "product_problems", "summary_report_flag", "health_professional",
    "remedial_action", "number_devices_in_event", "adverse_event_flag",
    "device.brand_name", "device.generic_name", "device.model_number",
    "device.lot_number", "device.udi_di", "device.device_report_product_code",
    "device.manufacturer_d_name", "device.openfda.regulation_number",
    "mdr_text.text",
]
FILL_YEARS = [1995, 2000, 2005, 2010, 2015, 2018, 2021, 2024, 2026]
fill_ev = {"_overall": {}}
for f in EVENT_FIELDS:
    fill_ev["_overall"][f] = total("device/event", f"_exists_:{f}")
for y in FILL_YEARS:
    fill_ev[y] = {}
    yr = year_range("date_received", y)
    for f in EVENT_FIELDS:
        fill_ev[y][f] = total("device/event", f"_exists_:{f} AND {yr}")
profile["event_fill"] = fill_ev
profile["event_fill_years_meta"] = {"years": FILL_YEARS, "denominators": {y: ev_years.get(y) for y in FILL_YEARS}}

section("fill rates: recall")
RECALL_FIELDS = [
    "product_code", "product_description", "reason_for_recall",
    "root_cause_description", "recalling_firm", "code_info",
    "event_date_initiated", "event_date_terminated", "event_date_posted",
    "product_quantity", "distribution_pattern", "action",
    "openfda.k_number", "openfda.device_class", "firm_fda_number",
]
RC_FILL_YEARS = [2005, 2010, 2015, 2018, 2021, 2024]
fill_rc = {"_overall": {}}
for f in RECALL_FIELDS:
    fill_rc["_overall"][f] = total("device/recall", f"_exists_:{f}")
for y in RC_FILL_YEARS:
    fill_rc[y] = {}
    yr = year_range("event_date_initiated", y)
    for f in RECALL_FIELDS:
        fill_rc[y][f] = total("device/recall", f"_exists_:{f} AND {yr}")
profile["recall_fill"] = fill_rc
profile["recall_fill_years_meta"] = {"years": RC_FILL_YEARS, "denominators": {y: rc_years.get(y) for y in RC_FILL_YEARS}}

section("fill rates: enforcement (overall only)")
ENF_FIELDS = [
    "classification", "recall_number", "reason_for_recall", "product_description",
    "recall_initiation_date", "center_classification_date", "report_date",
    "code_info", "product_quantity", "distribution_pattern",
    "voluntary_mandated", "initial_firm_notification", "event_id",
]
fill_en = {}
for f in ENF_FIELDS:
    fill_en[f] = total("device/enforcement", f"_exists_:{f}")
profile["enforcement_fill"] = fill_en

# ---------------------------------------------------------------- 5. sample records (field inventory)
section("sample records")
samples = {}
samples["event_1996"] = first_record("device/event", "date_received", "asc", year_range("date_received", 1996))
samples["event_2010"] = first_record("device/event", "date_received", "asc", year_range("date_received", 2010))
samples["event_2025"] = first_record("device/event", "date_received", "asc", year_range("date_received", 2025))
samples["recall_2012"] = first_record("device/recall", "event_date_initiated", "asc", year_range("event_date_initiated", 2012))
samples["recall_2024"] = first_record("device/recall", "event_date_initiated", "asc", year_range("event_date_initiated", 2024))
samples["enforcement_2024"] = first_record("device/enforcement", "recall_initiation_date", "asc", year_range("recall_initiation_date", 2024))
profile["samples"] = samples

profile["api_calls_used"] = N_CALLS
OUT_FILE.write_text(json.dumps(profile, indent=1))
print(f"DONE: {N_CALLS} API calls -> {OUT_FILE}", flush=True)
