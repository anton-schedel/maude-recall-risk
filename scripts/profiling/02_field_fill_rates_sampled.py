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
import json
import time
import datetime
import pathlib
import urllib.parse
import urllib.request

BASE = "https://api.fda.gov"
OUT_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "profile"
SNAPSHOT = datetime.date.today().isoformat()
OUT_FILE = OUT_DIR / f"fill_sampled_{SNAPSHOT}.json"
SLEEP = 1.6

def fetch(ep, search, skip, limit=100):
    url = f"{BASE}/{ep}.json?" + urllib.parse.urlencode(
        {"search": search, "skip": skip, "limit": limit})
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            d = json.load(r)
        time.sleep(SLEEP)
        return d.get("results", [])
    except Exception as e:
        print(f"  {ep} skip={skip}: {e}", flush=True)
        time.sleep(SLEEP)
        return []

def nonempty(v):
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip() not in ("", "N/A", "NA", "UNK", "UNKNOWN", "*")
    if isinstance(v, (list, dict)):
        return len(v) > 0
    return True

def profile_event_year(year, volume):
    recs = []
    for skip in [0, min(5000, max(0, volume - 200)), min(15000, max(0, volume - 100))]:
        recs.extend(fetch("device/event", f"date_received:[{year}0101 TO {year}1231]", skip))
    seen = {r.get("mdr_report_key") for r in recs}
    stats = {"n": len(recs), "n_unique": len(seen)}
    if not recs:
        return stats

    def share(fn):
        return round(sum(1 for r in recs if fn(r)) / len(recs), 3)

    dev = lambda r: (r.get("device") or [{}])[0]
    stats["fields"] = {
        "event_type": share(lambda r: nonempty(r.get("event_type"))),
        "date_of_event": share(lambda r: nonempty(r.get("date_of_event"))),
        "product_problems": share(lambda r: nonempty(r.get("product_problems"))),
        "summary_report_flag_Y": share(lambda r: r.get("summary_report_flag") == "Y"),
        "device.brand_name": share(lambda r: nonempty(dev(r).get("brand_name"))),
        "device.generic_name": share(lambda r: nonempty(dev(r).get("generic_name"))),
        "device.model_number": share(lambda r: nonempty(dev(r).get("model_number"))),
        "device.catalog_number": share(lambda r: nonempty(dev(r).get("catalog_number"))),
        "device.lot_number": share(lambda r: nonempty(dev(r).get("lot_number"))),
        "device.udi_di": share(lambda r: nonempty(dev(r).get("udi_di"))),
        "device.product_code": share(lambda r: nonempty(dev(r).get("device_report_product_code"))),
        "device.manufacturer_d_name": share(lambda r: nonempty(dev(r).get("manufacturer_d_name"))),
        "device.openfda": share(lambda r: nonempty(dev(r).get("openfda"))),
        "mdr_text_any": share(lambda r: nonempty(r.get("mdr_text"))),
        "patient_any": share(lambda r: nonempty(r.get("patient"))),
    }
    lens = []
    for r in recs:
        for t in (r.get("mdr_text") or []):
            if t.get("text_type_code") == "Description of Event or Problem" and nonempty(t.get("text")):
                lens.append(len(t["text"]))
                break
    lens.sort()
    stats["narrative"] = {
        "share_with_description": round(len(lens) / len(recs), 3),
        "median_chars": lens[len(lens) // 2] if lens else 0,
        "p90_chars": lens[int(len(lens) * 0.9)] if lens else 0,
    }
    return stats

def main():
    prof = json.load(open(OUT_DIR / f"profile_{SNAPSHOT}.json"))
    volumes = {int(k): v for k, v in prof["event_per_year"].items()}
    out = {"snapshot_date": SNAPSHOT, "event_by_year": {}}
    for y in [1995, 2000, 2005, 2010, 2015, 2018, 2021, 2024]:
        print(f"== event {y}", flush=True)
        out["event_by_year"][y] = profile_event_year(y, volumes.get(y, 0))

    # enforcement spot-check: empty-string shares
    print("== enforcement", flush=True)
    recs = []
    for y, skip in [(2013, 0), (2018, 0), (2024, 0)]:
        recs.extend(fetch("device/enforcement",
                          f"recall_initiation_date:[{y}0101 TO {y}1231]", skip))
    if recs:
        keys = ["classification", "reason_for_recall", "product_description", "code_info",
                "product_quantity", "distribution_pattern", "initial_firm_notification",
                "recalling_firm", "event_id", "more_code_info"]
        out["enforcement_nonempty"] = {
            k: round(sum(1 for r in recs if nonempty(r.get(k))) / len(recs), 3) for k in keys}
        out["enforcement_n"] = len(recs)

    OUT_FILE.write_text(json.dumps(out, indent=1))
    print(f"DONE -> {OUT_FILE}", flush=True)

if __name__ == "__main__":
    main()
