#!/usr/bin/env python3
"""Systematic value sweep: top values + bucket count for EVERY searchable
field in device/event, device/recall, device/enforcement (no judgment calls).

Skips only free-text/date/id fields where a value histogram is meaningless.
Output: data/profile/field_values_<date>.json
"""
import json
import os
import time
import datetime
import pathlib
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
for line in (ROOT / ".env").read_text().splitlines():
    if "=" in line and not line.strip().startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"'))
API_KEY = os.environ["FDA_API_KEY"]

BASE = "https://api.fda.gov"
OUT = ROOT / "data" / "profile" / f"field_values_{datetime.date.today().isoformat()}.json"
SLEEP = 0.35
N = 0

SKIP_SUBSTR = ("date", "text", "address", "zip", "postal", "phone", "contact",
               "_key", "report_number", "number_devices", "sequence_number",
               "udi_", "lot_number", "model_number", "catalog_number", "city",
               "product_description", "reason_for_recall", "code_info",
               "product_quantity", "distribution_pattern", "recalling_firm",
               "manufacturer_d_name", "manufacturer_g1_name", "brand_name",
               "generic_name", "device_name", "firm_fei", "fei_number", "cfres",
               "res_event", "product_res", "recall_number", "event_id",
               "registration_number", "k_number", "pma_number", "device_age")


def sweep(ep, fields):
    global N
    res = {}
    for f in sorted(fields):
        if any(s in f.lower() for s in SKIP_SUBSTR):
            continue
        base = f.replace("[]", "")
        got = None
        for variant in (base + ".exact", base):
            url = f"{BASE}/{ep}.json?" + urllib.parse.urlencode(
                {"count": variant, "limit": 1000, "api_key": API_KEY})
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    got = json.load(r).get("results")
                N += 1
                time.sleep(SLEEP)
                if got:
                    break
            except urllib.error.HTTPError:
                N += 1
                time.sleep(SLEEP)
            except Exception:
                time.sleep(3)
        if got:
            res[base] = {"n_buckets": len(got),
                         "top": [(g["term"], g["count"]) for g in got[:6]]}
            print(f"  {ep} {base}: {len(got)} buckets, top {got[0]['term'][:40]!r}", flush=True)
        else:
            res[base] = {"n_buckets": 0, "top": [], "note": "not countable"}
    return res


ov = json.load(open(ROOT / "data" / "profile" / "field_overview_2026-08-30.json"))
out = {"snapshot_date": datetime.date.today().isoformat()}
out["event"] = sweep("device/event", ov["event_fields"].keys())
out["recall"] = sweep("device/recall", ov["recall_fields"].keys())
out["enforcement"] = sweep("device/enforcement", ov["enforcement_fields"].keys())
out["api_calls"] = N
OUT.write_text(json.dumps(out, indent=1))
print(f"DONE {N} calls -> {OUT}", flush=True)
