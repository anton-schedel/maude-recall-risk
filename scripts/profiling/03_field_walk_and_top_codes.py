#!/usr/bin/env python3
"""Deep-dive additions to the data profile:

a) udi_di fill per year 2014-2026 (value-level, n<=200/yr)
b) complete field overview: every field path occurring in sampled records,
   with non-empty share, for device/event, device/recall, device/enforcement
c) top-5 product codes by MAUDE reports and by recalls, names resolved via
   device/classification, with the complementary count for each

Output: data/profile/field_overview_<date>.json  (~70 API calls)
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
OUT_FILE = OUT_DIR / f"field_overview_{SNAPSHOT}.json"
SLEEP = 1.6
N_CALLS = 0


def api(ep, **params):
    global N_CALLS
    url = f"{BASE}/{ep}.json?" + urllib.parse.urlencode(params)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                d = json.load(r)
            N_CALLS += 1
            time.sleep(SLEEP)
            return d
        except urllib.error.HTTPError as e:
            N_CALLS += 1
            if e.code == 404:
                time.sleep(SLEEP)
                return None
            print(f"  HTTP {e.code} {ep} try{attempt}", flush=True)
            time.sleep(30 if e.code in (403, 429) else 5)
        except Exception as e:
            print(f"  {ep}: {e}", flush=True)
            time.sleep(5)
    return None


def recs(ep, search, skip=0, limit=100):
    d = api(ep, search=search, skip=skip, limit=limit)
    return d.get("results", []) if d else []


def nonempty(v):
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip() not in ("", "N/A", "NA", "UNK", "UNKNOWN", "*")
    if isinstance(v, (list, dict)):
        return len(v) > 0
    return True


def walk(obj, prefix, presence):
    """Record non-empty presence for every field path in one record."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                walk(v, path, presence)
            elif isinstance(v, list):
                if v and isinstance(v[0], dict):
                    walk(v[0], path + "[]", presence)  # first element only
                elif nonempty(v):
                    presence.add(path)
            elif nonempty(v):
                presence.add(path)


def field_shares(record_sets):
    counts, total = {}, 0
    for records in record_sets:
        for r in records:
            total += 1
            presence = set()
            walk(r, "", presence)
            for p in presence:
                counts[p] = counts.get(p, 0) + 1
    return {p: round(c / total, 3) for p, c in sorted(counts.items())}, total


out = {"snapshot_date": SNAPSHOT}

# ------------------------------------------------ a) UDI per year
print("== udi per year", flush=True)
udi = {}
for y in range(2014, 2027):
    sample = []
    for skip in (0, 5000):
        sample.extend(recs("device/event", f"date_received:[{y}0101 TO {y}1231]", skip))
    n = len(sample)
    if n:
        filled = sum(1 for r in sample if nonempty((r.get("device") or [{}])[0].get("udi_di")))
        pub = sum(1 for r in sample if nonempty((r.get("device") or [{}])[0].get("udi_public")))
        udi[y] = {"n": n, "udi_di": round(filled / n, 3), "udi_public": round(pub / n, 3)}
    print(f"  {y}: {udi.get(y)}", flush=True)
out["udi_by_year"] = udi

# ------------------------------------------------ b) full field overview
print("== full field walk: event", flush=True)
ev_sets = [recs("device/event", f"date_received:[{y}0101 TO {y}1231]", skip)
           for y in (2018, 2024) for skip in (0, 5000, 15000)]
out["event_fields"], out["event_fields_n"] = field_shares(ev_sets)

print("== full field walk: recall", flush=True)
rc_sets = [recs("device/recall", f"event_date_initiated:[{y}0101 TO {y}1231]", 0)
           for y in (2012, 2018, 2024)]
out["recall_fields"], out["recall_fields_n"] = field_shares(rc_sets)

print("== full field walk: enforcement", flush=True)
en_sets = [recs("device/enforcement", f"recall_initiation_date:[{y}0101 TO {y}1231]", 0)
           for y in (2013, 2018, 2024)]
out["enforcement_fields"], out["enforcement_fields_n"] = field_shares(en_sets)

# ------------------------------------------------ c) top product codes, both directions
print("== product code tops", flush=True)
d = api("device/event", count="device.device_report_product_code.exact", limit=15)
if not d:
    d = api("device/event", count="device.device_report_product_code", limit=15)
event_top = d["results"][:10] if d else []
out["event_top_codes_raw"] = event_top

prof = json.load(open(OUT_DIR / "profile_2026-08-30.json"))
recall_top = prof["recall_top_product_codes"][:10]
recall_count_by_code = {r["term"]: r["count"] for r in prof["recall_top_product_codes"]}

interesting = [r["term"] for r in event_top[:6]] + [r["term"] for r in recall_top[:6]]
seen, codes = set(), []
for c in interesting:
    if c not in seen:
        seen.add(c)
        codes.append(c)

code_info = {}
for c in codes:
    d = api("device/classification", search=f"product_code:{c}", limit=1)
    row = (d or {}).get("results", [{}])[0]
    ev_n = next((r["count"] for r in event_top if r["term"] == c), None)
    if ev_n is None:
        t = api("device/event", search=f"device.device_report_product_code:{c}", limit=1)
        ev_n = t["meta"]["results"]["total"] if t else 0
    rc_n = recall_count_by_code.get(c)
    if rc_n is None:
        t = api("device/recall", search=f"product_code:{c}", limit=1)
        rc_n = t["meta"]["results"]["total"] if t else 0
    code_info[c] = {
        "device_name": row.get("device_name"),
        "specialty": row.get("medical_specialty_description"),
        "device_class": row.get("device_class"),
        "regulation": row.get("regulation_number"),
        "event_reports": ev_n,
        "recalls": rc_n,
    }
    print(f"  {c}: {code_info[c]}", flush=True)
out["code_table"] = code_info

OUT_FILE.write_text(json.dumps(out, indent=1))
print(f"DONE: {N_CALLS} calls -> {OUT_FILE}", flush=True)
