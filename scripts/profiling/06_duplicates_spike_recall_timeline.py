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
import json
import os
import re
import time
import datetime
import pathlib
import urllib.parse
import urllib.request
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[2]
for line in (ROOT / ".env").read_text().splitlines():
    if "=" in line and not line.strip().startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"'))
API_KEY = os.environ["FDA_API_KEY"]
BASE = "https://api.fda.gov"
OUT = ROOT / "data" / "profile" / f"last_checks_{datetime.date.today().isoformat()}.json"
SLEEP = 0.35


def api(ep, **params):
    params["api_key"] = API_KEY
    url = f"{BASE}/{ep}.json?" + urllib.parse.urlencode(params)
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                d = json.load(r)
            time.sleep(SLEEP)
            return d
        except urllib.error.HTTPError as e:
            time.sleep(SLEEP if e.code == 404 else 20)
            if e.code == 404:
                return None
        except Exception:
            time.sleep(3)
    return None


out = {"snapshot_date": datetime.date.today().isoformat()}

# a+b) duplicate factor + narrative quality, 2024 sample
print("== a/b) dedup + narrative quality", flush=True)
sample = []
for skip in (0, 8000, 16000):
    d = api("device/event", search="date_received:[20240101 TO 20241231]", skip=skip, limit=1000)
    if d:
        sample.extend(d["results"])
keys = [r.get("mdr_report_key") for r in sample]
rnums = [r.get("report_number") for r in sample]
texts = []
for r in sample:
    for t in (r.get("mdr_text") or []):
        if t.get("text_type_code") == "Description of Event or Problem" and t.get("text"):
            texts.append(t["text"].strip().upper())
            break
tc = Counter(texts)
dupes = sum(c for _, c in tc.items() if c > 1)
redacted = sum(1 for t in texts if "(B)(4)" in t or "(B)(6)" in t)
followup = sum(1 for r in sample if "Followup" in (r.get("type_of_report") or []))
out["dedup_2024"] = {
    "n": len(sample),
    "unique_mdr_report_key": len(set(keys)),
    "unique_report_number": len(set(rnums)),
    "followup_tagged": followup,
    "narratives": len(texts),
    "exact_duplicate_narrative_rows": dupes,
    "top_duplicate_narrative": tc.most_common(1)[0] if tc else None,
    "redaction_marker_share": round(redacted / max(1, len(texts)), 3),
}
print(f"  {out['dedup_2024']}", flush=True)

# c) mdr_text type distribution
d = api("device/event", count="mdr_text.text_type_code.exact", limit=10)
out["mdr_text_types"] = d["results"] if d else []

# d) 2022 spike: top codes 2021 vs 2022
print("== d) 2022 spike attribution", flush=True)
tops = {}
for y in (2021, 2022):
    d = api("device/event", count="device.device_report_product_code.exact",
            search=f"date_received:[{y}0101 TO {y}1231]", limit=15)
    tops[y] = d["results"] if d else []
out["top_codes_2021_2022"] = tops
c21 = {r["term"]: r["count"] for r in tops[2021]}
for r in tops[2022][:8]:
    delta = r["count"] - c21.get(r["term"], 0)
    print(f"  2022 {r['term']}: {r['count']:,} ({'+' if delta>=0 else ''}{delta:,} vs 2021)", flush=True)

# e) infusion recall rows per year
print("== e) infusion recall rows per year", flush=True)
CODES = "(FRN QFG OYC LZG LKK MEA MEB LZH LDR OPP LZF)"
inf = {}
for y in range(2014, 2027):
    d = api("device/recall", search=f"product_code:{CODES} AND event_date_initiated:[{y}0101 TO {y}1231]", limit=1)
    inf[y] = d["meta"]["results"]["total"] if d else 0
print(f"  {inf}", flush=True)
out["infusion_recall_rows_per_year"] = inf

OUT.write_text(json.dumps(out, indent=1))
print(f"DONE -> {OUT}", flush=True)
