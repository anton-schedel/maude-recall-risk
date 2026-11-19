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
import json
import os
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
API_KEY = os.environ.get("FDA_API_KEY")

BASE = "https://api.fda.gov"
OUT = ROOT / "data" / "profile" / f"deep_checks_{datetime.date.today().isoformat()}.json"
SLEEP = 0.3  # keyed tier: 240/min
N_CALLS = 0


def api(ep, **params):
    global N_CALLS
    params["api_key"] = API_KEY
    url = f"{BASE}/{ep}.json?" + urllib.parse.urlencode(params)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                d = json.load(r)
            N_CALLS += 1
            time.sleep(SLEEP)
            return d
        except urllib.error.HTTPError as e:
            N_CALLS += 1
            if e.code == 404:
                time.sleep(SLEEP)
                return None
            time.sleep(30 if e.code in (403, 429) else 5)
        except Exception:
            time.sleep(5)
    return None


def recs(ep, search, skip=0, limit=1000):
    d = api(ep, search=search, skip=skip, limit=limit)
    return d.get("results", []) if d else []


def total(ep, search):
    d = api(ep, search=search, limit=1)
    return d["meta"]["results"]["total"] if d else 0


def nonempty(v):
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip() not in ("", "N/A", "NA", "UNK", "UNKNOWN", "*")
    if isinstance(v, (list, dict)):
        return len(v) > 0
    return True


out = {"snapshot_date": datetime.date.today().isoformat()}

# -------------------------------------------------- a) identity fill, n=2000/yr
print("== a) identity fields per year (n=2000)", flush=True)
ident = {}
for y in range(2016, 2027):
    sample = []
    for skip in (0, 7000):
        sample.extend(recs("device/event", f"date_received:[{y}0101 TO {y}1231]", skip))
    n = len(sample)
    if not n:
        continue
    devs = [(r.get("device") or [{}])[0] for r in sample]
    ident[y] = {
        "n": n,
        "udi_di": round(sum(nonempty(d.get("udi_di")) for d in devs) / n, 3),
        "model_number": round(sum(nonempty(d.get("model_number")) for d in devs) / n, 3),
        "catalog_number": round(sum(nonempty(d.get("catalog_number")) for d in devs) / n, 3),
        "lot_number": round(sum(nonempty(d.get("lot_number")) for d in devs) / n, 3),
        "pma_pmn_number": round(sum(nonempty(r.get("pma_pmn_number")) for r in sample) / n, 3),
        "summary_flag_Y": round(sum(r.get("summary_report_flag") == "Y" for r in sample) / n, 3),
    }
    print(f"  {y}: {ident[y]}", flush=True)
out["identity_by_year"] = ident

# -------------------------------------------------- b) K-number join on anchors
print("== b) K-number join validation", flush=True)
ANCHORS = ["Z-1667-2025", "Z-1609-2024", "Z-0427-2026", "Z-2334-2025",
           "Z-0120-2021", "Z-0610-2020", "Z-1285-2024", "Z-0094-2024",
           "Z-0002-2025", "Z-0154-2023"]
kcheck = {}
for rn in ANCHORS:
    rec = recs("device/recall", f'product_res_number.exact:"{rn}"', limit=1) or \
          recs("device/recall", f'product_res_number:"{rn}"', limit=1)
    if not rec:
        kcheck[rn] = {"error": "recall not found"}
        continue
    r = rec[0]
    ks = r.get("k_numbers") or []
    ok = (r.get("openfda") or {}).get("k_number") or []
    if isinstance(ok, str):
        ok = [ok]
    init = (r.get("event_date_initiated") or "").replace("-", "")[:8]
    entry = {
        "firm": r.get("recalling_firm"),
        "code": r.get("product_code"),
        "initiated": r.get("event_date_initiated"),
        "k_numbers": ks[:5],
        "openfda_k": ok[:5],
        "per_k": {},
    }
    for k in (ks or ok)[:3]:
        tot = total("device/event", f'pma_pmn_number:"{k}"')
        pre = 0
        if init and tot:
            y0 = str(int(init[:4]) - 2) + init[4:8]
            pre = total("device/event", f'pma_pmn_number:"{k}" AND date_received:[{y0} TO {init}]')
        firms = []
        if tot:
            sample = recs("device/event", f'pma_pmn_number:"{k}"', limit=20)
            firms = list(Counter((s.get("device") or [{}])[0].get("manufacturer_d_name", "?")
                                 for s in sample).most_common(2))
        entry["per_k"][k] = {"maude_total": tot, "maude_24mo_pre": pre, "top_firms": firms}
        print(f"  {rn} {k}: total {tot}, 24mo-pre {pre}, firms {firms}", flush=True)
    kcheck[rn] = entry
out["k_join"] = kcheck

# how many infusion reports carry any pma_pmn_number (per key codes)
for code in ("FRN", "QFG", "MEA"):
    sample = recs("device/event", f"device.device_report_product_code:{code} AND date_received:[20200101 TO 20261231]", limit=1000)
    if sample:
        share = sum(nonempty(r.get("pma_pmn_number")) for r in sample) / len(sample)
        vals = Counter(r.get("pma_pmn_number") for r in sample if nonempty(r.get("pma_pmn_number")))
        out.setdefault("pma_fill_by_code", {})[code] = {
            "n": len(sample), "share": round(share, 3), "top_values": vals.most_common(5)}
        print(f"  {code}: pma_pmn fill {share:.0%}, top {vals.most_common(3)}", flush=True)

# -------------------------------------------------- c) new fields
print("== c) new-field distributions", flush=True)
d = api("device/event", count="patient.sequence_number_outcome.exact", limit=30)
out["patient_outcomes"] = d["results"] if d else []
d = api("device/event", count="product_problems.exact", limit=25,
        search="device.device_report_product_code:FRN")
out["frn_product_problems"] = d["results"] if d else []
d = api("device/event", count="type_of_report.exact", limit=15)
out["type_of_report"] = d["results"] if d else []

summ = {}
for y in range(2019, 2027):
    yr = f"date_received:[{y}0101 TO {y}1231]"
    n_sum = total("device/event", f'summary_report_flag:"Y" AND {yr}')
    summ[y] = n_sum
    print(f"  summary reports {y}: {n_sum:,}", flush=True)
out["summary_reports_per_year"] = summ
# noe_summarized: how many events does one summary report represent?
sample = recs("device/event", 'summary_report_flag:"Y" AND date_received:[20240101 TO 20241231]', limit=500)
noe = [int(r["noe_summarized"]) for r in sample
       if str(r.get("noe_summarized", "")).isdigit() and int(r["noe_summarized"]) > 0]
noe.sort()
if noe:
    out["noe_summarized_2024"] = {
        "n": len(noe), "median": noe[len(noe) // 2],
        "p90": noe[int(len(noe) * .9)], "max": noe[-1], "sum": sum(noe)}
    print(f"  noe_summarized 2024: {out['noe_summarized_2024']}", flush=True)

# -------------------------------------------------- d) reporting lag
print("== d) reporting lag", flush=True)
sample = []
for skip in (0, 20000, 40000):
    sample.extend(recs("device/event", "date_received:[20240101 TO 20241231]", skip))
lags = []
for r in sample:
    de, dr = r.get("date_of_event"), r.get("date_received")
    if de and dr and len(de) == 8 and len(dr) == 8:
        try:
            d0 = datetime.date(int(de[:4]), int(de[4:6]), int(de[6:8]))
            d1 = datetime.date(int(dr[:4]), int(dr[4:6]), int(dr[6:8]))
            lag = (d1 - d0).days
            if 0 <= lag <= 3650:
                lags.append(lag)
        except ValueError:
            pass
lags.sort()
if lags:
    out["reporting_lag_days_2024"] = {
        "n": len(lags), "median": lags[len(lags) // 2],
        "p75": lags[int(len(lags) * .75)], "p90": lags[int(len(lags) * .9)],
        "share_gt_180d": round(sum(l > 180 for l in lags) / len(lags), 3)}
    print(f"  lag 2024: {out['reporting_lag_days_2024']}", flush=True)

out["api_calls"] = N_CALLS
OUT.write_text(json.dumps(out, indent=1))
print(f"DONE {N_CALLS} calls -> {OUT}", flush=True)
