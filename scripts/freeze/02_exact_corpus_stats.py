#!/usr/bin/env python3
"""Exact corpus statistics from the frozen event_all view (no sampling).

Replaces the sample-based estimates from scripts/profiling/02+04+06 with
exact numbers over all 22.7M records (2013q1-2026q2), per year of
date_received:
  - field fill (non-empty values): udi_di, model/catalog/lot, pma_pmn_number,
    brand/generic/manufacturer/product_code, date_of_event, product_problems
  - event_type distribution, Followup-tag share, summary_report_flag=Y count,
    noe_summarized sum + max
  - reporting lag (date_of_event -> date_received): exact percentiles via
    day-histogram
  - narrative: presence, length percentiles, redaction-marker share,
    within-quarter exact-duplicate share (dup = identical Description text
    appearing >=2x in the same quarterly partition)
  - in-scope infusion count (verify against freeze manifest)
Global: total records, unique mdr_report_key across ALL partitions
(double-counting check).

Output: data/freeze/2026-08-31/exact_corpus_stats.json  (~20-40 min)
"""
import gzip
import json
import pathlib
from collections import Counter, defaultdict
from datetime import date

BASE = pathlib.Path(__file__).resolve().parents[2] / "data" / "freeze" / "2026-08-31"
FILES = sorted((BASE / "filtered" / "event_all").glob("*.jsonl.gz"))
OUT = BASE / "exact_corpus_stats.json"

CODES = {"FRN", "QFG", "OYC", "LZG", "LKK", "MEA", "MEB", "LZH",
         "QJY", "MRH", "LDR", "OPP", "FIH", "LZF"}
EMPTY = {"", "N/A", "NA", "UNK", "UNKNOWN", "*"}


def nonempty(v):
    return v is not None and str(v).strip() not in EMPTY


def to_date(s):
    if s and len(s) == 8 and s.isdigit():
        try:
            return date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        except ValueError:
            return None
    return None


FIELDS = ["udi_di", "model_number", "catalog_number", "lot_number",
          "brand_name", "generic_name", "manufacturer_d_name",
          "device_report_product_code"]

Y = lambda: {"n": 0, "fill": Counter(), "event_type": Counter(),
             "followup": 0, "summary_Y": 0, "noe_sum": 0, "noe_max": 0,
             "pma_pmn": 0, "date_of_event": 0, "product_problems": 0,
             "lag_hist": Counter(), "lag_bad": 0,
             "narr_n": 0, "narr_len_hist": Counter(), "redacted": 0,
             "dup_rows": 0, "in_scope": 0}
years = defaultdict(Y)
mdr_keys = set()
total = key_missing = 0

for fi, path in enumerate(FILES):
    quarter_texts = Counter()
    rows_this_file = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            total += 1
            dr = rec.get("date_received") or ""
            y = years[dr[:4] if len(dr) >= 4 else "?"]
            y["n"] += 1

            k = rec.get("mdr_report_key")
            if k:
                try:
                    mdr_keys.add(int(k))
                except ValueError:
                    mdr_keys.add(hash(k))
            else:
                key_missing += 1

            dev = (rec.get("device") or [{}])[0]
            for f in FIELDS:
                if nonempty(dev.get(f)):
                    y["fill"][f] += 1
            if nonempty(rec.get("pma_pmn_number")):
                y["pma_pmn"] += 1
            if nonempty(rec.get("date_of_event")):
                y["date_of_event"] += 1
            if nonempty(rec.get("product_problems")):
                y["product_problems"] += 1
            y["event_type"][rec.get("event_type") or ""] += 1
            if "Followup" in (rec.get("type_of_report") or []):
                y["followup"] += 1
            if rec.get("summary_report_flag") == "Y":
                y["summary_Y"] += 1
                noe = str(rec.get("noe_summarized", ""))
                if noe.isdigit():
                    y["noe_sum"] += int(noe)
                    y["noe_max"] = max(y["noe_max"], int(noe))
            if any((d.get("device_report_product_code") or "").strip().upper() in CODES
                   for d in rec.get("device") or []):
                y["in_scope"] += 1

            d0, d1 = to_date(rec.get("date_of_event")), to_date(dr)
            if d0 and d1:
                lag = (d1 - d0).days
                if 0 <= lag <= 3650:
                    y["lag_hist"][lag] += 1
                else:
                    y["lag_bad"] += 1

            for t in rec.get("mdr_text") or []:
                if t.get("text_type_code") == "Description of Event or Problem" \
                        and nonempty(t.get("text")):
                    txt = t["text"].strip().upper()
                    y["narr_n"] += 1
                    y["narr_len_hist"][min(len(txt) // 50, 100)] += 1
                    if "(B)(4)" in txt or "(B)(6)" in txt:
                        y["redacted"] += 1
                    h = hash(txt)
                    quarter_texts[h] += 1
                    rows_this_file.append((dr[:4], h))
                    break

    for yy, h in rows_this_file:
        if quarter_texts[h] >= 2:
            years[yy]["dup_rows"] += 1
    if fi % 20 == 0:
        print(f"[{fi+1}/{len(FILES)}] {path.name} total={total:,}", flush=True)

def pctl(hist, q):
    tot = sum(hist.values())
    if not tot:
        return None
    acc = 0
    for k in sorted(hist):
        acc += hist[k]
        if acc >= q * tot:
            return k
    return max(hist)

out = {"files": len(FILES), "total_records": total,
       "unique_mdr_report_key": len(mdr_keys), "key_missing": key_missing,
       "per_year": {}}
for yy in sorted(years):
    y = years[yy]
    n = y["n"] or 1
    out["per_year"][yy] = {
        "n": y["n"],
        "fill_pct": {f: round(100 * y["fill"][f] / n, 2) for f in FIELDS},
        "pma_pmn_pct": round(100 * y["pma_pmn"] / n, 2),
        "date_of_event_pct": round(100 * y["date_of_event"] / n, 2),
        "product_problems_pct": round(100 * y["product_problems"] / n, 2),
        "event_type": dict(y["event_type"].most_common(6)),
        "followup_pct": round(100 * y["followup"] / n, 2),
        "summary_Y": y["summary_Y"], "noe_sum": y["noe_sum"], "noe_max": y["noe_max"],
        "in_scope": y["in_scope"],
        "lag_median_d": pctl(y["lag_hist"], .5), "lag_p90_d": pctl(y["lag_hist"], .9),
        "lag_n": sum(y["lag_hist"].values()),
        "narrative_share_pct": round(100 * y["narr_n"] / n, 2),
        "narr_median_chars": (pctl(y["narr_len_hist"], .5) or 0) * 50 + 25,
        "narr_p90_chars": (pctl(y["narr_len_hist"], .9) or 0) * 50 + 25,
        "redacted_pct_of_narr": round(100 * y["redacted"] / max(1, y["narr_n"]), 2),
        "dup_in_quarter_pct_of_narr": round(100 * y["dup_rows"] / max(1, y["narr_n"]), 2),
    }
OUT.write_text(json.dumps(out, indent=1))
print(f"DONE total={total:,} unique_keys={len(mdr_keys):,} -> {OUT}", flush=True)
