#!/usr/bin/env python3
"""Phase B of the semantic step: fetch narratives for all pooled reports (from
03_pool_members.py) plus the June hand-graded pairs (by report_number) from the
frozen corpus in one streaming pass.

Output: data/linking/semantic/narratives.csv.gz
  mdr_report_key, report_number, date_received, product_code, brand, mfr,
  event_type, narrative ("Description of Event or Problem", else first text)
Run: .venv/bin/python scripts/linking/04_fetch_pool_narratives.py   (~20 min)
"""
import csv
import gzip
import json
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEM = ROOT / "data" / "linking" / "semantic"
SRC = sorted((ROOT / "data" / "freeze" / "2026-08-31" / "filtered" / "event_all").glob("*.jsonl.gz"))

# default: the sampled pools (03, EVENTS=sample). KEYS=<csv/parquet with mdr_report_key> OUT=<path>
# fetches narratives for any other key set (e.g. the first-recall T1 candidates for the judge).
import os  # noqa: E402
if os.environ.get("KEYS"):
    kp = pathlib.Path(os.environ["KEYS"])
    kdf = pd.read_parquet(kp) if kp.suffix == ".parquet" else pd.read_csv(kp, dtype=str)
    keys = set(kdf.mdr_report_key.astype(str))
    report_numbers = set()
    OUT_PATH = pathlib.Path(os.environ.get("OUT", SEM / "narratives_custom.csv.gz"))
else:
    keys = set(pd.read_csv(SEM / "pool_members.csv.gz", dtype=str).mdr_report_key)
    report_numbers = set(json.load(open(SEM / "graded_report_numbers.json")))
    OUT_PATH = SEM / "narratives.csv.gz"
print(f"fetching {len(keys):,} report keys + {len(report_numbers)} graded report numbers -> {OUT_PATH}", flush=True)

out = gzip.open(OUT_PATH, "wt", encoding="utf-8", newline="")
w = csv.writer(out)
w.writerow(["mdr_report_key", "report_number", "date_received", "product_code", "brand", "mfr", "event_type", "narrative"])
found = 0
for i, path in enumerate(SRC):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            k = rec.get("mdr_report_key", "")
            rn = rec.get("report_number", "")
            if k not in keys and rn not in report_numbers:
                continue
            texts = rec.get("mdr_text") or []
            narr = next((t.get("text", "") for t in texts if t.get("text_type_code") == "Description of Event or Problem" and t.get("text")), "")
            if not narr and texts:
                narr = texts[0].get("text", "")
            d = (rec.get("device") or [{}])[0]
            w.writerow([k, rn, rec.get("date_received", ""), d.get("device_report_product_code", ""),
                        (d.get("brand_name") or "")[:80], (d.get("manufacturer_d_name") or "")[:80],
                        rec.get("event_type", ""), (narr or "").replace("\n", " ")[:4000]])
            found += 1
    if i % 40 == 0:
        print(f"  [{i+1}/{len(SRC)}] found {found:,}", flush=True)
out.close()
print(f"DONE: {found:,} narratives -> {OUT_PATH}", flush=True)
