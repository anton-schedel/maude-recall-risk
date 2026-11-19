#!/usr/bin/env python3
"""Report-integrity index: can a report received BEFORE a recall carry knowledge of the
recall (follow-up overwrites), and which reports are recall-response reports?

One streaming pass over the frozen corpus -> per-partition shards with, per report:
  mdr_report_key, date_received, date_added, date_changed, date_report, date_of_event,
  report_source_code, event_type, summary_report_flag,
  n_suppl_fda   number of supplemental (follow-up) submissions FDA received
  followup      1 if type_of_report contains 'Followup'
  remedial_recall   1 if remedial_action contains 'Recall'
  removal_correction_number   the recall / correction number the manufacturer filled in (raw)
  desc_recall / desc_recall_broad   recall language in the 'Description of Event or Problem' block
  mfr_recall  / mfr_recall_broad    recall language in the 'Additional Manufacturer Narrative' block(s)
  n_text_desc, n_text_mfr           number of text blocks of each type
  desc_len                          length of the event description
  text_recall_ids                   FDA recall numbers (Z-xxxx-yyyy) and recall event numbers (RESnnnnn) found in ANY
                                    text block, ';'-joined (echo design E1, rules.parse_recall_ids); v2 2026-09-13

Output: data/linking/report_integrity/<partition>.csv.gz
Run: .venv/bin/python scripts/linking/10_report_integrity_index.py     (~25 min, WORKERS=6)
"""
import csv
import gzip
import json
import os
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rules import FREEZE, LINK, parse_recall_ids  # noqa: E402

SRC = sorted((FREEZE / "filtered" / "event_all").glob("*.jsonl.gz"))
OUT = LINK / "report_integrity"
OUT.mkdir(parents=True, exist_ok=True)
STRICT = re.compile(r"\bRECALL(?:ED|S|ING)?\b", re.I)
BROAD = re.compile(r"\bRECALL(?:ED|S|ING)?\b|FIELD (?:SAFETY )?(?:CORRECTION|NOTICE|ACTION)|SAFETY (?:ALERT|NOTICE|COMMUNICATION)|"
                   r"URGENT (?:MEDICAL DEVICE|FIELD|PRODUCT)|MARKET WITHDRAWAL|PRODUCT (?:CORRECTION|WITHDRAWAL)|\bFSCA\b|\bFSN\b", re.I)
COLS = ["mdr_report_key", "date_received", "date_added", "date_changed", "date_report", "date_of_event", "report_source_code",
        "event_type", "summary_report_flag", "n_suppl_fda", "followup", "remedial_recall", "removal_correction_number",
        "desc_recall", "desc_recall_broad", "mfr_recall", "mfr_recall_broad", "n_text_desc", "n_text_mfr", "desc_len", "text_recall_ids"]
ZHINT = re.compile(r"\bZ\s*-?\s*\d{4}|\bRES\s*-?\s*#?\s*\d{4,7}", re.I)   # cheap pre-check before the full parser

def process(path):
    out_path = OUT / (path.name.replace(".jsonl.gz", ".csv.gz"))
    if out_path.exists():
        return path.name
    tmp = out_path.with_suffix(".tmp.gz")
    with gzip.open(path, "rt", encoding="utf-8") as fh, gzip.open(tmp, "wt", encoding="utf-8", newline="") as oh:
        w = csv.writer(oh)
        w.writerow(COLS)
        for line in fh:
            r = json.loads(line)
            desc, mfr, alltxt = [], [], []
            for t in r.get("mdr_text") or []:
                tt = t.get("text_type_code") or ""
                txt = t.get("text") or ""
                alltxt.append(txt)
                (desc if tt == "Description of Event or Problem" else mfr if tt == "Additional Manufacturer Narrative" else []).append(txt)
            d, m = " ".join(desc), " ".join(mfr)
            a = " ".join(alltxt)
            ids = parse_recall_ids(a) if ZHINT.search(a) else None
            text_ids = ";".join((ids["z"] + [f"RES{x}" for x in ids["res"]])[:20]) if ids else ""
            ra = r.get("remedial_action") or []
            tor = r.get("type_of_report") or []
            w.writerow([r.get("mdr_report_key", ""), r.get("date_received", ""), r.get("date_added", ""), r.get("date_changed", ""),
                        r.get("date_report", ""), r.get("date_of_event", ""), r.get("report_source_code", ""), r.get("event_type", ""),
                        r.get("summary_report_flag", ""), len(r.get("suppl_dates_fda_received") or []),
                        int(any("follow" in str(x).lower() for x in tor)), int(any("recall" in str(x).lower() for x in ra)),
                        (r.get("removal_correction_number") or "")[:120],
                        int(bool(STRICT.search(d))), int(bool(BROAD.search(d))), int(bool(STRICT.search(m))), int(bool(BROAD.search(m))),
                        len(desc), len(mfr), len(d), text_ids])
    tmp.rename(out_path)
    return path.name


if __name__ == "__main__":
    from multiprocessing import Pool
    workers = int(os.environ.get("WORKERS", 6))
    with Pool(workers) as pool:
        for i, name in enumerate(pool.imap_unordered(process, SRC)):
            if i % 20 == 0:
                print(f"  [{i+1}/{len(SRC)}] {name}", flush=True)
    print("DONE ->", OUT, flush=True)
