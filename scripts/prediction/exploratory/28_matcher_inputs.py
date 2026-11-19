"""EXPLORATORY (P3 step 3, laptop): inputs for the contagion features, to be encoded on the server GPU (29_...).
  matcher_reports.parquet: one row per report with a device box, receipt month 2011-01 .. 2020-12, first event
                           description (visible at receipt under rule D, so no follow-up text), firm_key, product_code, mi
  matcher_recalls.parquet: one row per (recall, box) for recalls made public 2009-01 .. 2020-12: reason text,
                           firm_key, product_code, public month
Usage: .venv/bin/python scripts/prediction/exploratory/28_matcher_inputs.py"""
import glob
import sys

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis/"
sys.path.insert(0, ROOT + "scripts/prediction")
from pred_rules import PRED, VAL_END_MI, day_to_mi  # noqa: E402

S = ROOT + "data/prediction/exploratory/"
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_public", "reason"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
rb["public_mi"] = rb.day_public.map(day_to_mi)
rb = rb[(rb.public_mi >= 2009 * 12) & (rb.public_mi <= VAL_END_MI) & (rb.reason.str.len() >= 20)]
rb["text"] = rb.reason.str.slice(0, 1500)
rb[["res_event_number", "firm_key", "product_code", "public_mi", "text"]].to_parquet(S + "matcher_recalls.parquet", index=False)
codes = set(rb.product_code)
print(f"recall boxes {len(rb):,} over {rb.res_event_number.nunique():,} recalls, {len(codes):,} product codes", flush=True)
FK = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]]
out = []
for f in sorted(glob.glob(str(PRED / "reports" / "*.parquet"))):
    r = pd.read_parquet(f, columns=["mdr_report_key", "day_received", "product_code", "mfr_n"])
    r = r[r.product_code.isin(codes)].merge(FK, on="mfr_n")
    r["mi"] = r.day_received.map(day_to_mi)
    r = r[(r.mi >= 2011 * 12) & (r.mi <= VAL_END_MI)]
    if not len(r):
        continue
    t = pd.read_parquet(f.replace("/reports/", "/texts/"), columns=["mdr_report_key", "kind", "seq", "text"])
    t = t[(t.kind == "desc") & (t.seq == 0)].drop_duplicates("mdr_report_key")
    r = r.merge(t[["mdr_report_key", "text"]], on="mdr_report_key")
    r["text"] = r.text.str.replace(r"\(B\)\(\d\)", " ", regex=True).str.slice(0, 1500)
    out.append(r[r.text.str.strip().str.len() >= 20][["mdr_report_key", "firm_key", "product_code", "mi", "text"]])
R = pd.concat(out).drop_duplicates("mdr_report_key")
R.to_parquet(S + "matcher_reports.parquet", index=False, compression="zstd")
print(f"reports {len(R):,} over {R[['firm_key', 'product_code']].drop_duplicates().shape[0]:,} boxes", flush=True)
