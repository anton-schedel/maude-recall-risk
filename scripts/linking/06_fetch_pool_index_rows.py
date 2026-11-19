#!/usr/bin/env python3
"""Pull the structured identifier columns (udi, pma_pmn, reg_no, mfr, brand,
model, catalog, lot) for every report that sits in a sampled pool
(scores.csv.gz) or in the June graded set, so pair-level evaluation (07, 08)
can show the judge the identifiers, not just the narrative.

Output: data/linking/semantic/pool_index_rows.csv.gz  (one streaming pass, ~5 min)
Run: .venv/bin/python scripts/linking/06_fetch_pool_index_rows.py
"""
import glob
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rules import IDX, SEM  # noqa: E402

import os  # noqa: E402
if os.environ.get("KEYS"):   # any other key set, e.g. the first-recall T1 candidates for the judge
    kp = pathlib.Path(os.environ["KEYS"])
    kdf = pd.read_parquet(kp) if kp.suffix == ".parquet" else pd.read_csv(kp, dtype=str)
    keys = set(kdf.mdr_report_key.astype(str))
    OUT_PATH = pathlib.Path(os.environ.get("OUT", SEM / "index_rows_custom.csv.gz"))
else:
    keys = set(pd.read_csv(SEM / "scores.csv.gz", dtype=str, usecols=["mdr_report_key"]).mdr_report_key)
    keys |= set(pd.read_csv(SEM / "narratives.csv.gz", dtype=str, usecols=["mdr_report_key"]).mdr_report_key)
    if (SEM / "judge_sample.csv").exists():   # judged pairs stay re-tierable after the pool sample changes
        keys |= set(pd.read_csv(SEM / "judge_sample.csv", dtype=str, usecols=["mdr_report_key"]).mdr_report_key)
    OUT_PATH = SEM / "pool_index_rows.csv.gz"
print(f"looking up {len(keys):,} report keys", flush=True)
parts = []
shards = sorted(glob.glob(str(IDX / "*.csv.gz")))
for i, f in enumerate(shards):
    sh = pd.read_csv(f, dtype=str, keep_default_na=False)
    parts.append(sh[sh.mdr_report_key.isin(keys)])
    if i % 40 == 0:
        print(f"  [{i+1}/{len(shards)}] {sum(len(p) for p in parts):,}", flush=True)
df = pd.concat(parts).drop_duplicates("mdr_report_key")
df.to_csv(OUT_PATH, index=False)
print(f"DONE: {len(df):,} rows -> {OUT_PATH}", flush=True)
