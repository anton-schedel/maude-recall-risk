#!/usr/bin/env python3
"""Pull the structured identifier columns (udi, pma_pmn, reg_no, mfr, brand,
model, catalog, lot) for every report that sits in a sampled pool
(scores.csv.gz) or in the June graded set, so pair-level evaluation (07, 08)
can show the judge the identifiers, not just the narrative.

Output: data/linking/semantic/pool_index_rows.csv.gz  (one streaming pass, ~5 min)
Run: .venv/bin/python scripts/linking/06_fetch_pool_index_rows.py

KEYS=<csv/parquet with mdr_report_key> OUT=<path> looks up any other key set, e.g. the first-recall T1 candidates
for the judge.
"""

import glob
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import IDX, SEM  # noqa: E402

PROGRESS_EVERY_SHARDS = 40


def report_keys_of(path: Path) -> set[str]:
    """The report keys of a table of the semantic step."""
    return set(pd.read_csv(path, dtype=str, usecols=["mdr_report_key"]).mdr_report_key)


def wanted_keys() -> tuple[set[str], Path]:
    """The report keys to look up and the output file: the key file in KEYS, or the sampled pools."""
    if os.environ.get("KEYS"):
        key_file = Path(os.environ["KEYS"])
        key_table = pd.read_parquet(key_file) if key_file.suffix == ".parquet" else pd.read_csv(key_file, dtype=str)
        return set(key_table.mdr_report_key.astype(str)), Path(os.environ.get("OUT", SEM / "index_rows_custom.csv.gz"))
    keys = report_keys_of(SEM / "scores.csv.gz")
    keys |= report_keys_of(SEM / "narratives.csv.gz")
    if (SEM / "judge_sample.csv").exists():  # judged pairs stay re-tierable after the pool sample changes
        keys |= report_keys_of(SEM / "judge_sample.csv")
    return keys, SEM / "pool_index_rows.csv.gz"


def main() -> None:
    """Collect the index rows of the wanted reports from every shard of the report index."""
    keys, out_path = wanted_keys()
    print(f"looking up {len(keys):,} report keys", flush=True)
    parts: list[pd.DataFrame] = []
    shards = sorted(glob.glob(str(IDX / "*.csv.gz")))
    for position, shard_file in enumerate(shards):
        shard = pd.read_csv(shard_file, dtype=str, keep_default_na=False)
        parts.append(shard[shard.mdr_report_key.isin(keys)])
        if position % PROGRESS_EVERY_SHARDS == 0:
            print(f"  [{position + 1}/{len(shards)}] {sum(len(part) for part in parts):,}", flush=True)
    rows = pd.concat(parts).drop_duplicates("mdr_report_key")
    rows.to_csv(out_path, index=False)
    print(f"DONE: {len(rows):,} rows -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
