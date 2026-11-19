#!/usr/bin/env python3
"""Box-month counts for modes D (headline), A and B (bounds): box_dev_<mode>.parquet, box_prob_<mode>.parquet."""
import sys

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from pred_rules import PRED, box_rows  # noqa: E402

FK = pd.read_parquet(PRED / "firm_keys.parquet")
cols = ["mdr_report_key", "day_received", "day_last", "n_suppl", "product_code", "mfr_n", "event_type", "problems"]
for mode in ("D", "A", "B"):
    devs, probs = [], []
    for f in sorted((PRED / "reports").glob("*.parquet")):
        d, p = box_rows(pd.read_parquet(f, columns=cols), FK, mode)
        devs.append(d); probs.append(p)
    dev = pd.concat(devs).groupby(["firm_key", "product_code", "mi"]).sum().reset_index()
    prob = pd.concat(probs).groupby(["firm_key", "product_code", "problem", "mi"]).n.sum().reset_index()
    dev.to_parquet(PRED / f"box_dev_{mode}.parquet", index=False); prob.to_parquet(PRED / f"box_prob_{mode}.parquet", index=False)
    print(f"mode {mode}: device boxes {dev[['firm_key', 'product_code']].drop_duplicates().shape[0]:,}, "
          f"problem boxes {prob[['firm_key', 'product_code', 'problem']].drop_duplicates().shape[0]:,}, reports {dev.n.sum():,}", flush=True)
