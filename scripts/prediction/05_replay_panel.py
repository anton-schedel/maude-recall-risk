#!/usr/bin/env python3
"""Monthly replay panel 2013-07 .. 2020-12 (training + validation years only; spec S6) for one mode.
Usage: .venv/bin/python scripts/prediction/05_replay_panel.py [D|A|B] [active|all]  (all -> panel_<mode>_all.parquet)"""
import sys

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from pred_rules import END_DAY, PRED, VAL_END_MI, assert_not_test, day_to_mi, mi_to_day  # noqa: E402
from replay import KEY, next_initiation, snapshot  # noqa: E402

mode = sys.argv[1] if len(sys.argv) > 1 else "D"
universe = sys.argv[2] if len(sys.argv) > 2 else "active"
suffix = "" if universe == "active" else f"_{universe}"
dev, prob = pd.read_parquet(PRED / f"box_dev_{mode}.parquet"), pd.read_parquet(PRED / f"box_prob_{mode}.parquet")
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
rb["init_mi"] = rb.day_init.map(day_to_mi); rb["public_mi"] = rb.day_public.map(day_to_mi)
months = range(2013 * 12 + 6, VAL_END_MI + 1)
assert_not_test(max(months))
parts = []
for T in months:
    s = snapshot(T, dev, prob, rb, universe=universe)
    s = s.merge(next_initiation(T, rb), on=KEY, how="left")
    parts.append(s)
    if T % 12 == 0:
        print(f"{T // 12}: {len(s):,} active problem boxes", flush=True)
P = pd.concat(parts, ignore_index=True)
P["censor_days"] = END_DAY - P["T"].map(mi_to_day)
P.to_parquet(PRED / f"panel_{mode}{suffix}.parquet", index=False)
print(f"panel {mode}{suffix}: {len(P):,} box-months, {P[['firm_key', 'product_code', 'problem']].drop_duplicates().shape[0]:,} problem boxes")
