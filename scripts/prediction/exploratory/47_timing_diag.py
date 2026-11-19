"""EXPLORATORY: why the manufacturer signal (A) does not lift the lists. No-history device-months 2017-2019 with
manufacturer narratives in the last 6 months: recall within 12 months by quintile of the 6-month mean of "confirmed
defect" and of its rise against the device's own baseline, inside volume quartiles.
Usage: .venv/bin/python scripts/prediction/exploratory/47_timing_diag.py"""
import sys

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
sys.path.insert(0, ROOT + "/scripts/prediction")
from pred_rules import PRED, VAL_END_MI, VAL_START_MI, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
BOX = ["firm_key", "product_code"]
A = pd.read_parquet(S + "mfr_scores.parquet", columns=[*BOX, "mi", "p_confirmed"])
A["p"] = A.p_confirmed.astype(np.float32)
P = pd.read_parquet(PRED / "panel_D_all.parquet", columns=[*BOX, "T", "hist36", "vol12"]).drop_duplicates([*BOX, "T"])
P = P[(P["T"] >= VAL_START_MI - 12) & (P["T"] <= VAL_END_MI - 12) & (P.hist36 == 0)]
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
out = []
for T, x in P.groupby("T"):
    w6 = A[(A.mi >= T - 6) & (A.mi < T)].groupby(BOX).p.agg(["mean", "size"]).rename(columns={"mean": "m6", "size": "n6"})
    wb = A[(A.mi >= T - 30) & (A.mi < T - 6)].groupby(BOX).p.mean().rename("mb")
    out.append(x.merge(w6, left_on=BOX, right_index=True).merge(wb, left_on=BOX, right_index=True, how="left"))
B = pd.concat(out)
B["y"] = label_known_at(B, rb, cutoff_day=mi_to_day(VAL_END_MI + 1) + 400, horizon_days=365).values
B["rise"] = (B.m6 + 0.01) / (B.mb.fillna(B.m6) + 0.01)
B["vol_q"] = pd.qcut(B.vol12.rank(method="first"), 4, labels=["vol q1", "q2", "q3", "q4"])
print(f"no-history device-months with manufacturer narratives in 6 m: {len(B):,}; recalled within 12 m {B.y.mean():.2%}")
for c in ("m6", "rise"):
    B["q"] = B.groupby("vol_q", observed=True)[c].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"]))
    print(f"\nrecall rate by quintile of {c} (within volume quartile):")
    print(B.pivot_table(index="q", columns="vol_q", values="y", aggfunc="mean", observed=True).round(4).to_string())
