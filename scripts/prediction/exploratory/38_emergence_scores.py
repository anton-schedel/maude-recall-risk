"""EXPLORATORY (premise check B, server GPU): is a new, recurring failure mode visible in a device's own reports?
For every report of the case boxes and control boxes (37_emergence_prep.py), received 2011-01 .. 2016-12, first event
description (visible at receipt), embedded with the judge-trained matcher (27_...):
  max_past  = highest similarity to the SAME box's reports received in the 24 months before its receipt month
              (-1 if the box has no earlier report in that window)
  rec7/rec8 = number of other reports of the same box received in [month - 2, month] with similarity >= 0.7 / 0.8
ALL=1: every box with reports 2011-2020 -> emergence_scores_all.parquet.
Writes data/prediction/exploratory/emergence_scores.parquet (analysis: 39_emergence_premise.py, laptop).
  nice -n 19 .venv-gpu/bin/python scripts/prediction/exploratory/38_emergence_scores.py"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "data" / "prediction" / "exploratory"
BOX = ["firm_key", "product_code"]
ALL = os.environ.get("ALL") == "1"      # ALL=1: every box, reports 2011-01 .. 2020-12 (features for the full test)
R = pd.read_parquet(S / "matcher_reports.parquet")
if ALL:
    R = R[(R.mi >= 2011 * 12) & (R.mi <= 2020 * 12 + 11)]
else:
    boxes = pd.concat([pd.read_parquet(S / "emergence_cases.parquet")[BOX], pd.read_parquet(S / "emergence_controls.parquet")[BOX]]).drop_duplicates()
    R = R[(R.mi >= 2011 * 12) & (R.mi < 2017 * 12)].merge(boxes, on=BOX)
print(f"reports {len(R):,} over {R[BOX].drop_duplicates().shape[0]:,} boxes", flush=True)
model = SentenceTransformer(str(S / "matcher_minilm"), device="cuda")
model.max_seq_length = 256
model.half()
out = []
for i, (key, g) in enumerate(R.groupby(BOX)):
    g = g.sort_values("mi").reset_index(drop=True)
    E = model.encode(g.text.tolist(), batch_size=512, convert_to_tensor=True, normalize_embeddings=True)
    mi = torch.tensor(g.mi.values, device="cuda")
    max_past = np.full(len(g), -1.0, dtype=np.float32)
    rec7 = np.zeros(len(g), dtype=np.int32)
    rec8 = np.zeros(len(g), dtype=np.int32)
    for m in g.mi.unique():
        idx_all = np.where(g.mi.values == m)[0]
        past = ((mi >= m - 24) & (mi <= m - 1)).nonzero().squeeze(1)
        near = ((mi >= m - 2) & (mi <= m)).nonzero().squeeze(1)
        for q in range(0, len(idx_all), 4096):          # query chunks: a month can hold tens of thousands of reports
            idx = idx_all[q:q + 4096]
            x = E[idx]
            if len(past):
                best = torch.zeros(len(idx), device="cuda") - 1
                for s in range(0, len(past), 20000):
                    best = torch.maximum(best, (x @ E[past[s:s + 20000]].T).float().max(1).values)
                max_past[idx] = best.cpu().numpy()
            c7 = torch.zeros(len(idx), device="cuda", dtype=torch.int32)
            c8 = torch.zeros(len(idx), device="cuda", dtype=torch.int32)
            for s in range(0, len(near), 20000):
                sim = (x @ E[near[s:s + 20000]].T).float()
                c7 += (sim >= 0.7).sum(1).int()
                c8 += (sim >= 0.8).sum(1).int()
                del sim
            rec7[idx] = (c7 - 1).cpu().numpy()          # minus the report itself
            rec8[idx] = (c8 - 1).cpu().numpy()
    out.append(pd.DataFrame({"mdr_report_key": g.mdr_report_key.values, "firm_key": key[0], "product_code": key[1], "mi": g.mi.values,
                             "max_past": max_past, "rec7": rec7, "rec8": rec8}))
    if i % 200 == 0:
        print(f"[{i + 1}] boxes, reports done {sum(len(o) for o in out):,}", flush=True)
pd.concat(out).to_parquet(S / ("emergence_scores_all.parquet" if ALL else "emergence_scores.parquet"), index=False)
print("DONE", flush=True)
