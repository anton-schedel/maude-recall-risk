"""EXPLORATORY (P3 step 4, server GPU): per report, how well it matches a recall made public at ANOTHER firm in the same
product code during the 24 months up to the report's receipt month (contagion of a failure mode across firms).
Inputs from 28_matcher_inputs.py; model from 27_matcher_train.py (MODEL=off to use the off-the-shelf MiniLM instead).
Time-correct: the report text is the first event description (visible at receipt); a recall counts only if it was
public in [report month - 24, report month]; recalls touching the report's own company box are excluded.
Writes data/prediction/exploratory/matcher_scores[_off].parquet: mdr_report_key, max_sim, best_recall, n_peer.
  nice -n 19 .venv-gpu/bin/python scripts/prediction/exploratory/29_matcher_encode.py"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "data" / "prediction" / "exploratory"
OFF = os.environ.get("MODEL") == "off"
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2" if OFF else str(S / "matcher_minilm"), device="cuda")
model.max_seq_length = 256
model.half()
R = pd.read_parquet(S / "matcher_reports.parquet")
Q = pd.read_parquet(S / "matcher_recalls.parquet")
print(f"reports {len(R):,}, recall boxes {len(Q):,}", flush=True)
qe = model.encode(Q.text.drop_duplicates().tolist(), batch_size=256, convert_to_tensor=True, normalize_embeddings=True)
qmap = {t: i for i, t in enumerate(Q.text.drop_duplicates().tolist())}
Q["qi"] = Q.text.map(qmap)
firms = {f: i for i, f in enumerate(pd.concat([R.firm_key, Q.firm_key]).unique())}
R["fi"] = R.firm_key.map(firms)
Q["fi"] = Q.firm_key.map(firms)
out = []
codes = R.product_code.value_counts()
for n_done, code in enumerate(codes.index):
    q = Q[Q.product_code == code]
    r = R[R.product_code == code]
    if not len(q):
        continue
    ev = q.drop_duplicates("res_event_number").reset_index(drop=True)          # one row per recall (any box in this code)
    ev_i = {e: i for i, e in enumerate(ev.res_event_number)}
    own_firms = torch.zeros((len(firms) if len(q) else 0, len(ev)), dtype=torch.bool, device="cuda")
    own_firms[torch.tensor(q.fi.values, device="cuda"), torch.tensor(q.res_event_number.map(ev_i).values, device="cuda")] = True
    E = qe[torch.tensor(ev.qi.values, device="cuda")]
    pub = torch.tensor(ev.public_mi.values, device="cuda")
    for s in range(0, len(r), 20000):
        rr = r.iloc[s:s + 20000]
        emb = model.encode(rr.text.tolist(), batch_size=512, convert_to_tensor=True, normalize_embeddings=True)
        sim = (emb @ E.T).float()
        mi = torch.tensor(rr.mi.values, device="cuda")[:, None]
        valid = (pub[None, :] <= mi) & (pub[None, :] >= mi - 24) & ~own_firms[torch.tensor(rr.fi.values, device="cuda")]
        sim = torch.where(valid, sim, torch.full_like(sim, -1.0))
        best, arg = sim.max(1)
        out.append(pd.DataFrame({"mdr_report_key": rr.mdr_report_key.values, "max_sim": best.cpu().numpy(),
                                 "best_recall": ev.res_event_number.values[arg.cpu().numpy()], "n_peer": valid.sum(1).cpu().numpy()}))
    if n_done % 100 == 0:
        print(f"[{n_done + 1}/{len(codes)}] {code} reports done {sum(len(o) for o in out):,}", flush=True)
D = pd.concat(out)
D.loc[D.n_peer == 0, ["max_sim", "best_recall"]] = [-1.0, ""]
D.to_parquet(S / f"matcher_scores{'_off' if OFF else ''}.parquet", index=False)
print(f"DONE {len(D):,} reports; with a peer recall in window {float((D.n_peer > 0).mean()):.1%}", flush=True)
