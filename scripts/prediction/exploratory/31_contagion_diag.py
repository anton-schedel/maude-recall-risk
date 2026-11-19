"""EXPLORATORY (P3 diagnosis): why does the contagion feature not lift the alarm list?
A. Premise: for recalls initiated 2018-2020, best matcher similarity between the recall's reason and reasons of recalls
   at OTHER firms in the same product code made public in the 24 months before initiation; compared with the same
   score for a shifted control (other-firm recalls public 24-48 months before, i.e. old peers).
B. Lift: among validation device-months without a recall of the device in the last 36 months, the share recalled
   within 12 months by bin of the device's best report match (from matcher_scores.parquet).
Usage: .venv/bin/python scripts/prediction/exploratory/31_contagion_diag.py"""
import sys
from datetime import date

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, models

ROOT = "/Users/antonschedel/Documents/projects/thesis/"
sys.path.insert(0, ROOT + "scripts/prediction")
from pred_rules import PRED, VAL_END_MI, VAL_START_MI, day_to_mi, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402

S = ROOT + "data/prediction/exploratory/"
BOX = ["firm_key", "product_code"]
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public", "reason"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
WH = set(h.res_event_number)
# built from the plain weights: the model was saved by sentence-transformers 6.2 on the server (laptop has 5.x)
_t = models.Transformer(S + "matcher_minilm", max_seq_length=256)
m = SentenceTransformer(modules=[_t, models.Pooling(_t.get_word_embedding_dimension(), "mean"), models.Normalize()], device="mps")
txt = rec.drop_duplicates("res_event_number").set_index("res_event_number").reason.fillna("").str.slice(0, 1500)
E = pd.Series(list(m.encode(txt.tolist(), batch_size=128, normalize_embeddings=True)), index=txt.index)
v = rb[(rb.day_init >= date(2018, 1, 1).toordinal()) & (rb.day_init < date(2021, 1, 1).toordinal())]
rows = []
for ev, g in v.groupby("res_event_number"):
    codes, firms, init = set(g.product_code), set(g.firm_key), g.day_init.iloc[0]
    p = rb[rb.product_code.isin(codes) & ~rb.firm_key.isin(firms) & (rb.res_event_number != ev)].drop_duplicates("res_event_number")
    r = {"ev": ev, "hist": ev in WH}
    for tag, lo, hi in (("recent", init - 730, init), ("old", init - 1461, init - 730)):
        q = p[(p.day_public >= lo) & (p.day_public < hi)]
        r[f"n_{tag}"] = len(q)
        r[f"sim_{tag}"] = float(np.max(np.stack(E[q.res_event_number].values) @ E[ev])) if len(q) else np.nan
    rows.append(r)
A = pd.DataFrame(rows)
for hist, x in A.groupby("hist"):
    both = x.dropna(subset=["sim_recent", "sim_old"])
    print(f"history={hist}: recalls {len(x)}, with recent peer {x.n_recent.gt(0).mean():.1%}; best match recent peer median "
          f"{x.sim_recent.median():.3f} (>= 0.7: {(x.sim_recent >= 0.7).mean():.1%}); old peer median {x.sim_old.median():.3f} "
          f"(>= 0.7: {(x.sim_old >= 0.7).mean():.1%}); paired recent > old {float((both.sim_recent > both.sim_old).mean()):.1%} of {len(both)}")
# B: lift by match bin among device-months without recent history (validation alarm months)
R = pd.read_parquet(S + "matcher_reports.parquet", columns=["mdr_report_key", "firm_key", "product_code", "mi"]).merge(
    pd.read_parquet(S + "matcher_scores.parquet"), on="mdr_report_key")
P = pd.read_parquet(PRED / "panel_D_all.parquet", columns=[*BOX, "T", "hist36", "vol12"]).drop_duplicates([*BOX, "T"])
P = P[(P["T"] >= VAL_START_MI - 12) & (P["T"] <= VAL_END_MI - 12) & (P.hist36 == 0)]
out = []
for T in sorted(P["T"].unique()):
    w = R[(R.mi >= T - 12) & (R.mi < T)].groupby(BOX).max_sim.max().rename("match").reset_index()
    out.append(P[P["T"] == T].merge(w, on=BOX, how="left"))
B = pd.concat(out)
B["match"] = B.match.fillna(-1)
B["y"] = label_known_at(B, rb, cutoff_day=mi_to_day(VAL_END_MI + 1) + 400, horizon_days=365).values
B["bin"] = pd.cut(B.match, [-1.01, -0.5, 0.3, 0.5, 0.7, 0.8, 0.9, 1.01], labels=["no peer recall", "<0.3", "0.3-0.5", "0.5-0.7", "0.7-0.8", "0.8-0.9", ">=0.9"])
B["vol_bin"] = pd.qcut(B.vol12.rank(method="first"), 4, labels=["vol q1", "q2", "q3", "q4"])
print("\nno-history device-months 2017-2019 (recall within 12 m):")
print(B.groupby("bin", observed=True).y.agg(["size", "mean"]).round(4).to_string())
print(B.pivot_table(index="bin", columns="vol_bin", values="y", aggfunc="mean", observed=True).round(4).to_string())
