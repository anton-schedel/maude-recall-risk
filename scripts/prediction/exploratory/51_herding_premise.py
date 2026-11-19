"""EXPLORATORY (premise check H, herding; Mukherjee, Ball et al. M&SOM 2022 "Hiding in the Herd": vehicle recalls cluster
in time across firms, Hawkes process). Do devices WITHOUT recall history get recalled sooner after a peer recall?
No-history device-months T (training era 2014-01 .. 2016-12, validation untouched): recall of the device initiated in
[T, T+3 months), by months since the most recent recall of the SAME product code at ANOTHER company became public before T
(a recall event that also maps to the device's own box is not a peer). Volume quartiles as control. If the rate is
clearly higher right after a peer recall and falls with time, timing information exists.
Usage: .venv/bin/python scripts/prediction/exploratory/51_herding_premise.py"""
import sys

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
sys.path.insert(0, ROOT + "/scripts/prediction")
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402

BOX = ["firm_key", "product_code"]
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
rb["pub_mi"] = rb.day_public.map(day_to_mi)
rb["init_mi"] = rb.day_init.map(day_to_mi)
P = pd.read_parquet(PRED / "panel_D_all.parquet", columns=[*BOX, "T", "hist36", "vol12"]).drop_duplicates([*BOX, "T"])
P = P[(P["T"] >= 2014 * 12) & (P["T"] < 2017 * 12) & (P.hist36 == 0)].copy()
own = rb.groupby(BOX).res_event_number.apply(set).to_dict()
code_rec = rb.groupby("product_code")
rows = []
for T, x in P.groupby("T"):
    peers = rb[rb.pub_mi < T][["product_code", "firm_key", "res_event_number", "pub_mi"]]
    last = peers.sort_values("pub_mi").groupby(["product_code", "firm_key"]).tail(50)
    x = x.merge(last, on="product_code", how="left", suffixes=("", "_p"))
    x = x[x.firm_key_p.isna() | (x.firm_key_p != x.firm_key)]
    x = x[[pd.isna(e) or e not in own.get((f, c), ()) for e, f, c in zip(x.res_event_number, x.firm_key, x.product_code)]]
    g = x.groupby(BOX).agg(peer_mi=("pub_mi", "max"), vol12=("vol12", "first")).reset_index()
    g["T"] = T
    rows.append(g)
G = pd.concat(rows)
nxt = rb[[*BOX, "init_mi"]]
y = G.merge(nxt, on=BOX, how="left")
y["hit"] = (y.init_mi >= y["T"]) & (y.init_mi < y["T"] + 3)
G = G.merge(y.groupby([*BOX, "T"]).hit.any().reset_index(), on=[*BOX, "T"])
G["since"] = G["T"] - G.peer_mi
G["bin"] = pd.cut(G.since.fillna(999), [0, 1, 3, 6, 12, 24, 1000], right=True,
                  labels=["peer recall public last month", "2-3 m ago", "4-6 m", "7-12 m", "13-24 m", "> 24 m or never"])
G["vol_q"] = pd.qcut(G.vol12.rank(method="first"), 4, labels=["vol q1", "q2", "q3", "q4"])
print(f"no-history device-months 2014-2016: {len(G):,}; recalled within 3 months {G.hit.mean():.3%}")
print(G.groupby("bin", observed=True).hit.agg(["size", "mean"]).round(4).to_string())
print(G.pivot_table(index="bin", columns="vol_q", values="hit", aggfunc="mean", observed=True).round(4).to_string())
# within-code test: the "recent peer" pattern could only reflect recall-dense product codes (which, not when).
# Mantel-Haenszel risk ratio stratified by product code (and volume quartile): recent (peer recall public 1-3 months
# before T) vs not recent (7-24 months), only strata that hold both kinds of months.
G["recent"] = np.where(G.since <= 3, 1, np.where((G.since >= 7) & (G.since <= 24), 0, -1))
H = G[G.recent >= 0]
num = den = 0.0
k = 0
for _, s in H.groupby(["product_code", "vol_q"], observed=True):
    a, b = s[s.recent == 1], s[s.recent == 0]
    if len(a) == 0 or len(b) == 0:
        continue
    n = len(s)
    num += a.hit.sum() * len(b) / n
    den += b.hit.sum() * len(a) / n
    k += 1
print(f"\nwithin product code x volume quartile ({k:,} strata): Mantel-Haenszel risk ratio recent vs 7-24 m = {num / den:.2f}")
# placebo: the same comparison with a FUTURE peer recall (public 1-3 months AFTER T vs 7-24 months after) -> should be ~1
fut = []
for T, x in P.groupby("T"):
    peers = rb[(rb.pub_mi > T)][["product_code", "firm_key", "res_event_number", "pub_mi"]]
    x = x.merge(peers, on="product_code", how="left", suffixes=("", "_p"))
    x = x[x.firm_key_p.isna() | (x.firm_key_p != x.firm_key)]
    x = x[[pd.isna(e) or e not in own.get((f, c), ()) for e, f, c in zip(x.res_event_number, x.firm_key, x.product_code)]]
    g = x.groupby(BOX).agg(peer_mi=("pub_mi", "min")).reset_index()
    g["T"] = T
    fut.append(g)
F = pd.concat(fut).merge(G[[*BOX, "T", "hit", "vol_q"]], on=[*BOX, "T"])
F["until"] = F.peer_mi - F["T"]
F["recent"] = np.where(F.until <= 3, 1, np.where((F.until >= 7) & (F.until <= 24), 0, -1))
F = F[F.recent >= 0]
num = den = 0.0
for _, s in F.groupby(["product_code", "vol_q"], observed=True):
    a, b = s[s.recent == 1], s[s.recent == 0]
    if len(a) and len(b):
        num += a.hit.sum() * len(b) / len(s)
        den += b.hit.sum() * len(a) / len(s)
print(f"placebo (peer recall 1-3 months in the FUTURE vs 7-24 months ahead): Mantel-Haenszel risk ratio = {num / den:.2f}")
