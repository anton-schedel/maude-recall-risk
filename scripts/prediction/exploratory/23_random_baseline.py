"""EXPLORATORY: one consistent random baseline (uniform over device boxes) for both views, averaged over seeds:
monthly alarm list (k = 20, 100; device listing, 12 m cooldown, 12 m window) and yearly watchlist (top N on
January 1 of 2018-2020), split all / with history / without history, plus precision. Universe = panel_D_all."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "scripts/prediction")
from pred_eval import alarm_precision, event_coverage, top_k_new
from pred_rules import PRED, VAL_START_MI, VAL_END_MI, mi_to_day
BOX = ["firm_key", "product_code"]; AS = VAL_START_MI - 12; END = mi_to_day(VAL_END_MI + 1) - 1
P = pd.read_parquet(PRED / "panel_D_all.parquet", columns=[*BOX, "T", "vol12", "days_to_next"])
D = P.drop_duplicates([*BOX, "T"]).copy(); D["problem"] = ""; del P
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
WH = set(h.res_event_number)
V = D[(D["T"] >= AS) & (D["T"] <= VAL_END_MI)].copy()
rows = []
for seed in range(5):
    V["r"] = np.random.default_rng(seed).random(len(V))
    for k in (20, 100):
        a = top_k_new(V, "r", k, cooldown_months=12, unit="device")
        cov = event_coverage(a, rb, mi_to_day(VAL_START_MI), END, max_lead_days=365)
        rows.append({"view": f"A {k}/month", "seed": seed, "all": cov.caught.mean(), "with": cov[cov.res_event_number.isin(WH)].caught.mean(),
                     "without": cov[~cov.res_event_number.isin(WH)].caught.mean(), "precision": alarm_precision(a, 365, END)})
    print("seed", seed, "monthly done", flush=True)
for seed in range(50):
    rng = np.random.default_rng(1000 + seed)
    for N in (100, 500, 1000, 2000):
        c = n = cw = nw = co = no = lr = ll = 0
        for yr in (2018, 2019, 2020):
            T0 = yr * 12
            X = D[D["T"] == T0 - 1][BOX].drop_duplicates()
            L = X.sample(n=N, random_state=int(rng.integers(1 << 30)))
            lb = set(map(tuple, L.values))
            ev = rb[(rb.day_init >= mi_to_day(T0)) & (rb.day_init < mi_to_day(T0 + 12))]
            hit = ev[[tuple(b) in lb for b in ev[BOX].values]].res_event_number.unique()
            evs = ev.res_event_number.unique()
            c += len(hit); n += len(evs)
            cw += sum(e in WH for e in hit); nw += sum(e in WH for e in evs)
            lr += len(lb & set(map(tuple, ev[BOX].values))); ll += N
        rows.append({"view": f"B top {N}", "seed": seed, "all": c / n, "with": cw / nw, "without": (c - cw) / (n - nw), "precision": lr / ll})
R = pd.DataFrame(rows).groupby("view")[["all", "with", "without", "precision"]].mean().mul(100).round(1)
print(R.to_string())
R.to_csv("data/prediction/exploratory/random_baseline.csv")
