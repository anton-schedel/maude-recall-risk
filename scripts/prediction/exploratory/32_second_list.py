"""EXPLORATORY (P3 step 6, Anton 2026-10-25): a SECOND alarm list only for devices WITHOUT a recall in the last 36 months,
with its own model trained only on such device-months, with and without the contagion features of 30_contagion_eval.
The first list (history devices) is unchanged; this measures what list B alone catches of the recalls without history.
Scorers for list B: random (mean of 5 seeds), the shared GB (all devices, as the removed 16_two_lists), GB trained on no-history
device-months (counts), the same + contagion features, best match alone. k_B = 5 / 10 / 25 / 50 alarms per month.
Bar fixed beforehand: >= 2x random on recalls without history, and above the counts-only list-B model.

Original header of 30 (P3 step 5): failure-mode contagion across firms as device-month features. Per report (29_matcher_encode):
best match of its first event description against recalls made public at OTHER firms in the same product code during
the 24 months up to its receipt month (matcher fine-tuned on the judge verdicts, 27_...), and the number of such peer
recalls. Device-month features over reports received in [T-12, T): best match, reports with match >= 0.5 / 0.7 / 0.9,
distinct peer recalls matched >= 0.7, peer recalls in window (max over reports). Same table, split, models and
evaluation as 19/25. Sets: counts+history, + peer count only, + peer count + problem match.
Bar fixed beforehand: +2 pp at k = 20 or on the yearly top list, or >= 2x random on recalls without history.
Usage: .venv/bin/python scripts/prediction/exploratory/32_second_list.py"""
import ctypes
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
ctypes.CDLL(glob.glob(ROOT + "/.venv/lib/python3.9/site-packages/torch/lib/libomp.dylib")[0], mode=ctypes.RTLD_GLOBAL)
import lightgbm as lgb  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

sys.path.insert(0, ROOT + "/scripts/prediction")
from pred_eval import alarm_precision, event_coverage, summary, top_k_new  # noqa: E402
from pred_rules import PRED, VAL_END_MI, VAL_START_MI, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
BOX = ["firm_key", "product_code"]
AS = VAL_START_MI - 12
END = mi_to_day(VAL_END_MI + 1) - 1
SC = os.environ.get("SCORES", "matcher_scores.parquet")
R = pd.read_parquet(S + "matcher_reports.parquet", columns=["mdr_report_key", "firm_key", "product_code", "mi"])
R = R.merge(pd.read_parquet(S + SC), on="mdr_report_key")
print(f"reports with scores {len(R):,}; with a peer recall in window {float((R.n_peer > 0).mean()):.1%}", flush=True)
for t in (5, 7, 9):
    R[f"m{t}"] = (R.max_sim >= t / 10).astype(np.int8)
R["best7"] = R.best_recall.where(R.max_sim >= 0.7, None)
feats = []
for T in range(2013 * 12 + 6, VAL_END_MI + 1):
    w = R[(R.mi >= T - 12) & (R.mi < T)]
    g = w.groupby(BOX).agg(match_max=("max_sim", "max"), match5=("m5", "sum"), match7=("m7", "sum"), match9=("m9", "sum"),
                           peer_recalls=("n_peer", "max"), matched_recalls7=("best7", "nunique")).reset_index()
    g["T"] = T
    feats.append(g)
F = pd.concat(feats)
EXTRA = ["match_max", "match5", "match7", "match9", "peer_recalls", "matched_recalls7"]

# ---- device-month table (as 19_complex_models) ----
P = pd.read_parquet(PRED / "panel_D_all.parquet")
P["has_prob"] = (P.problem != "").astype(int)
D = (P.groupby([*BOX, "T"]).agg(p3=("p3", "sum"), p12=("p12", "sum"), p12_max=("p12", "max"), growth_max=("growth", "max"),
                                prr_max=("prr", "max"), new_codes=("new_code", "sum"), n_problems=("has_prob", "sum"),
                                vol12=("vol12", "first"), death12=("death12", "first"), injury12=("injury12", "first"),
                                hist36=("hist36", "first"), hist60=("hist60", "first"), months_since_recall=("months_since_recall", "first"),
                                days_to_next=("days_to_next", "first"))
     .reset_index())
del P
D["problem"] = ""
D = D.merge(F, on=[*BOX, "T"], how="left")
for c in EXTRA:
    D[c] = D[c].fillna(-1 if c == "match_max" else 0)
print(f"device-months {len(D):,}; with a peer recall in window {float((D.peer_recalls > 0).mean()):.1%}", flush=True)
BASE = ["p3", "p12", "p12_max", "growth_max", "prr_max", "new_codes", "n_problems", "vol12", "death12", "injury12", "hist36", "hist60", "months_since_recall"]
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
WH = set(h.res_event_number)
gb = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
tr = D[(D["T"] >= 2013 * 12) & (D["T"] + 12 <= AS)].copy()
y = label_known_at(tr, rb, cutoff_day=mi_to_day(AS), horizon_days=365)
nh = (tr.hist36 == 0).values
V = D[(D["T"] >= AS) & (D["T"] <= VAL_END_MI)].copy()
VB = V[V.hist36 == 0].copy()
VB["shared GB (all devices, counts)"] = gb().fit(tr[BASE], y).predict_proba(VB[BASE])[:, 1]
VB["list-B GB (counts)"] = gb().fit(tr[nh][BASE], y[nh]).predict_proba(VB[BASE])[:, 1]
VB["list-B GB (counts + contagion)"] = gb().fit(tr[nh][BASE + EXTRA], y[nh]).predict_proba(VB[BASE + EXTRA])[:, 1]
VB["best match alone"] = VB.match_max + VB.vol12 / 1e9
print(f"no-history device-months in validation: {len(VB):,} over {VB[BOX].drop_duplicates().shape[0]:,} devices", flush=True)
rows = []
for k in (5, 10, 25, 50):
    for nm in ["random", "shared GB (all devices, counts)", "list-B GB (counts)", "list-B GB (counts + contagion)", "best match alone"]:
        seeds = range(5) if nm == "random" else [None]
        acc = []
        for sd in seeds:
            if sd is not None:
                VB["random"] = np.random.default_rng(sd).random(len(VB))
            a = top_k_new(VB, nm, k, cooldown_months=12, unit="device")
            cov = event_coverage(a, rb, mi_to_day(VAL_START_MI), END, max_lead_days=365)
            cov = cov[~cov.res_event_number.isin(WH)]
            acc.append((summary(cov)["caught_share"], alarm_precision(a, 365, END)))
        rows.append({"k_B": k, "list B ranked by": nm, "no-history recalls caught": float(np.mean([x[0] for x in acc])),
                     "precision": float(np.mean([x[1] for x in acc]))})
    print("k", k, "done", flush=True)
Rr = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(Rr.pivot_table(index="list B ranked by", columns="k_B", values=["no-history recalls caught", "precision"]).round(3).to_string())
Rr.to_csv(S + "second_list_eval.csv", index=False)
