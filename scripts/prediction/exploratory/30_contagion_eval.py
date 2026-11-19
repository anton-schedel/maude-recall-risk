"""EXPLORATORY (P3 step 5): failure-mode contagion across firms as device-month features. Per report (29_matcher_encode):
best match of its first event description against recalls made public at OTHER firms in the same product code during
the 24 months up to its receipt month (matcher fine-tuned on the judge verdicts, 27_...), and the number of such peer
recalls. Device-month features over reports received in [T-12, T): best match, reports with match >= 0.5 / 0.7 / 0.9,
distinct peer recalls matched >= 0.7, peer recalls in window (max over reports). Same table, split, models and
evaluation as 19/25. Sets: counts+history, + peer count only, + peer count + problem match.
Bar fixed beforehand: +2 pp at k = 20 or on the yearly top list, or >= 2x random on recalls without history.
Usage: SCORES=matcher_scores.parquet .venv/bin/python scripts/prediction/exploratory/30_contagion_eval.py"""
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
SETS = {"counts+history": BASE, "+peer count": BASE + ["peer_recalls"], "+peer count+problem match": BASE + EXTRA}
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
WH = set(h.res_event_number)


def fit_all(tr, y):
    out = {}
    for tag, cols_ in SETS.items():
        out[f"HistGB {tag}"] = (HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols_], y), cols_)
        out[f"LightGBM {tag}"] = (lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=63, min_child_samples=200, subsample=0.8,
                                                     subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0).fit(tr[cols_], y), cols_)
    return out


tr = D[(D["T"] >= 2013 * 12) & (D["T"] + 12 <= AS)].copy()
Mods = fit_all(tr, label_known_at(tr, rb, cutoff_day=mi_to_day(AS), horizon_days=365))
lg = Mods["LightGBM +peer count+problem match"][0]
imp = pd.Series(lg.booster_.feature_importance("gain"), index=BASE + EXTRA).sort_values(ascending=False)
print("LightGBM gain importance (share):\n" + (imp / imp.sum()).round(3).head(20).to_string(), flush=True)
V = D[(D["T"] >= AS) & (D["T"] <= VAL_END_MI)].copy()
for nm, (m, c) in Mods.items():
    V[nm] = m.predict_proba(V[c])[:, 1]
V["recall in the last 36 months"] = V.hist36 + V.vol12 / 1e9
V["random"] = np.random.default_rng(0).random(len(V))
rows = []
for k in (5, 20, 100):
    for nm in ["random", "recall in the last 36 months", *Mods]:
        a = top_k_new(V, nm, k, cooldown_months=12, unit="device")
        cov = event_coverage(a, rb, mi_to_day(VAL_START_MI), END, max_lead_days=365)
        r = {"k": k, "score": nm, "precision": alarm_precision(a, 365, END)}
        for sp, cc in (("all", cov), ("with history", cov[cov.res_event_number.isin(WH)]), ("no history", cov[~cov.res_event_number.isin(WH)])):
            r[sp] = summary(cc)["caught_share"]
        rows.append(r)
Rr = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(Rr.pivot_table(index="score", columns="k", values=["all", "no history", "precision"]).round(3).to_string(), flush=True)
Rr.to_csv(S + f"contagion_monthly{SC.replace('matcher_scores', '').replace('.parquet', '')}.csv", index=False)
yrows = []
for yr in (2018, 2019, 2020):
    T0 = yr * 12
    trY = D[(D["T"] >= 2013 * 12) & (D["T"] + 12 <= T0)].copy()
    MY = fit_all(trY, label_known_at(trY, rb, cutoff_day=mi_to_day(T0), horizon_days=365))
    Xy = D[D["T"] == T0 - 1].copy()
    Xy["recall in the last 36 months"] = Xy.hist36 + Xy.vol12 / 1e9
    evs = rb[(rb.day_init >= mi_to_day(T0)) & (rb.day_init < mi_to_day(T0 + 12))]
    for nm in ["recall in the last 36 months", *MY]:
        Xy["s"] = Xy[nm] if nm not in MY else MY[nm][0].predict_proba(Xy[MY[nm][1]])[:, 1]
        Ls = Xy.sort_values(["s", "vol12", "firm_key", "product_code"], ascending=[False, False, True, True]).reset_index(drop=True)
        Ls["rank"] = np.arange(len(Ls))
        best = evs.merge(Ls[[*BOX, "rank"]], on=BOX).groupby("res_event_number")["rank"].min()
        for N in (100, 1000, 2000):
            yrows.append({"score": nm, "N": N, "events": evs.res_event_number.nunique(), "caught": int((best < N).sum()),
                          "caught_nohist": int(((best < N) & ~best.index.isin(WH)).sum()),
                          "n_nohist": sum(e not in WH for e in evs.res_event_number.unique())})
Y = pd.DataFrame(yrows).groupby(["score", "N"])[["events", "caught", "caught_nohist", "n_nohist"]].sum().reset_index()
Y["caught %"] = (100 * Y.caught / Y.events).round(1)
Y["no-history %"] = (100 * Y.caught_nohist / Y.n_nohist).round(1)
print(Y.pivot_table(index="score", columns="N", values=["caught %", "no-history %"]).to_string(), flush=True)
Y.to_csv(S + f"contagion_yearly{SC.replace('matcher_scores', '').replace('.parquet', '')}.csv", index=False)
