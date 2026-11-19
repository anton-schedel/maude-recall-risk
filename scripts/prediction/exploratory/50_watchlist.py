"""EXPLORATORY (Anton 2026-10-25): long-horizon WATCH LIST for devices without recall history. Motivation: the delay from
the first confirmed warning to the recall is spread almost evenly over 0-36 months (49_delay.py) and new failure modes
appear 2-3 years ahead (39_...), so a 12-month alarm penalises early signals. On January 1 of 2017 and 2018 rank every
device WITHOUT a recall public in the last 36 months; hit = a recall of the device initiated within H = 24 or 36 months
(2017 cohort with H = 36 ends 2019-12, 2018 cohort ends 2020-12; test years untouched). Models trained on no-history
device-months whose H-month label is known at the list date. Rankers: random (5 seeds), counts, + A manufacturer reading,
+ B emergence, + A + B. Metrics: share of the cohort's no-history-device recalls on the top-N list, share of listed devices
recalled. Bar: >= 2x random AND above the counts ranking.
Feature construction copied from 46_timing_eval.py, whose header follows:
A  manufacturer reading (43_mfr_distill.py -> mfr_scores.parquet; distilled from Qwen answers on 2011-2016 narratives):
   per device and month T over reports whose manufacturer narrative became visible (rule D) in [T-3, T) and [T-6, T):
   expected counts (sum of probabilities) and means of confirmed defect, confirmed with a named cause, manufacturing
   cause, beyond this unit, corrective action; ratio of the 6-month mean to the device's own mean over [T-30, T-6)
   (the timing component: the premise check showed the rise only in the last 6 months).
B  emergence (38_emergence_scores.py ALL=1 -> emergence_scores_all.parquet): reports that are new against the device's
   own previous 24 months (max_past < 0.7 or no earlier report) and recur (>= 2 similar within 3 months), counted over
   [T-3, T), [T-12, T), [T-36, T) (the premise check showed the peak 13-36 months before the recall).
Sets: counts+history | + A | + B | + A + B. Evaluation as 34 (monthly lists, second no-history list) for the 12-month
window, plus the 24-month window (as 40: recalls 2019-2020, precision on closed windows).
Bar fixed beforehand: +2 pp at k = 20 or on the yearly top list, or >= 2x random on recalls without history (second list:
above the counts-only ranking of the same list).
Usage: .venv/bin/python scripts/prediction/exploratory/50_watchlist.py"""
import ctypes
import glob
import sys
from datetime import date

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
LAB = ["confirmed", "confirmed_cause", "manufacturing", "beyond", "action"]
MI0, MI1 = 2010 * 12, VAL_END_MI + 1


def rolling(df, cols):
    """per box: cumulative monthly sums on a dense month grid -> function window(T, a, b) over months [T+a, T+b)"""
    boxes = df[BOX].drop_duplicates().reset_index(drop=True)
    boxes["b"] = np.arange(len(boxes))
    m = df.groupby([*BOX, "mi"])[cols].sum().reset_index().merge(boxes, on=BOX)
    m = m[(m.mi >= MI0) & (m.mi < MI1)]
    grid = np.zeros((len(boxes), MI1 - MI0 + 1, len(cols)), dtype=np.float32)
    grid[m.b.values, m.mi.values - MI0 + 1, :] = m[cols].values
    cs = grid.cumsum(axis=1)
    del grid
    return boxes, (lambda T, a, b: cs[:, T + b - MI0] - cs[:, max(T + a - MI0, 0)])


# ---- A ----
A = pd.read_parquet(S + "mfr_scores.parquet")
A["n"] = 1.0
for l in LAB:
    A[l] = A["p_" + l].astype(np.float32)
bA, wA = rolling(A, ["n", *LAB])
del A
# ---- B ----
B = pd.read_parquet(S + "emergence_scores_all.parquet")
B["n"] = 1.0
B["em"] = ((B.max_past < 0.7) & (B.rec7 >= 2)).astype(np.float32)
bB, wB = rolling(B, ["n", "em"])
del B
feats = []
for T in range(2013 * 12 + 6, VAL_END_MI + 1):
    fa = bA[BOX].copy()
    w3, w6, wb = wA(T, -3, 0), wA(T, -6, 0), wA(T, -30, -6)
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, l in enumerate(LAB):
            fa[f"a_{l}_n3"] = w3[:, 1 + i]
            fa[f"a_{l}_n6"] = w6[:, 1 + i]
            m6 = np.where(w6[:, 0] > 0, w6[:, 1 + i] / w6[:, 0], np.nan)
            mb = np.where(wb[:, 0] > 0, wb[:, 1 + i] / wb[:, 0], np.nan)
            fa[f"a_{l}_mean6"] = np.nan_to_num(m6, nan=-1)
            fa[f"a_{l}_rise"] = np.nan_to_num((m6 + 0.01) / (mb + 0.01), nan=-1)
    fa = fa[w6[:, 0] > 0]
    fb = bB[BOX].copy()
    for a, tag in ((-3, "3"), (-12, "12"), (-36, "36")):
        fb["b_em" + tag] = wB(T, a, 0)[:, 1]
    fb = fb[(fb.b_em36 > 0)]
    f = fa.merge(fb, on=BOX, how="outer")
    f["T"] = T
    feats.append(f)
F = pd.concat(feats)
FA = [c for c in F.columns if c.startswith("a_")]
FB = [c for c in F.columns if c.startswith("b_")]
print(f"A features {len(FA)}, B features {len(FB)}", flush=True)

# ---- device-month table (as 19) ----
P = pd.read_parquet(PRED / "panel_D_all.parquet")
P["has_prob"] = (P.problem != "").astype(int)
D = (P.groupby([*BOX, "T"]).agg(p3=("p3", "sum"), p12=("p12", "sum"), p12_max=("p12", "max"), growth_max=("growth", "max"),
                                prr_max=("prr", "max"), new_codes=("new_code", "sum"), n_problems=("has_prob", "sum"),
                                vol12=("vol12", "first"), death12=("death12", "first"), injury12=("injury12", "first"),
                                hist36=("hist36", "first"), hist60=("hist60", "first"), months_since_recall=("months_since_recall", "first"))
     .reset_index())
del P
D["problem"] = ""
D = D.merge(F, on=[*BOX, "T"], how="left")
for c in FA + FB:
    D[c] = D[c].fillna(-1 if c.endswith(("mean6", "rise")) else 0)
print(f"device-months {len(D):,}; with manufacturer narratives in 6 m {float((D.a_confirmed_n6 > 0).mean()):.1%}; "
      f"with an emergent report in 36 m {float((D.b_em36 > 0).mean()):.1%}", flush=True)
BASE = ["p3", "p12", "p12_max", "growth_max", "prr_max", "new_codes", "n_problems", "vol12", "death12", "injury12", "hist36", "hist60", "months_since_recall"]
SETS = {"counts+history": BASE, "+A manufacturer": BASE + FA, "+B emergence": BASE + FB, "+A+B": BASE + FA + FB}
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
WH = set(h.res_event_number)
nxt = rb[BOX + ["day_init"]]
gb = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
lg = lambda: lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=63, min_child_samples=200, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)


def next_recall(a):
    """days from the alarm month to the device's next recall initiation (any horizon)"""
    a = a.drop(columns=[c for c in ("days_to_next",) if c in a.columns]).merge(nxt, on=BOX, how="left")
    a["t0"] = a["T"].map(mi_to_day)
    a = a[a.day_init.isna() | (a.day_init >= a.t0)]
    a = a.groupby([*BOX, "T"]).agg(t0=("t0", "first"), nx=("day_init", "min")).reset_index()
    a["days_to_next"] = a.nx - a.t0
    return a


rows = []
for H in (730, 1096):
    for yr in (2017, 2018):
        if yr * 12 + H // 30 > VAL_END_MI + 1:
            continue
        T0 = yr * 12
        tr = D[(D["T"] >= 2013 * 12) & (D["T"] + H // 30 + 1 <= T0) & (D.hist36 == 0)].copy()
        y = label_known_at(tr, rb, cutoff_day=mi_to_day(T0), horizon_days=H)
        X = D[(D["T"] == T0 - 1) & (D.hist36 == 0)].copy()
        for tag, cols in SETS.items():
            X[tag] = gb().fit(tr[cols], y).predict_proba(X[cols])[:, 1]
        evs = rb[(rb.day_init >= mi_to_day(T0)) & (rb.day_init < mi_to_day(T0) + H)]
        evs = evs.merge(X[BOX], on=BOX)
        recalled = set(map(tuple, evs[BOX].values))
        n_ev = evs.res_event_number.nunique()
        for nm in ["random", *SETS]:
            for N in (250, 500, 1000, 2000):
                acc = []
                for sd in (range(5) if nm == "random" else [None]):
                    s_ = np.random.default_rng(sd).random(len(X)) if sd is not None else X[nm].values
                    L = X.assign(s=s_).sort_values(["s", "vol12"], ascending=False).head(N)
                    lb = set(map(tuple, L[BOX].values))
                    acc.append((evs[[tuple(b) in lb for b in evs[BOX].values]].res_event_number.nunique() / n_ev, len(lb & recalled) / N))
                rows.append({"H": f"{H // 365} y", "cohort": yr, "N": N, "ranker": nm, "devices": len(X), "recalls": n_ev,
                             "caught": np.mean([a[0] for a in acc]), "listed recalled": np.mean([a[1] for a in acc])})
        print("H", H, "cohort", yr, "devices", len(X), "recalls", n_ev, flush=True)
R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
agg = R.groupby(["H", "N", "ranker"])[["caught", "listed recalled"]].mean().reset_index()
print(agg.pivot_table(index="ranker", columns=["H", "N"], values="caught").round(3).to_string())
print(agg.pivot_table(index="ranker", columns=["H", "N"], values="listed recalled").round(3).to_string())
R.to_csv(S + "watchlist_eval.csv", index=False)
