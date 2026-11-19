"""EXPLORATORY (full test of premise checks A and B, Anton 2026-10-25).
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
Usage: .venv/bin/python scripts/prediction/exploratory/46_timing_eval.py"""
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


allrows, listrows = [], []
for H in (365, 730):
    tr = D[(D["T"] >= 2013 * 12) & (D["T"] + H // 30 + 1 <= AS)].copy()
    y = label_known_at(tr, rb, cutoff_day=mi_to_day(AS), horizon_days=H)
    V = D[(D["T"] >= AS) & (D["T"] <= VAL_END_MI)].copy()
    names = []
    for tag, cols in SETS.items():
        for mn, mk in (("HistGB", gb), ("LightGBM", lg)):
            m = mk().fit(tr[cols], y)
            V[f"{mn} {tag}"] = m.predict_proba(V[cols])[:, 1]
            names.append(f"{mn} {tag}")
            if H == 365 and mn == "LightGBM" and tag == "+A+B":
                imp = pd.Series(m.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
                print("LightGBM +A+B gain importance (share):\n" + (imp / imp.sum()).round(3).head(20).to_string(), flush=True)
    V["recall in the last 36 months"] = V.hist36 + V.vol12 / 1e9
    ev_from = mi_to_day(VAL_START_MI) if H == 365 else date(2019, 1, 1).toordinal()
    for k in (20, 100):
        for nm in ["random", "recall in the last 36 months", *names]:
            acc = []
            for sd in (range(5) if nm == "random" else [None]):
                if sd is not None:
                    V["random"] = np.random.default_rng(sd).random(len(V))
                a = next_recall(top_k_new(V, nm, k, cooldown_months=12, unit="device"))
                cov = event_coverage(a, rb, ev_from, END, max_lead_days=H, full_credit_days=H)
                acc.append((alarm_precision(a, H, END), summary(cov)["caught_share"], summary(cov[~cov.res_event_number.isin(WH)])["caught_share"]))
            allrows.append({"window": f"{H // 365 * 12} m", "k": k, "score": nm, "precision": np.mean([x[0] for x in acc]),
                            "caught all": np.mean([x[1] for x in acc]), "caught no history": np.mean([x[2] for x in acc])})
    # second list: no-history devices, own models
    nh = (tr.hist36 == 0).values
    VB = V[V.hist36 == 0].copy()
    bn = []
    for tag, cols in SETS.items():
        VB[f"list-B GB {tag}"] = gb().fit(tr[nh][cols], y[nh]).predict_proba(VB[cols])[:, 1]
        bn.append(f"list-B GB {tag}")
    VB["shared GB counts"] = V.loc[VB.index, "HistGB counts+history"]
    for k in (10, 50):
        for nm in ["random", "shared GB counts", *bn]:
            acc = []
            for sd in (range(5) if nm == "random" else [None]):
                if sd is not None:
                    VB["random"] = np.random.default_rng(sd).random(len(VB))
                a = next_recall(top_k_new(VB, nm, k, cooldown_months=12, unit="device"))
                cov = event_coverage(a, rb, ev_from, END, max_lead_days=H, full_credit_days=H)
                acc.append((summary(cov[~cov.res_event_number.isin(WH)])["caught_share"], alarm_precision(a, H, END)))
            listrows.append({"window": f"{H // 365 * 12} m", "k_B": k, "list B ranked by": nm,
                             "no-history caught": np.mean([x[0] for x in acc]), "precision": np.mean([x[1] for x in acc])})
    print("window", H, "done", flush=True)
pd.set_option("display.width", 250)
R1, R2 = pd.DataFrame(allrows), pd.DataFrame(listrows)
print(R1.pivot_table(index="score", columns=["window", "k"], values=["caught all", "caught no history", "precision"]).round(3).to_string())
print(R2.pivot_table(index="list B ranked by", columns=["window", "k_B"], values=["no-history caught", "precision"]).round(3).to_string())
R1.to_csv(S + "timing_eval_lists.csv", index=False)
R2.to_csv(S + "timing_eval_second_list.csv", index=False)
