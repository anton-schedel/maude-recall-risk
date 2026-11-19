"""EXPLORATORY (P4): FDA device inspections, 483 citations and compliance actions as device-month features.
Data: FDA Data Dashboard, downloaded 2026-10-25 by hand (data/external/fda_dashboard_2026-10-25/: inspections_
classifications, inspections_citations, compliance_actions; Product Type / Program Area = Devices). Linked by FEI ->
company key (site_company.parquet), so every device of the company gets the company's inspection features.
Time-correct: the Dashboard has no publication date; a record counts EMB days after the inspection end date / action
date (default 180; the FMD-145 classification letter follows the end a median 52 days later, 90% within 360).
Features at month T over records visible before T: inspections, OAI, VAI, inspections with posted citations in the last
24 months; months since the last inspection / OAI / cited inspection; 483 citations in the last 24 months grouped by
the CFR section they cite (820.100 CAPA, 820.198 complaints, 820.30 design, 820.70/820.75 production and process
validation, 820.50 purchasing, 820.90 nonconforming product, 820.20/22/25 management, audit, training, Part 803 MDR
reporting, Part 806 corrections and removals, other); warning letters in the last 24 months, months since the last one.
Evaluation as 19/25/30 (monthly list k = 5/20/100, yearly top lists) plus the second no-history list (as 32) and a
timing check (no-history device-months: recall rate by age of the last cited inspection).
Bar fixed beforehand: +2 pp at k = 20 or on the yearly top list, or >= 2x random on recalls without history (for the
second list: above the counts-only ranking of the same list).
Usage: [EMB=180] .venv/bin/python scripts/prediction/exploratory/34_inspections_eval.py"""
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
from pred_rules import PRED, VAL_END_MI, VAL_START_MI, day_to_mi, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
X = ROOT + "/data/external/fda_dashboard_2026-10-25/"
BOX = ["firm_key", "product_code"]
AS = VAL_START_MI - 12
END = mi_to_day(VAL_END_MI + 1) - 1
EMB = int(os.environ.get("EMB", "180"))
TAG = "" if EMB == 180 else f"_emb{EMB}"

# ---- FEI -> company key ----
sc = pd.read_parquet(PRED / "site_company.parquet")
fei2co = {}
for s_, c_ in zip(sc.site_key, sc.company_key):
    if s_.startswith("F:") and s_[2:].lstrip("0"):
        fei2co.setdefault(s_[2:].lstrip("0"), c_)
co = lambda fei: fei.astype(str).str.lstrip("0").map(fei2co)
ordinal = lambda col: pd.to_datetime(col, errors="coerce").map(lambda t: t.toordinal() if pd.notna(t) else np.nan)

I = pd.read_excel(X + "inspections_classifications.xlsx")
I = I[I["Product Type"].astype(str).str.contains("Device")]
I["company"], I["end"] = co(I["FEI Number"]), ordinal(I["Inspection End Date"])
I["oai"] = I.Classification.astype(str).str.contains("OAI")
I["vai"] = I.Classification.astype(str).str.contains("VAI")
I["cited"] = I["Posted Citations"].astype(str).eq("Yes")
I = I.dropna(subset=["company", "end"]).groupby(["company", "Inspection ID"]).agg(
    end=("end", "first"), oai=("oai", "any"), vai=("vai", "any"), cited=("cited", "any")).reset_index()
C = pd.read_excel(X + "inspections_citations.xlsx")
C = C[C["Program Area"].astype(str).str.contains("Device")]
C["company"], C["end"] = co(C["FEI Number"]), ordinal(C["Inspection End Date"])
cfr = C["Act/CFR Number"].astype(str).str.extract(r"CFR\s+(\d+)\.?(\d+)?")
C["part"], C["sec"] = cfr[0], pd.to_numeric(cfr[1], errors="coerce")
GROUPS = {"capa": ("820", [100]), "complaints": ("820", [198]), "design": ("820", [30]), "production": ("820", [70, 75]),
          "purchasing": ("820", [50]), "nonconforming": ("820", [90]), "management": ("820", [20, 22, 25])}
C["grp"] = "other"
for gname, (part, secs) in GROUPS.items():
    C.loc[(C.part == part) & C.sec.isin(secs), "grp"] = gname
C.loc[C.part == "803", "grp"] = "mdr"
C.loc[C.part == "806", "grp"] = "corrections"
C = C.dropna(subset=["company", "end"])
A = pd.read_excel(X + "compliance_actions.xlsx")
A = A[A["Product Type"].astype(str).str.contains("Device")]
A["company"], A["day"] = co(A["FEI Number"]), ordinal(A["Action Taken Date"])
A = A.dropna(subset=["company", "day"])
print(f"linked: inspections {len(I):,} over {I.company.nunique():,} companies, citations {len(C):,}, actions {len(A):,}; embargo {EMB} d", flush=True)
CG = sorted(C.grp.unique())

# ---- company-month features ----
feats = []
for T in range(2013 * 12 + 6, VAL_END_MI + 1):
    t0 = mi_to_day(T)
    vis_i = I[I.end < t0 - EMB]
    w_i = vis_i[vis_i.end >= t0 - EMB - 730]
    f = w_i.groupby("company").agg(insp24=("end", "size"), oai24=("oai", "sum"), vai24=("vai", "sum"), cited24=("cited", "sum"))
    last = vis_i.groupby("company").end.max()
    f = f.reindex(f.index.union(last.index)).fillna(0)
    f["m_since_insp"] = ((t0 - last) / 30.44).reindex(f.index)
    for col, nm in (("oai", "m_since_oai"), ("cited", "m_since_cited")):
        f[nm] = ((t0 - vis_i[vis_i[col]].groupby("company").end.max()) / 30.44).reindex(f.index)
    vc = C[(C.end < t0 - EMB) & (C.end >= t0 - EMB - 730)]
    f = f.join(vc.groupby(["company", "grp"]).size().unstack(fill_value=0).reindex(columns=CG, fill_value=0).add_prefix("cit_"), how="outer")
    va = A[A.day < t0 - EMB]
    f = f.join(va[va.day >= t0 - EMB - 730].groupby("company").size().rename("wl24"), how="outer")
    f = f.join(((t0 - va.groupby("company").day.max()) / 30.44).rename("m_since_wl"), how="outer")
    f["T"] = T
    feats.append(f.reset_index().rename(columns={"index": "company"}))
F = pd.concat(feats).rename(columns={"company": "firm_key"})
INSP = [c for c in F.columns if c not in ("firm_key", "T")]
print("inspection features:", INSP, flush=True)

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
D = D.merge(F, on=["firm_key", "T"], how="left")
for c in INSP:
    D[c] = D[c].fillna(999 if c.startswith("m_since") else 0)
print(f"device-months {len(D):,}; company inspected (visible, 24 m) {float((D.insp24 > 0).mean()):.1%}", flush=True)
BASE = ["p3", "p12", "p12_max", "growth_max", "prr_max", "new_codes", "n_problems", "vol12", "death12", "injury12", "hist36", "hist60", "months_since_recall"]
SETS = {"counts+history": BASE, "+inspections": BASE + INSP}
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
WH = set(h.res_event_number)
gb = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
lg = lambda: lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=63, min_child_samples=200, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)


def fit_all(tr, y):
    return {f"{n} {tag}": (mk().fit(tr[c], y), c) for tag, c in SETS.items() for n, mk in (("HistGB", gb), ("LightGBM", lg))}


tr = D[(D["T"] >= 2013 * 12) & (D["T"] + 12 <= AS)].copy()
y = label_known_at(tr, rb, cutoff_day=mi_to_day(AS), horizon_days=365)
Mods = fit_all(tr, y)
imp = pd.Series(Mods["LightGBM +inspections"][0].booster_.feature_importance("gain"), index=BASE + INSP).sort_values(ascending=False)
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
Rr.to_csv(S + f"inspections_monthly{TAG}.csv", index=False)

# ---- second list: devices without history, own model ----
nh = (tr.hist36 == 0).values
VB = V[V.hist36 == 0].copy()
VB["shared GB counts"] = V.loc[VB.index, "HistGB counts+history"]
VB["shared GB +inspections"] = V.loc[VB.index, "HistGB +inspections"]
VB["list-B GB counts"] = gb().fit(tr[nh][BASE], y[nh]).predict_proba(VB[BASE])[:, 1]
VB["list-B GB +inspections"] = gb().fit(tr[nh][BASE + INSP], y[nh]).predict_proba(VB[BASE + INSP])[:, 1]
rows = []
for k in (5, 10, 25, 50):
    for nm in ["random", "shared GB counts", "shared GB +inspections", "list-B GB counts", "list-B GB +inspections"]:
        acc = []
        for sd in (range(5) if nm == "random" else [None]):
            if sd is not None:
                VB["random"] = np.random.default_rng(sd).random(len(VB))
            a = top_k_new(VB, nm, k, cooldown_months=12, unit="device")
            cov = event_coverage(a, rb, mi_to_day(VAL_START_MI), END, max_lead_days=365)
            acc.append((summary(cov[~cov.res_event_number.isin(WH)])["caught_share"], alarm_precision(a, 365, END)))
        rows.append({"k_B": k, "list B ranked by": nm, "no-history caught": float(np.mean([x[0] for x in acc])),
                     "precision": float(np.mean([x[1] for x in acc]))})
RB = pd.DataFrame(rows)
print(RB.pivot_table(index="list B ranked by", columns="k_B", values=["no-history caught", "precision"]).round(3).to_string(), flush=True)
RB.to_csv(S + f"inspections_second_list{TAG}.csv", index=False)

# ---- timing check: no-history device-months 2017-2019, recall rate by age of the last visible cited inspection ----
Tm = D[(D["T"] >= AS) & (D["T"] <= VAL_END_MI - 12) & (D.hist36 == 0)].copy()
Tm["y"] = label_known_at(Tm, rb, cutoff_day=mi_to_day(VAL_END_MI + 1) + 400, horizon_days=365).values
age = Tm.m_since_cited
Tm["last cited inspection"] = np.select([age < 12, age < 24, age < 48, age < 999], ["visible, < 12 m old", "12-24 m", "24-48 m", "> 48 m"], "never")
print("\ntiming check (no-history device-months 2017-2019, recalled within 12 m):")
print(Tm.groupby("last cited inspection").y.agg(["size", "mean"]).round(4).to_string())
Tm["vol_q"] = pd.qcut(Tm.vol12.rank(method="first"), 4, labels=["vol q1", "q2", "q3", "q4"])
print(Tm.pivot_table(index="last cited inspection", columns="vol_q", values="y", aggfunc="mean", observed=True).round(4).to_string())

# ---- yearly watch lists ----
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
Y.to_csv(S + f"inspections_yearly{TAG}.csv", index=False)
