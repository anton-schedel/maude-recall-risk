"""EXPLORATORY: more complex predictors on one device-month table (aggregated from panel_D_all), same split as
06_baselines (train 2013-07 .. 2016-12 with labels known at 2017-01, alarms 2017-01 .. 2020-12, recalls 2018-2020):
  1. sklearn HistGB binary (current model family) on device-month features
  2. LightGBM binary
  3. LightGBM ranker (rank_xendcg, one query per month: learns the top of each month's list directly)
  4./5. as 2./3. plus cross-fitted text features (text_crossfit_devmonth.parquet) if present
Fixed hyperparameters (no tuning on validation). Evaluation: device listing, 12 m cooldown, 12 m catch window."""
import os, sys
import numpy as np, pandas as pd
import ctypes, glob
ctypes.CDLL(glob.glob('/Users/antonschedel/Documents/projects/thesis/.venv/lib/python3.9/site-packages/torch/lib/libomp.dylib')[0], mode=ctypes.RTLD_GLOBAL)  # LightGBM needs OpenMP; use torch's copy
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, "/Users/antonschedel/Documents/projects/thesis/scripts/prediction")
from pred_eval import alarm_precision, event_coverage, summary, top_k_new
from pred_rules import PRED, VAL_START_MI, VAL_END_MI, mi_to_day
from replay import label_known_at

S = "/Users/antonschedel/Documents/projects/thesis/data/prediction/exploratory/"
BOX = ["firm_key", "product_code"]; AS = VAL_START_MI - 12; END = mi_to_day(VAL_END_MI + 1) - 1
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
BASE = ["p3", "p12", "p12_max", "growth_max", "prr_max", "new_codes", "n_problems", "vol12", "death12", "injury12", "hist36", "hist60", "months_since_recall"]
TXT = []
if os.path.exists(S + "text_crossfit_devmonth.parquet"):
    T = pd.read_parquet(S + "text_crossfit_devmonth.parquet")
    D = D.merge(T, on=[*BOX, "T"], how="left")
    TXT = [c for c in T.columns if c.startswith("txt_")]
    D[TXT] = D[TXT].fillna(-1)
print("device-months", len(D), "| text features", TXT, flush=True)
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
WH = set(h.res_event_number)


def fit_all(tr, y, feats_sets):
    out = {}
    for tag, F in feats_sets.items():
        out[f"HistGB {tag}"] = ("bin", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[F], y), F)
        out[f"LightGBM {tag}"] = ("bin", lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=63, min_child_samples=200,
                                                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0).fit(tr[F], y), F)
        # LightGBM caps a query at 10,000 rows: split each month at random into sub-lists of <= 5,000 devices
        o = tr.assign(_sub=np.random.default_rng(0).integers(0, 1 << 30, len(tr)))
        o["_q"] = o.groupby("T")._sub.rank(method="first").sub(1).floordiv(5000).astype(int)
        o = o.sort_values(["T", "_q"]); grp = o.groupby(["T", "_q"], sort=False).size().values
        out[f"LightGBM ranker {tag}"] = ("rank", lgb.LGBMRanker(objective="rank_xendcg", n_estimators=500, learning_rate=0.03, num_leaves=63,
                                                                min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                                                verbose=-1, random_state=0).fit(o[F], y.loc[o.index], group=grp), F)
    return out


def score(m, X):
    kind, model, F = m
    return model.predict_proba(X[F])[:, 1] if kind == "bin" else model.predict(X[F])


sets = {"counts+history": BASE}
if TXT:
    sets["counts+history+text"] = BASE + TXT
tr = D[(D["T"] >= 2013 * 12) & (D["T"] + 12 <= AS)].copy()
y = label_known_at(tr, rb, cutoff_day=mi_to_day(AS), horizon_days=365)
M = fit_all(tr, y, sets)
V = D[(D["T"] >= AS) & (D["T"] <= VAL_END_MI)].copy()
for nm, m in M.items():
    V[nm] = score(m, V)
V["recall in the last 36 months"] = V.hist36 + V.vol12 / 1e9
V["random"] = np.random.default_rng(0).random(len(V))
rows = []
for k in (5, 20, 100):
    for nm in ["random", "recall in the last 36 months", *M]:
        a = top_k_new(V, nm, k, cooldown_months=12, unit="device"); prec = alarm_precision(a, 365, END)
        cov = event_coverage(a, rb, mi_to_day(VAL_START_MI), END, max_lead_days=365)
        r = {"k": k, "score": nm, "precision": prec}
        for sp, cc in (("all", cov), ("with history", cov[cov.res_event_number.isin(WH)]), ("no history", cov[~cov.res_event_number.isin(WH)])):
            r[sp] = summary(cc)["caught_share"]
        rows.append(r)
    print("k", k, "done", flush=True)
R = pd.DataFrame(rows); pd.set_option("display.width", 220)
print(R.pivot_table(index="score", columns="k", values=["all", "no history", "precision"]).round(3).to_string())
R.to_csv(S + f"complex_models{'_text' if TXT else ''}.csv", index=False)
# yearly watch list, retrained at each January 1, for the models above
yrows = []
for yr in (2018, 2019, 2020):
    T0 = yr * 12
    trY = D[(D["T"] >= 2013 * 12) & (D["T"] + 12 <= T0)].copy()
    MY = fit_all(trY, label_known_at(trY, rb, cutoff_day=mi_to_day(T0), horizon_days=365), sets)
    X = D[D["T"] == T0 - 1].copy()
    evs = rb[(rb.day_init >= mi_to_day(T0)) & (rb.day_init < mi_to_day(T0 + 12))]
    for nm, m in MY.items():
        X["s"] = score(m, X)
        L = X.sort_values(["s", "vol12", "firm_key", "product_code"], ascending=[False, False, True, True]).reset_index(drop=True)
        L["rank"] = np.arange(len(L))
        best = evs.merge(L[[*BOX, "rank"]], on=BOX).groupby("res_event_number")["rank"].min()
        for N in (100, 500, 1000, 2000):
            yrows.append({"score": nm, "N": N, "events": evs.res_event_number.nunique(), "caught": int((best < N).sum()),
                          "caught_nohist": int(((best < N) & ~best.index.isin(WH)).sum()),
                          "n_nohist": sum(e not in WH for e in evs.res_event_number.unique())})
    print("year", yr, "done", flush=True)
Y = pd.DataFrame(yrows).groupby(["score", "N"])[["events", "caught", "caught_nohist", "n_nohist"]].sum().reset_index()
Y["caught %"] = (100 * Y.caught / Y.events).round(1); Y["no-history %"] = (100 * Y.caught_nohist / Y.n_nohist).round(1)
print(Y.pivot_table(index="score", columns="N", values=["caught %", "no-history %"]).to_string())
Y.to_csv(S + f"complex_models_yearly{'_text' if TXT else ''}.csv", index=False)
