"""EXPLORATORY (P1): do the MAUDE fields the count models leave out add anything? Same device-month table, split,
models and evaluation as 19_complex_models (train 2013-07 .. 2016-12 with labels known at 2017-01, alarms 2017-01 ..
2020-12, recalls 2018-2020; device listing, 12 m cooldown, 12 m window; yearly top lists retrained each January 1).
Extra features per device and month T from the reports VISIBLE before T (receipt day if no follow-up, else the last
follow-up: rule D for problem codes, applied to every extra field), window [T-12, T):
  shares of reports with: FDA-requested report type, source foreign / consumer / health professional / literature /
  study / user facility / voluntary, US reporter, physician / patient reporter, lay operator, device returned,
  evaluated by the manufacturer, manufacturer narrative present, reprocessed device, patient outcome hospitalization /
  required intervention / life threatening / disability; counts of serious outcomes and FDA-requested reports; mean
  event-to-receipt lag; lot and model concentration (top lot / model share, distinct lots / models); spike of the
  last 3 months against the device's own previous 24 months (rate above its own norm, as in Jones et al. ESV).
Bar fixed beforehand: +2 pp at k = 20 or on the yearly top list, or >= 2x random on recalls without history.
Usage: .venv/bin/python scripts/prediction/exploratory/25_extra_fields_eval.py"""
import ctypes
import glob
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
BOX = ["firm_key", "product_code"]
AS = VAL_START_MI - 12
END = mi_to_day(VAL_END_MI + 1) - 1
FLAGS = ["fda_req", "src_foreign", "src_consumer", "src_hp", "src_lit", "src_study", "src_userfac", "src_voluntary", "rep_us",
         "occ_physician", "occ_patient", "op_lay", "returned", "evaluated", "mfr_narr", "reprocessed",
         "out_hosp", "out_reqint", "out_lifethr", "out_disab"]

# ---- reports with their box and visibility month ----
cols = ["mdr_report_key", "day_received", "day_last", "n_suppl", "product_code", "mfr_n"]
R = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(str(PRED / "reports" / "*.parquet")))])
R = R.merge(pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]], on="mfr_n", how="inner")
R = R[R.product_code != ""]
vis = R.day_received.where(R.n_suppl == 0, R.day_last)
months = {d: day_to_mi(d) for d in np.unique(vis)}
R["mi"] = vis.map(months).astype(int)
R = R[(R.mi >= 2010 * 12) & (R.mi <= VAL_END_MI)].drop(columns=["day_received", "day_last", "n_suppl", "mfr_n"])
X = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(S + "extra_fields/*.parquet"))]).drop_duplicates("mdr_report_key")
R = R.merge(X, on="mdr_report_key", how="left")
print(f"reports with a box 2010..2020: {len(R):,}; with extra fields: {R.fda_req.notna().mean():.1%}", flush=True)
R[FLAGS] = R[FLAGS].fillna(0).astype(np.int8)
R["lag_known"] = (R.lag_days.fillna(-1) >= 0).astype(np.int8)
R["lag_sum"] = R.lag_days.where(R.lag_known == 1, 0).fillna(0)
R["serious"] = ((R.out_hosp + R.out_lifethr + R.out_disab) > 0).astype(np.int8)

# ---- monthly box sums -> rolling 12-month windows ending before T ----
M = R.groupby([*BOX, "mi"]).agg(n=("mdr_report_key", "size"), **{f: (f, "sum") for f in FLAGS + ["serious", "lag_known", "lag_sum"]}).reset_index()
boxes = M[BOX].drop_duplicates().reset_index(drop=True)
boxes["b"] = np.arange(len(boxes))
M = M.merge(boxes, on=BOX)
mi0, mi1 = 2010 * 12, VAL_END_MI + 1
grid = np.zeros((len(boxes), mi1 - mi0 + 1, len(FLAGS) + 4), dtype=np.float64)
vals = ["n", *FLAGS, "serious", "lag_known", "lag_sum"]
grid[M.b.values, M.mi.values - mi0 + 1, :] = M[vals].values
cs = grid.cumsum(axis=1)                                  # cs[:, t - mi0 + 1] = sum over months < t + 1
del grid


def window(T, a, b):
    """sums over months [T + a, T + b) per box (columns = vals)"""
    return cs[:, T + b - mi0] - cs[:, max(T + a - mi0, 0)]


# lot / model concentration over [T-12, T)
L = R[R.lot != ""].groupby([*BOX, "lot", "mi"]).size().rename("c").reset_index().merge(boxes, on=BOX)
Mo = R[R.model != ""].groupby([*BOX, "model", "mi"]).size().rename("c").reset_index().merge(boxes, on=BOX)
del R
Tmin = 2013 * 12 + 6
feats = []
for T in range(Tmin, VAL_END_MI + 1):
    w = window(T, -12, 0)
    n12 = w[:, 0]
    f = pd.DataFrame({"b": boxes.b.values, "T": T})
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, c in enumerate(FLAGS):
            f["sh_" + c] = np.where(n12 > 0, w[:, 1 + i] / n12, -1)
        f["n_serious12"] = w[:, 1 + len(FLAGS)]
        f["n_fda_req12"] = w[:, 1 + FLAGS.index("fda_req")]
        f["lag_mean12"] = np.where(w[:, -2] > 0, w[:, -1] / w[:, -2], -1)
        rate3 = window(T, -3, 0)[:, 0] / 3
        base = window(T, -27, -3)[:, 0] / 24
        f["spike3"] = (rate3 - base) / np.sqrt(base + 1)
    for tab, key, tag in ((L, "lot", "lot"), (Mo, "model", "model")):
        q = tab[(tab.mi >= T - 12) & (tab.mi < T)].groupby(["b", key]).c.sum().reset_index()
        g = q.groupby("b").c.agg(["max", "sum", "size"])
        f[f"{tag}_top_share"] = f.b.map(g["max"] / g["sum"]).fillna(-1)
        f[f"{tag}_top_n"] = f.b.map(g["max"]).fillna(0)
        f[f"n_{tag}s12"] = f.b.map(g["size"]).fillna(0)
    feats.append(f[n12 > 0])
F = pd.concat(feats).merge(boxes, on="b").drop(columns="b")
EXTRA = [c for c in F.columns if c not in (*BOX, "T")]
print("extra features:", len(EXTRA), EXTRA, flush=True)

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
    D[c] = D[c].fillna(0 if c.startswith(("n_", "spike")) or c.endswith("_top_n") else -1)
print(f"device-months {len(D):,}; with extra features {D.sh_fda_req.ge(0).mean():.1%}", flush=True)
BASE = ["p3", "p12", "p12_max", "growth_max", "prr_max", "new_codes", "n_problems", "vol12", "death12", "injury12", "hist36", "hist60", "months_since_recall"]
SETS = {"counts+history": BASE, "counts+history+extra fields": BASE + EXTRA}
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
lg = Mods["LightGBM counts+history+extra fields"][0]
imp = pd.Series(lg.booster_.feature_importance("gain"), index=BASE + EXTRA).sort_values(ascending=False)
print("LightGBM gain importance (share):\n" + (imp / imp.sum()).round(3).head(20).to_string(), flush=True)
V = D[(D["T"] >= AS) & (D["T"] <= VAL_END_MI)].copy()
for nm, (m, c) in Mods.items():
    V[nm] = m.predict_proba(V[c])[:, 1]
V["recall in the last 36 months"] = V.hist36 + V.vol12 / 1e9
rows = []
for k in (5, 20, 100):
    for nm in ["recall in the last 36 months", *Mods]:
        a = top_k_new(V, nm, k, cooldown_months=12, unit="device")
        cov = event_coverage(a, rb, mi_to_day(VAL_START_MI), END, max_lead_days=365)
        r = {"k": k, "score": nm, "precision": alarm_precision(a, 365, END)}
        for sp, cc in (("all", cov), ("with history", cov[cov.res_event_number.isin(WH)]), ("no history", cov[~cov.res_event_number.isin(WH)])):
            r[sp] = summary(cc)["caught_share"]
        rows.append(r)
Rr = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(Rr.pivot_table(index="score", columns="k", values=["all", "no history", "precision"]).round(3).to_string(), flush=True)
Rr.to_csv(S + "extra_fields_monthly.csv", index=False)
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
Y.to_csv(S + "extra_fields_yearly.csv", index=False)
