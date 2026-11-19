"""EXPLORATORY (Anton 2026-11-06: "yes, let's do 1 now"). Recall events that had a judge-confirmed warning report before
the list date but were not on the list: did our text features score the warning reports high (aggregation problem)
or low (reader problem)? Design and decision rule: baselines section 30.
List = final design (two side models, monthly ranked, N = 2,000, as 66). Report-level scores of the warning reports:
precursor text score (TF-IDF + LR as 18, cross-fitted by box, trained on precursor_cutoff2017), manufacturer reader
p_confirmed (44), matcher max_sim (29), as percentiles among reports received in the same year. Device level: within
side-and-month percentiles of the text features and of the side model's score at the list.
Usage: .venv/bin/python scripts/prediction/exploratory/69_warned_missed.py"""
import ctypes
import glob
import hashlib
import sys

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
ctypes.CDLL(glob.glob(ROOT + "/.venv/lib/python3.9/site-packages/torch/lib/libomp.dylib")[0], mode=ctypes.RTLD_GLOBAL)
import lightgbm as lgb  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402
from wl_features import BOX, TRAIN_START, known_label, load  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
H, N, START = 365, 2000, 2013 * 12 + 6
TEXT_FEATS = ["txt_max12", "txt_nhigh12", "a_confirmed_n12"]   # c_match_max, b_em12 removed with their families (review 2026-11-09)
rng = np.random.default_rng(0)
D, COLS = load()
D["has_hist"] = D.hist36 > 0
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number").drop_duplicates(["res_event_number", *BOX])
J = pd.concat([pd.read_csv(S + f, dtype={"res_event_number": str, "mdr_report_key": str}) for f in
               ("judge_confirmed_pairs_core_t1t3.csv.gz", "judge_confirmed_pairs_core_t4_snapshot_2026-11-02.csv.gz")])
J["day"] = pd.to_numeric(J.day, errors="coerce")
mk = lambda: lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, random_state=0)

# ---------------------------------------------------------------- list (as 66, monthly ranked) and events
EV, DEV = [], []
for yr in (2017, 2018, 2019):
    T0 = yr * 12
    tr = D[(D["T"] >= START) & (D["T"] + 13 <= T0)]
    y = known_label(tr, rb, T0, H)
    XA = D[(D["T"] >= T0 - 1) & (D["T"] <= T0 + 10)].copy()
    XA["p"] = np.nan
    for h in (True, False):
        m = tr.has_hist.values == h
        XA.loc[XA.has_hist == h, "p"] = mk().fit(tr.loc[m, COLS], y[m]).predict_proba(XA.loc[XA.has_hist == h, COLS])[:, 1]
    XA["list_mi"] = XA["T"] + 1
    J0 = XA[XA["T"] == T0 - 1]
    nn = round(N * J0.p[~J0.has_hist].sum() / J0.p.sum())
    slots = np.where(XA.has_hist, N - nn, nn)
    XA["r"] = XA.groupby(["T", "has_hist"]).p.rank(ascending=False, method="first")
    XA["on"] = XA.r <= slots
    for c in ["p", *TEXT_FEATS]:      # percentile within side and month (100 = highest)
        XA[f"pct_{c}"] = 100 * XA.groupby(["T", "has_hist"])[c].rank(pct=True)
    ev = rb[(rb.day_init >= mi_to_day(T0)) & (rb.day_init < mi_to_day(T0 + 12))].copy()
    ev["init_mi"] = ev.day_init.map(day_to_mi)
    keep = [*BOX, "list_mi", "has_hist", "on", "p", "r", *[f"pct_{c}" for c in ["p", *TEXT_FEATS]]]
    e = ev.merge(XA[keep], left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])
    e = e.sort_values("p", ascending=False)
    per = e.groupby("res_event_number").agg(caught=("on", "any")).join(e.drop_duplicates("res_event_number").set_index("res_event_number")
                                                                        [[*BOX, "init_mi", "has_hist", "r", *[f"pct_{c}" for c in ["p", *TEXT_FEATS]]]])
    per["cohort"] = yr
    EV.append(per.reset_index())
    rec_boxes = set(map(tuple, ev[BOX].values))
    nr = XA[~pd.Series(list(map(tuple, XA[BOX].values)), index=XA.index).isin(rec_boxes)]
    DEV.append(nr.sample(20000, random_state=yr)[["has_hist", *[f"pct_{c}" for c in ["p", *TEXT_FEATS]]]].assign(cohort=yr))
    print(yr, "events", len(per), "caught", int(per.caught.sum()), flush=True)
E = pd.concat(EV, ignore_index=True)
NR = pd.concat(DEV, ignore_index=True)

# ---------------------------------------------------------------- warning reports before the list of the initiation month
W = J.merge(E[["res_event_number", "init_mi", "caught", "has_hist", "cohort", *BOX]], on="res_event_number")
W = W[W.day < W.init_mi.map(mi_to_day)].copy()
W["age_m"] = (W.init_mi.map(mi_to_day) - W.day) / 30.44
E["warned"] = E.res_event_number.isin(W.res_event_number)
E["group"] = np.select([E.caught & E.warned, E.caught, E.warned], ["caught, warned", "caught, no warning", "missed, warned"], "missed, no warning")
W["group"] = W.res_event_number.map(E.set_index("res_event_number").group)
fk = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]]
rep = pd.concat(pd.read_parquet(f, columns=["mdr_report_key", "day_received", "product_code", "mfr_n"])
                for f in sorted((PRED / "reports").glob("*.parquet")) if 2012 <= int(f.name[:4]) <= 2020)
rep = rep[rep.product_code != ""].merge(fk, on="mfr_n").drop(columns="mfr_n")
rep["mdr_report_key"] = rep.mdr_report_key.astype(str)
rep["year"] = rep.day_received.map(day_to_mi) // 12
rbox = rep.set_index("mdr_report_key")[BOX]
W["own_box"] = [rbox.loc[k].tolist() == [f, c] if k in rbox.index else False for k, f, c in zip(W.mdr_report_key, W.firm_key, W.product_code)]
W["year"] = W.mdr_report_key.map(rep.set_index("mdr_report_key").year)

# ---------------------------------------------------------------- report-level scores
fold = lambda f, c: int(hashlib.md5(f"{f}|{c}".encode()).hexdigest(), 16) % 2
REF = rep[rep.year.between(2014, 2019)].groupby("year", group_keys=False).apply(lambda g: g.sample(min(len(g), 30000), random_state=1))
need = pd.concat([REF[["mdr_report_key", *BOX, "day_received"]],
                  rep[rep.mdr_report_key.isin(set(W.mdr_report_key))][["mdr_report_key", *BOX, "day_received"]]]).drop_duplicates("mdr_report_key")
need["fold"] = [fold(a, b) for a, b in zip(need.firm_key, need.product_code)]
trp = pd.read_parquet(PRED / "train" / "precursor_cutoff2017.parquet")
trp["mdr_report_key"] = trp.mdr_report_key.astype(str)
trp = trp.merge(rep[["mdr_report_key", *BOX]], on="mdr_report_key")
trp["fold"] = [fold(a, b) for a, b in zip(trp.firm_key, trp.product_code)]
models = {}
for f in (0, 1):
    d = trp[trp.fold != f]
    vec = TfidfVectorizer(min_df=5, max_features=300000, ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
    models[f] = (vec, LogisticRegression(C=2.0, max_iter=3000).fit(vec.fit_transform(d.text), d.label))
    print(f"precursor model fold {f}: {len(d):,} training reports", flush=True)
parts, nk = [], need.set_index("mdr_report_key")
for fpath in sorted((PRED / "texts").glob("*.parquet")):
    if not 2012 <= int(fpath.name[:4]) <= 2020:
        continue
    t = pd.read_parquet(fpath)
    t["mdr_report_key"] = t.mdr_report_key.astype(str)
    t = t[t.mdr_report_key.isin(nk.index)].merge(need[["mdr_report_key", "day_received", "fold"]], on="mdr_report_key")
    t = t[t.day <= t.day_received].sort_values(["mdr_report_key", "kind", "seq"])      # text visible at receipt
    if t.empty:
        continue
    v = t.groupby("mdr_report_key").agg(text=("text", " ".join), fold=("fold", "first")).reset_index()
    v["s_text"] = np.nan
    for f in (0, 1):
        m = v.fold == f
        if m.any():
            vec, lr = models[f]
            v.loc[m, "s_text"] = lr.predict_proba(vec.transform(v.text[m]))[:, 1]
    parts.append(v[["mdr_report_key", "s_text"]])
SC = pd.concat(parts)
mfr = pd.read_parquet(S + "mfr_scores.parquet", columns=["mdr_report_key", "p_confirmed"])
mfr["mdr_report_key"] = mfr.mdr_report_key.astype(str)
mat = pd.read_parquet(S + "matcher_scores.parquet", columns=["mdr_report_key", "max_sim"])
mat["mdr_report_key"] = mat.mdr_report_key.astype(str)
SC = SC.merge(mfr, on="mdr_report_key", how="outer").merge(mat, on="mdr_report_key", how="outer")
SC = SC.merge(rep[["mdr_report_key", "year"]], on="mdr_report_key")
ref = SC[SC.mdr_report_key.isin(set(REF.mdr_report_key))]


def pct(col, vals, years):
    """Percentile of each value among the reference reports of the same year (100 = highest)."""
    out = np.full(len(vals), np.nan)
    for yv in np.unique(years[~np.isnan(years)]):
        r = np.sort(ref[(ref.year == yv)][col].dropna().values)
        m = (years == yv) & ~np.isnan(vals)
        if len(r):
            out[m] = 100 * np.searchsorted(r, vals[m], side="right") / len(r)
    return out


W = W.merge(SC.drop(columns="year"), on="mdr_report_key", how="left")
for c in ("s_text", "p_confirmed", "max_sim"):
    W[f"pct_{c}"] = pct(c, W[c].values.astype(float), W.year.values.astype(float))
# per event: the best-scored warning report (the strongest evidence the reader could have seen) and the newest one
B = W.groupby("res_event_number").agg(group=("group", "first"), has_hist=("has_hist", "first"), n_warn=("mdr_report_key", "nunique"),
                                      newest_age_m=("age_m", "min"), best_pct_text=("pct_s_text", "max"),
                                      best_pct_mfr=("pct_p_confirmed", "max"), best_pct_match=("pct_max_sim", "max"),
                                      own_box=("own_box", "any"))
B.to_parquet(S + "warned_missed_events.parquet")
pd.set_option("display.width", 240)
print("\nevent groups (pooled 2017-2019):", E.group.value_counts().to_dict())
print("\nwarning reports, per event: best percentile of each reader (100 = highest among reports of the same year), median")
print(B.groupby("group")[["best_pct_text", "best_pct_mfr", "best_pct_match"]].median().round(1).to_string())
print("\nshare of events whose best warning report is in the top 10% / top 30% of the precursor text score")
print(B.assign(top10=B.best_pct_text >= 90, top30=B.best_pct_text >= 70).groupby("group")[["top10", "top30"]].mean().round(3).to_string())
print("\nwarnings: number per event, age of the newest at the list date (months), newest older than 12 months, in the recall's own box")
print(B.assign(old=B.newest_age_m > 12).groupby("group").agg(n_warn=("n_warn", "median"), newest_age=("newest_age_m", "median"),
                                                            older_12m=("old", "mean"), own_box=("own_box", "mean")).round(2).to_string())
print("\ndevice level at the list: median percentile within side and month (non-recalled devices for reference)")
dl = E.groupby("group")[[f"pct_{c}" for c in ["p", *TEXT_FEATS]]].median()
dl.loc["non-recalled devices"] = NR[[f"pct_{c}" for c in ["p", *TEXT_FEATS]]].median()
print(dl.round(1).to_string())
print("\nby side, warned-missed vs caught-warned (median best precursor percentile / device pct_p)")
print(B.join(E.set_index("res_event_number")[["pct_p"]]).groupby(["has_hist", "group"])[["best_pct_text", "pct_p"]].median().round(1).to_string())
