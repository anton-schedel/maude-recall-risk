"""EXPLORATORY (watch-list iteration): which feature families lift the 24-month watch list for devices WITHOUT recall history?
List on January 1 of 2017 (development cohort: all choices are made here), 2018 and 2019 (confirmation; 2019 + 24 months
ends 2020-12, test years untouched). Universe: devices without a recall public in the last 36 months at the list date.
Hit: a recall of the device initiated within 24 months. Models trained on no-history device-months whose 24-month label is
known at the list date. Families from 52_feat_cache.py; sets: counts, counts + one family, all, all minus one family.
Metrics: share of the cohort's recalls whose device is on the top-N list, share of listed devices recalled, ratio to
random (5 seeds). Target: >= 1.5x the counts list, stable in 2018 and 2019.
UNIV=hist (2026-10-30): the same list for devices WITH a recall public in the last 36 months instead (trained on them
unless TRAIN_ALL=1), with the baseline "rule: most reports" (history devices ranked by reports in the last 12 months);
NS sets the list sizes. Family "rhist" (58) = details of the own recall history.
Usage: [UNIV=hist] [NS=100,250,500,1000] [MODELS=HistGB,LightGBM] [SETS=...] .venv/bin/python scripts/prediction/exploratory/53_watchlist_harness.py"""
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
from pred_rules import PRED, mi_to_day  # noqa: E402
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
from wl_features import TRAIN_START, known_label, load  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
BOX = ["firm_key", "product_code"]
H = 730
D, BASE0, FAM = load(fam=True)               # shared loader (time convention and removed families: see wl_features)
TRAIN_ALL = os.environ.get("TRAIN_ALL") == "1"   # train on all devices (history as features), list only the universe
UNIV = os.environ.get("UNIV", "nohist")
in_univ = (lambda d: d.hist36 > 0) if UNIV == "hist" else (lambda d: d.hist36 == 0)
if not TRAIN_ALL:
    D = D[in_univ(D)].copy()             # the list only ever looks at devices of its universe
NS = [int(n) for n in os.environ.get("NS", "250,500,1000,2000").split(",")]
BASE = [c for c in BASE0 if c != "hist36" or TRAIN_ALL or UNIV == "hist"]
print("families:", {k: len(v) for k, v in FAM.items()}, "| device-months", f"{len(D):,}", flush=True)
ALL = BASE + [c for v in FAM.values() for c in v]
SETS = {"counts": BASE}
SETS.update({f"+{k}": BASE + v for k, v in FAM.items()})
SETS["all"] = ALL
SETS.update({f"all -{k}": [c for c in ALL if c not in v] for k, v in FAM.items()})
RAW = ["extra", "long", "code", "company", "insp"]          # in the public data: anyone could build these
JUDGE = ["text", "mfr"]                                     # exist only through the judge run / distilled LLM readers
# (contag and emerg were removed after the review of 2026-11-09: future information in their inputs)
SETS["raw only"] = BASE + [c for k in RAW for c in FAM[k]]
SETS["raw + judge-derived"] = ALL
SETS["counts + judge-derived"] = BASE + [c for k in JUDGE for c in FAM[k]]
SETS["raw + clear"] = SETS["raw only"] + FAM["clear"]          # clear = 510(k)/PMA clearances (57), public but not in MAUDE
SETS["raw + judge-derived"] = [c for c in ALL if c not in FAM["clear"]]
if os.environ.get("SETS"):
    SETS = {k: v for k, v in SETS.items() if k in os.environ["SETS"].split(",")}
MODELS = os.environ.get("MODELS", "HistGB,LightGBM").split(",")
mk = {"HistGB": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0),
      "LightGBM": lambda: lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                                             subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, random_state=0)}
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
rows, imps = [], {}
for yr in (2017, 2018, 2019):
    T0 = yr * 12
    tr = D[(D["T"] >= TRAIN_START) & (D["T"] + 25 <= T0)]
    y = known_label(tr, rb, T0, H)
    X = D[(D["T"] == T0 - 1) & in_univ(D)].copy()
    evs = rb[(rb.day_init >= mi_to_day(T0)) & (rb.day_init < mi_to_day(T0) + H)].merge(X[BOX], on=BOX)
    n_ev = evs.res_event_number.nunique()
    recalled = set(map(tuple, evs[BOX].values))
    scores = {}
    for sd in range(5):
        scores[f"random{sd}"] = np.random.default_rng(sd).random(len(X))
    scores["rule: most reports"] = (X.vol12 + X.p12 * 1e-6).values
    for sname, cols in SETS.items():
        for m in MODELS:
            model = mk[m]().fit(tr[cols], y)
            scores[f"{m}|{sname}"] = model.predict_proba(X[cols])[:, 1]
            if m == "LightGBM" and sname == "all" and yr == 2017:
                imps = pd.Series(model.booster_.feature_importance("gain"), index=cols)
    for a_, b_ in (("HistGB|all", "LightGBM|all"), ("HistGB|all -mfr", "LightGBM|all -mfr")):
        if a_ in scores and b_ in scores:   # rank average of the two model families
            scores[f"ensemble|{a_.split('|')[1]}"] = pd.Series(scores[a_]).rank().values + pd.Series(scores[b_]).rank().values
    for nm, s in scores.items():
        L = X.assign(s=s).sort_values(["s", "vol12"], ascending=False)
        for N in NS:
            lb = set(map(tuple, L.head(N)[BOX].values))
            rows.append({"cohort": yr, "score": "random" if nm.startswith("random") else nm, "N": N,
                         "caught": evs[[tuple(b) in lb for b in evs[BOX].values]].res_event_number.nunique() / n_ev,
                         "listed_recalled": len(lb & recalled) / N})
    print(f"cohort {yr}: devices {len(X):,}, recalls {n_ev}, training rows {len(tr):,} (positive {y.mean():.2%})", flush=True)
R = pd.DataFrame(rows).groupby(["cohort", "score", "N"])[["caught", "listed_recalled"]].mean().reset_index()
R.to_csv(S + f"watchlist_harness{os.environ.get('TAG', '')}.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
piv = R.pivot_table(index="score", columns=["N", "cohort"], values="caught")
base = piv.loc[[i for i in piv.index if i.endswith("|counts")]].mean()
print("\ncaught share by cohort (2017 = development); rows sorted by mean over N = 250..1000 in 2017")
key = piv[[c for c in piv.columns if c[1] == 2017 and c[0] <= 1000]].mean(axis=1).sort_values(ascending=False)
print(piv.loc[key.index].round(3).to_string())
if len(imps):
    fam_of = {c: k for k, v in FAM.items() for c in v}
    g = (imps / imps.sum()).groupby(lambda c: fam_of.get(c, "counts/history")).sum().sort_values(ascending=False)
    print("\nLightGBM all (2017) gain share by family:\n" + g.round(3).to_string())
