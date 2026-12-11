"""EXPLORATORY: cross-fitted precursor text score for every report received 2013-01 .. 2020-12 (the report stream starts 2013-01) (text at receipt).
Two TF-IDF + LR models trained on train/precursor_cutoff2017.parquet (07 at cutoff 2017-01-01, labels known then;
rebuilt 2026-10-30 on the final judge labels, before that a 10-14 snapshot copy), split by device box (hash of
company + product code): each report is scored by the model that never saw its box, so the score can be used as a
feature in training months as well as validation months without in-sample leakage. Output: device-month features.
Since the code review of 2026-11-09 the models are trained on the text visible at receipt, the same text they score
(07 stores all text visible by the cutoff, including later follow-ups and manufacturer narratives; training on that
and scoring receipt text was inconsistent). Also writes feat_cache/text.parquet (the family the loader reads)."""
import hashlib
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from pred_rules import PRED, VAL_END_MI, day_to_mi, mi_to_day  # noqa: E402

S = str(__import__("pathlib").Path(__file__).resolve().parents[3] / "data" / "prediction" / "exploratory") + "/"
BOX = ["firm_key", "product_code"]
t0 = time.time()
log = lambda *a: print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)
fold = lambda f, c: int(hashlib.md5(f"{f}|{c}".encode()).hexdigest(), 16) % 2

# 1. reports with their device box and fold (the half of the device boxes a report belongs to)
fk = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]]
FROM, TO = mi_to_day(2012 * 12 + 6), mi_to_day(2021 * 12) - 1
rep = pd.concat(pd.read_parquet(f, columns=["mdr_report_key", "day_received", "product_code", "mfr_n"])
                for f in sorted((PRED / "reports").glob("*.parquet")) if 2012 <= int(f.name[:4]) <= 2021)
rep = rep[(rep.day_received >= FROM) & (rep.day_received <= TO) & (rep.product_code != "")].merge(fk, on="mfr_n").drop(columns="mfr_n")
rep["fold"] = [fold(a, b) for a, b in zip(rep.firm_key, rep.product_code)]

# 2. training set (labels known on 2017-01-01) with the text that was visible when the report was received
tr = pd.read_parquet(PRED / "train" / "precursor_cutoff2017.parquet").merge(rep[["mdr_report_key", "fold"]], on="mdr_report_key")
need, got = set(tr.mdr_report_key), []
for fpath in sorted((PRED / "texts").glob("*.parquet")):       # training text = text visible at receipt
    if not 2012 <= int(fpath.name[:4]) <= 2017:
        continue
    t = pd.read_parquet(fpath)
    t = t[t.mdr_report_key.isin(need)].merge(rep[["mdr_report_key", "day_received"]], on="mdr_report_key")
    t = t[t.day <= t.day_received].sort_values(["mdr_report_key", "kind", "seq"])
    got.append(t.groupby("mdr_report_key").text.apply(" ".join))
n0 = len(tr)
tr = tr.drop(columns="text").merge(pd.concat(got).rename("text"), left_on="mdr_report_key", right_index=True)
log(f"training text at receipt: {len(tr):,} of {n0:,} training reports have text at receipt")

# 3. two models: the model for fold f is trained on the other fold, so it never saw the boxes it scores
models = {}
for f in (0, 1):
    d = tr[tr.fold != f]
    vec = TfidfVectorizer(min_df=5, max_features=300000, ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
    lr = LogisticRegression(C=2.0, max_iter=3000).fit(vec.fit_transform(d.text), d.label)
    models[f] = (vec, lr)
    log(f"model for fold {f}: trained on {len(d):,} reports of the other fold")

# 4. score every report 2012-07 .. 2020-12 by the model that never saw its box
keys = rep.set_index("mdr_report_key")
parts = []
for fpath in sorted((PRED / "texts").glob("*.parquet")):
    if not 2012 <= int(fpath.name[:4]) <= 2021:
        continue
    t = pd.read_parquet(fpath)
    t = t[t.mdr_report_key.isin(keys.index)]
    if t.empty:
        continue
    t = t.merge(rep[["mdr_report_key", "day_received", "fold"]], on="mdr_report_key")
    t = t[t.day <= t.day_received].sort_values(["mdr_report_key", "kind", "seq"])       # text visible at receipt
    v = t.groupby("mdr_report_key").agg(text=("text", " ".join), fold=("fold", "first")).reset_index()
    v["score"] = np.nan
    for f in (0, 1):
        m = v.fold == f
        if m.any():
            vec, lr = models[f]
            v.loc[m, "score"] = lr.predict_proba(vec.transform(v.text[m]))[:, 1]
    parts.append(v[["mdr_report_key", "score"]])
log("scored")

# 5. device-month features: scores of the reports received in the 3 and 12 months before month T
sc = pd.concat(parts).merge(rep[["mdr_report_key", "day_received", *BOX]], on="mdr_report_key")
sc["mi"] = [day_to_mi(d) for d in sc.day_received]
hi = float(np.quantile(sc[sc.mi < 2016 * 12].score, 0.99))    # "high" = top 1% of the scores before 2016
sc["high"] = (sc.score >= hi).astype(int)
g = sc.groupby([*BOX, "mi"]).agg(smax=("score", "max"), ssum=("score", "sum"), n=("score", "size"), nhigh=("high", "sum")).reset_index()
out = []
for w in (3, 12):
    r = pd.concat([g.assign(T=g.mi + s) for s in range(1, w + 1)])                     # months T-w .. T-1 (before T)
    a = r.groupby([*BOX, "T"]).agg(mx=("smax", "max"), sm=("ssum", "sum"), n=("n", "sum"), nh=("nhigh", "sum")).reset_index()
    a[f"txt_max{w}"], a[f"txt_mean{w}"] = a.mx, a.sm / a.n
    a[f"txt_nhigh{w}"], a[f"txt_sharehigh{w}"] = a.nh, a.nh / a.n
    out.append(a[[*BOX, "T", f"txt_max{w}", f"txt_mean{w}", f"txt_nhigh{w}", f"txt_sharehigh{w}"]])
F = out[0].merge(out[1], on=[*BOX, "T"], how="outer")
F.to_parquet(S + "text_crossfit_devmonth.parquet", index=False)
F[(F["T"] >= 2013 * 12 + 6) & (F["T"] <= VAL_END_MI)].to_parquet(S + "feat_cache/text.parquet", index=False)
log(f"device-month text features {len(F):,}; high threshold {hi:.3f}")
