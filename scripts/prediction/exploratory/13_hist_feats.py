"""EXPLORATORY: richer recall-history features for the follow-up recalls, all known at month T (recalls public
before T), on the all-boxes panel (panel_D_all), evaluated as 06_baselines (device listing, 12 m cooldown) and as a
yearly watch list. No hand-made category lists: root causes enter as the raw FDA category (top 20 by frequency
in the training years, rest pooled), as a categorical feature."""
import io, json, sys, zipfile
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, "/Users/antonschedel/Documents/projects/thesis/scripts/prediction")
from pred_eval import alarm_precision, event_coverage, summary, top_k_new
from pred_rules import FREEZE, PRED, VAL_START_MI, VAL_END_MI, mi_to_day, day_to_mi, ymd_to_day
from replay import label_known_at

OUT = "/Users/antonschedel/Documents/projects/thesis/data/prediction/exploratory/"
BOX = ["firm_key", "product_code"]; AS = VAL_START_MI - 12; END = mi_to_day(VAL_END_MI + 1) - 1
rec = pd.read_parquet(PRED / "recalls.parquet")
with zipfile.ZipFile(FREEZE / "raw_bulk" / "device-recall.json.zip") as zf, zf.open(zf.namelist()[0]) as fh:
    R = json.load(io.TextIOWrapper(fh, encoding="utf-8"))["results"]
raw = pd.DataFrame({"res_event_number": [r["res_event_number"] for r in R],
                    "term": [ymd_to_day(r.get("event_date_terminated")) for r in R]})
ev = raw.groupby("res_event_number").agg(n_products=("term", "size"), term=("term", lambda s: s.max() if s.notna().all() else np.nan)).reset_index()
rec = rec.merge(ev, on="res_event_number", how="left")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public", "cls", "root_cause", "n_products", "term"]], on="res_event_number")
rb["pmi"] = rb.day_public.map(day_to_mi)
top_roots = rb[rb.day_public < mi_to_day(AS)].root_cause.value_counts().index[:20]
rb["root_cat"] = pd.Categorical(rb.root_cause.where(rb.root_cause.isin(top_roots), "other"))
rb["cls_num"] = rb.cls.map({"Class I": 1, "Class II": 2, "Class III": 3}).fillna(2)
dev = pd.read_parquet(PRED / "box_dev_D.parquet")[[*BOX, "mi", "n"]]


def hist_feats(D):
    t = D[[*BOX, "T"]].drop_duplicates().sort_values("T").reset_index(drop=True)
    u = rb.drop_duplicates(["res_event_number", *BOX])
    for w in (12, 36, 60, 600):
        x = pd.concat([u[[*BOX, "pmi"]].assign(T=u.pmi + s, c1=(u.cls_num == 1).astype(int)) for s in range(1, w + 1)]) if w < 600 else None
        if w == 600:      # ever: cumulative via asof on sorted public months
            c = u.sort_values("pmi").assign(one=1); c["cum"] = c.groupby(BOX).one.cumsum()
            m = pd.merge_asof(t.assign(Tq=t["T"] - 1).sort_values("Tq"), c[[*BOX, "pmi", "cum"]].sort_values("pmi"),
                              left_on="Tq", right_on="pmi", by=BOX, direction="backward")
            t = t.merge(m[[*BOX, "T", "cum"]].rename(columns={"cum": "h_ever"}), on=[*BOX, "T"], how="left")
            continue
        g = x.groupby([*BOX, "T"]).agg(n=("pmi", "size"), c1=("c1", "sum")).reset_index()
        t = t.merge(g.rename(columns={"n": f"h_n{w}", "c1": f"h_classI{w}"}), on=[*BOX, "T"], how="left")
    # the last recall public before T: class, root cause, size, open at T, months since initiation
    last = u.sort_values("pmi")[[*BOX, "pmi", "cls_num", "root_cat", "n_products", "term", "day_init"]]
    m = pd.merge_asof(t.assign(Tq=t["T"] - 1).sort_values("Tq"), last.sort_values("pmi"), left_on="Tq", right_on="pmi", by=BOX, direction="backward")
    t0 = m["T"].map(mi_to_day)
    m["last_open"] = np.where(m.pmi.isna(), -1, ((m.term.isna()) | (m.term >= t0)).astype(int))   # termination known by T
    m["months_since_init"] = np.where(m.pmi.isna(), 999, (t0 - m.day_init) / 30.44)
    m["last_n_products"] = np.log1p(m.n_products.fillna(0))
    m = m.rename(columns={"cls_num": "last_cls", "root_cat": "last_root", "pmi": "last_pmi"})
    t = t.merge(m[[*BOX, "T", "last_cls", "last_root", "last_n_products", "last_open", "months_since_init", "last_pmi"]], on=[*BOX, "T"], how="left")
    # reports since the last recall vs the 12 months before it (does the problem keep coming?)
    d = dev.sort_values("mi").copy(); d["cum"] = d.groupby(BOX).n.cumsum()
    def cum_at(q, col):
        q = q[[*BOX, "T", col]].dropna().astype({col: int}).sort_values(col)
        r = pd.merge_asof(q, d[[*BOX, "mi", "cum"]].sort_values("mi"), left_on=col, right_on="mi", by=BOX, direction="backward")
        return r.set_index([*BOX, "T"]).cum
    q = t[t.last_pmi.notna()].copy(); q["a"] = q["T"] - 1; q["b"] = q.last_pmi - 1; q["c"] = q.last_pmi - 13
    ca, cb, cc = (cum_at(q, k).reindex(pd.MultiIndex.from_frame(q[[*BOX, "T"]])).fillna(0).values for k in ("a", "b", "c"))
    months_after = np.maximum(q["T"].values - q.last_pmi.values, 1)
    q["rate_after"] = (ca - cb) / months_after; q["rate_before"] = (cb - cc) / 12
    q["after_vs_before"] = (q.rate_after + 0.1) / (q.rate_before + 0.1)
    t = t.merge(q[[*BOX, "T", "rate_after", "after_vs_before"]], on=[*BOX, "T"], how="left")
    t = t.drop(columns="last_pmi").fillna({c: 0 for c in ["h_n12", "h_n36", "h_n60", "h_ever", "h_classI12", "h_classI36", "h_classI60", "last_n_products", "rate_after"]})
    t["last_cls"] = t.last_cls.fillna(0); t["after_vs_before"] = t.after_vs_before.fillna(0)
    t["last_root"] = pd.Categorical(t.last_root.astype(object).where(t.last_root.notna(), "none"))
    return D.merge(t, on=[*BOX, "T"], how="left")


P = pd.read_parquet(PRED / "panel_D_all.parquet")
FEATS = ["p3", "p6", "p12", "growth", "new_code", "prr", "vol12", "death12", "injury12", "hist36", "hist60", "months_since_recall"]
NEW = ["h_n12", "h_n36", "h_n60", "h_ever", "h_classI12", "h_classI36", "h_classI60", "last_cls", "last_root", "last_n_products",
       "last_open", "months_since_init", "rate_after", "after_vs_before"]
tr = hist_feats(P[(P["T"] >= 2013 * 12) & (P["T"] + 12 <= AS)])
y = label_known_at(tr, rb, cutoff_day=mi_to_day(AS), horizon_days=365)
V = hist_feats(P[(P["T"] >= AS) & (P["T"] <= VAL_END_MI)].copy())
cats = sorted(set(tr.last_root.astype(str)) | set(V.last_root.astype(str)))
for D in (tr, V):
    D["last_root"] = pd.Categorical(D.last_root.astype(str), categories=cats)
print("features built", len(tr), len(V), flush=True)
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[FEATS], y)
gb2 = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0, categorical_features="from_dtype").fit(tr[FEATS + NEW], y)
V["gb"] = gb.predict_proba(V[FEATS])[:, 1]; V["gb_hist"] = gb2.predict_proba(V[FEATS + NEW])[:, 1]
V["random"] = np.random.default_rng(0).random(len(V))
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
WH = set(h.res_event_number)
scores = {"random": "random", "recall in the last 36 months": "hist36", "count-only GB": "gb", "GB + detailed history": "gb_hist"}
rows = []
for k in (5, 20, 100):
    for nm, c in scores.items():
        a = top_k_new(V, c, k, cooldown_months=12, unit="device"); prec = alarm_precision(a, 365, END)
        cov = event_coverage(a, rb, mi_to_day(VAL_START_MI), END, max_lead_days=365)
        for sp, cc in (("all", cov), ("no recall history", cov[~cov.res_event_number.isin(WH)]), ("with recall history", cov[cov.res_event_number.isin(WH)])):
            rows.append({"k": k, "score": nm, "split": sp, "precision": prec, **summary(cc)})
R = pd.DataFrame(rows); pd.set_option("display.width", 220)
print(R.pivot_table(index="score", columns=["split", "k"], values="caught_share").round(3).to_string())
print(R[R.split == "all"].pivot_table(index="score", columns="k", values="precision").round(3).to_string())
R.to_csv(OUT + "hist_feats_eval.csv", index=False)
# yearly watch list with the same features, retrained at each January 1
yrows = []
for yr in (2018, 2019, 2020):
    T = yr * 12
    trY = hist_feats(P[(P["T"] >= 2013 * 12) & (P["T"] + 12 <= T)])
    trY["last_root"] = pd.Categorical(trY.last_root.astype(str), categories=cats)
    yY = label_known_at(trY, rb, cutoff_day=mi_to_day(T), horizon_days=365)
    X = hist_feats(P[P["T"] == T - 1].copy()); X["last_root"] = pd.Categorical(X.last_root.astype(str), categories=cats)
    for nm, f in (("count-only GB", FEATS), ("GB + detailed history", FEATS + NEW)):
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0, categorical_features="from_dtype").fit(trY[f], yY)
        X["s"] = m.predict_proba(X[f])[:, 1]
        Dv = X.groupby(BOX).s.max().sort_values(ascending=False).reset_index(); Dv["rank"] = np.arange(len(Dv))
        evs = rb[(rb.day_init >= mi_to_day(T)) & (rb.day_init < mi_to_day(T + 12))]
        best = evs.merge(Dv, on=BOX).groupby("res_event_number")["rank"].min()
        n_ev = evs.res_event_number.nunique()
        for N in (100, 500, 1000, 2000):
            yrows.append({"score": nm, "N": N, "year": yr, "events": n_ev, "caught": int((best < N).sum()),
                          "caught_nohist": int(((best < N) & ~best.index.isin(WH)).sum()), "n_nohist": int(sum(e not in WH for e in evs.res_event_number.unique()))})
    print("year", yr, "done", flush=True)
Y = pd.DataFrame(yrows).groupby(["score", "N"])[["events", "caught", "caught_nohist", "n_nohist"]].sum().reset_index()
Y["caught %"] = (100 * Y.caught / Y.events).round(1); Y["no-history caught %"] = (100 * Y.caught_nohist / Y.n_nohist).round(1)
print(Y.to_string(index=False))
