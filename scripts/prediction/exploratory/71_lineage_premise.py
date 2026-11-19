"""EXPLORATORY (premise check for the 510(k) family tree, 2026-11-09): is a device box without recall history more likely
to start a recall in the next 12 months after a RELATIVE of one of its 510(k) devices was recalled?
Family tree: open dataset choiben314/510k-lineage (data/external/510k_lineage_2026-11-09/, CC BY 4.0): one row per
citing 510(k) -> predicate named in its summary. Relatives of a 510(k) K: its predicates (parent), the devices citing K
(child), the devices citing one of K's predicates (sibling). One generation only.
Recalled 510(k)s: k_numbers of the product rows of each recall event (frozen openFDA recall file). A relative's recall
counts for a box only if the box is NOT part of that recall event (same event = same decision, detection not prediction).
Visibility: a clearance (and its summary) from decision + 30 days; a relative recall from max(recall public day,
both clearances visible, the sibling's shared predicate visible). The dataset's own recall columns (as of 2026-08) are
not used.
Boxes -> 510(k): clearances.parquet (55, time-correct link). Device-months of boxes with hist36 == 0, label = a recall of
the box initiated in T+1 .. T+12 (as 56).
(a) which: relative recall public in the last 24 months vs none, among boxes with family-tree data, MH by product code;
(b) when: 0-6 vs 7-24 months since the last relative recall, MH by BOX (same device, different time); placebos: relative
    recall dates shifted 36 months earlier (as 56) and FUTURE relative recalls (public in T+1..T+6 vs T+7..T+24);
(c) coverage: share of no-history recalls whose box had a relative recall public in the 24 months before initiation.
Bar fixed before the run (docs/research-2026-10-18-prediction-sources.md section 4): (b) RR >= 1.5 in both periods with
placebos near 1, and (c) >= 20%.
Periods: premise 2014-2016, replication 2018-2019 (labels end 2020-12). Test years untouched.
Usage: .venv/bin/python scripts/prediction/exploratory/71_lineage_premise.py"""
import io
import json
import sys
import zipfile
from datetime import date

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
sys.path.insert(0, ROOT + "/scripts/prediction")
from pred_rules import FREEZE, PRED, assert_not_test, day_to_mi  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
X = ROOT + "/data/external/510k_lineage_2026-11-09/"
BOX = ["firm_key", "product_code"]
norm = lambda k: str(k).strip().upper()

# family tree and clearance days
L = pd.read_csv(X + "links.csv", usecols=["citing", "predicate", "matched_by"], dtype=str).dropna(subset=["citing", "predicate"])
L["citing"], L["predicate"] = L.citing.map(norm), L.predicate.map(norm)
L = L[L.citing != L.predicate].drop_duplicates(["citing", "predicate"])
dv = pd.read_csv(X + "devices.csv", usecols=["k_number", "decision_date"], dtype=str).dropna()
kday = {norm(k): date.fromisoformat(d[:10]).toordinal() + 30 for k, d in zip(dv.k_number, dv.decision_date) if len(d) >= 10}
print(f"links {len(L):,} (by K number {L.matched_by.eq('k_number').mean():.1%}); devices with a date {len(kday):,}")

# recalled 510(k)s per event
with zipfile.ZipFile(FREEZE / "raw_bulk" / "device-recall.json.zip") as zf:
    raw = json.load(io.TextIOWrapper(zf.open(zf.namelist()[0]), encoding="utf-8"))["results"]
RK = pd.DataFrame([(str(r["res_event_number"]), norm(k)) for r in raw for k in (r.get("k_numbers") or []) if k],
                  columns=["res_event_number", "K"]).drop_duplicates()
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rec["res_event_number"] = rec.res_event_number.astype(str)
RK = RK.merge(rec[["res_event_number", "day_public"]], on="res_event_number")
print(f"recall events with a 510(k) number: {RK.res_event_number.nunique():,} of {len(rec):,}; recalled 510(k)s {RK.K.nunique():,}")

# relatives of each recalled 510(k): (recalled K, relative R, relation, day the link is visible)
kd = lambda s: s.map(kday)
par = RK[["K"]].drop_duplicates().merge(L.rename(columns={"citing": "K", "predicate": "R"}), on="K")[["K", "R"]].assign(rel="parent")
chi = RK[["K"]].drop_duplicates().merge(L.rename(columns={"predicate": "K", "citing": "R"}), on="K")[["K", "R"]].assign(rel="child")
for d in (par, chi):
    d["lday"] = np.fmax(kd(d.K), kd(d.R))
sib = RK[["K"]].drop_duplicates().merge(L.rename(columns={"citing": "K", "predicate": "P"}), on="K")[["K", "P"]]
sib = sib.merge(L.rename(columns={"predicate": "P", "citing": "R"}), on="P")
sib = sib[sib.R != sib.K]
sib["lday"] = np.fmax(np.fmax(kd(sib.K), kd(sib.R)), kd(sib.P))
sib = sib.sort_values("lday").drop_duplicates(["K", "R"])[["K", "R", "lday"]].assign(rel="sibling")
REL = pd.concat([par, chi, sib]).dropna(subset=["lday"])
print("relative pairs of recalled 510(k)s:", REL.rel.value_counts().to_dict())

# relatives -> boxes (time-correct clearance link), exposure = relative recall visible at a box
K = pd.read_parquet(S + "clearances.parquet")
K = K[K.kind == "510k"][[*BOX, "number", "day"]].rename(columns={"number": "R", "day": "bday"})
K["R"] = K.R.map(norm)
E = RK.merge(REL, on="K").merge(K, on="R")
rb = pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", *BOX]].astype(str).drop_duplicates()
own = E.merge(rb.assign(own=1), on=["res_event_number", *BOX], how="left").own.fillna(0).astype(bool).values
print(f"exposures (box x relative recall): {len(E):,}; dropped because the box is in the same recall event: {own.mean():.1%}")
E = E[~own].copy()
E["vm"] = np.fmax(np.fmax(E.day_public, E.lday), E.bday).map(day_to_mi)
E = E.sort_values("vm").drop_duplicates([*BOX, "res_event_number"])   # first visibility per box and event

# device-months (as 56)
D = pd.read_parquet(PRED / "panel_D_all.parquet", columns=[*BOX, "T", "hist36"]).drop_duplicates([*BOX, "T"])
D = D[(D.hist36 == 0) & (D["T"] >= 2014 * 12) & (D["T"] < 2020 * 12)].drop(columns="hist36").reset_index(drop=True)
assert_not_test(int(D["T"].max()) + 12)
rec["m"] = rec.day_init.map(day_to_mi)
rbm = rb.merge(rec[["res_event_number", "m"]], on="res_event_number")
pos = pd.concat([rbm[BOX].assign(T=rbm.m - k) for k in range(1, 13)]).drop_duplicates()
D = D.merge(pos.assign(y=1), on=[*BOX, "T"], how="left")
D["y"] = D.y.fillna(0)
# boxes with family-tree data: a 510(k) of the box visible at T that appears in the links
inL = set(L.citing) | set(L.predicate)
fam = K[K.R.isin(inL)].groupby(BOX).bday.min().map(day_to_mi).rename("fam_m").reset_index()
D = D.merge(fam, on=BOX, how="left")
D["has_fam"] = D.fam_m.notna() & (D.fam_m <= D["T"])


def since(D, ev, shift=0):
    """months since the last relative recall visible at T (NaN = none); shift moves the dates earlier"""
    k = ev[[*BOX, "vm"]].assign(vm=lambda d: d.vm - shift).drop_duplicates().sort_values("vm")
    d = D[[*BOX, "T"]].reset_index().sort_values("T")
    m = pd.merge_asof(d, k, left_on="T", right_on="vm", by=BOX, direction="backward").set_index("index").sort_index()
    return (m["T"] - m.vm).reindex(D.index)


def until(D, ev):
    """months until the next relative recall becomes visible after T (placebo, future)"""
    k = ev[[*BOX, "vm"]].drop_duplicates().sort_values("vm")
    d = D[[*BOX, "T"]].reset_index().sort_values("T")
    m = pd.merge_asof(d, k, left_on="T", right_on="vm", by=BOX, direction="forward", allow_exact_matches=False)
    m = m.set_index("index").sort_index()
    return (m.vm - m["T"]).reindex(D.index)


def mh_rr(df, expo, strata):
    g = df.groupby(strata + [expo]).y.agg(["sum", "size"]).unstack(expo).dropna()
    if not len(g):
        return np.nan
    a, n1, c, n0 = g[("sum", True)], g[("size", True)], g[("sum", False)], g[("size", False)]
    n = n1 + n0
    den = (c * n1 / n).sum()
    return float((a * n0 / n).sum() / den) if den else np.nan


def when(P, s, near=6, lo=7, hi=24):
    w = P.assign(s=s)[s.notna()]
    w = w[(w.s <= near) | ((w.s >= lo) & (w.s <= hi))].assign(near=lambda d: d.s <= near)
    return mh_rr(w, "near", BOX), int(w.near.sum()), int((~w.near).sum())


bins, labs = [-1, 3, 6, 12, 24, 1e9], ["0-3", "4-6", "7-12", "13-24", "> 24"]
for per, (a, b) in (("premise 2014-2016", (2014, 2017)), ("replication 2018-2019", (2018, 2020))):
    P = D[(D["T"] >= a * 12) & (D["T"] < b * 12)].copy()
    F = P[P.has_fam].copy()
    print(f"\n== {per}: no-history device-months {len(P):,} (base {P.y.mean():.3%}); with family-tree data {len(F):,} "
          f"({len(F) / len(P):.1%}, base {F.y.mean():.3%})")
    for rn, rels in (("any relative", ["parent", "child", "sibling"]), ("parent / child", ["parent", "child"]),
                     ("sibling", ["sibling"])):
        ev = E[E.rel.isin(rels)]
        s = since(F, ev)
        F["recent"] = s <= 24
        rr_which = mh_rr(F, "recent", ["product_code"])
        rr_when, n1, n0 = when(F, s)
        rr_pl, _, _ = when(F, since(F, ev, shift=36))
        u = until(F, ev)
        fu = F.assign(s=u)[u.notna()]
        fu = fu[(fu.s <= 6) | ((fu.s >= 7) & (fu.s <= 24))].assign(near=lambda d: d.s <= 6)
        rr_fut = mh_rr(fu, "near", BOX)
        tab = F.assign(b=pd.cut(s, bins, labels=labs).cat.add_categories("none").fillna("none")).groupby("b", observed=True).y.agg(["size", "mean"])
        print(f"-- {rn}: which (<= 24 m vs none, by code) RR {rr_which:.2f} [exposed {F.recent.mean():.1%} of device-months]; "
              f"when (0-6 vs 7-24 m, same box) RR {rr_when:.2f} (n {n1:,} / {n0:,}); placebo -36 m {rr_pl:.2f}; "
              f"placebo future (T+1..6 vs T+7..24) {rr_fut:.2f}")
        print("   rate by months since the last relative recall: " + ", ".join(
            f"{i} {r['mean']:.2%} (n={int(r['size']):,})" for i, r in tab.iterrows()))

# (c) coverage: no-history recalls whose box had a relative recall visible in the 24 months before initiation
h = pd.read_parquet(PRED / "panel_D_all.parquet", columns=[*BOX, "T", "hist36"]).drop_duplicates([*BOX, "T"])
rr = rbm.assign(T=rbm.m - 1).merge(h, on=[*BOX, "T"])
rr = rr[rr.hist36 == 0]
rr = rr.merge(fam, on=BOX, how="left")
ev = E[[*BOX, "vm"]]
x = rr.merge(ev, on=BOX, how="left")
x["hit"] = (x.vm <= x["T"]) & (x.vm >= x["T"] - 23)
x["fam"] = x.fam_m.notna() & (x.fam_m <= x["T"])
cov = x.groupby("res_event_number").agg(m=("m", "first"), hit=("hit", "max"), fam=("fam", "max"))
for per, (a, b) in (("2014-2016", (2014, 2017)), ("2018-2020", (2018, 2021))):
    c = cov[(cov.m >= a * 12) & (cov.m < b * 12)]
    print(f"\ncoverage {per}: no-history recall events {len(c):,}; box with family-tree data {c.fam.mean():.1%}; "
          f"relative recall visible in the 24 m before initiation {c.hit.mean():.1%}")
