"""Devices outside MAUDE: can any of the recalls the main list cannot reach be predicted? (baselines section 48)

A second, separate list. Unit: owner x product code from FDA's registration and listing data (`reglist.py`) that has
no MAUDE row on the list date (January 1). Outcome: a recall event initiated in the 12 months after the list date that
the main list cannot reach (no box of the event has a MAUDE row in the month of initiation). Rankings: a model with the
settings of S on the recall record of the owner, the unit and the product code, the clearances of the unit and the
owner, and the owner's MAUDE record on its other devices (added in section 61); two plain rules; random.
Result: a second list of 2,000 adds about 5 to 6 of 100 recalls (hit rate 2.2-3.1%), a list of 500 about 3.
Cohorts 2017 and 2018; 2019 only with the argument "confirm".
Limits: 2026 snapshot of the listing; the recall is tied to its owner through FEI or exact name.
Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/86_outside_listing.py [confirm]"""
import sys

import numpy as np
import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
import reglist  # noqa: E402
from bench import OUT, PARAMS_S, S, Bench, make_model  # noqa: E402
from pred_rules import PRED, mi_to_day, ymd_to_day  # noqa: E402
from wl_features import BOX, FC  # noqa: E402

YEARS = (2017, 2018, 2019) if len(sys.argv) > 1 and sys.argv[1] == "confirm" else (2017, 2018)
U_ = ["owner", "product_code"]                           # the unit of the second list
B = Bench()
rec = pd.read_parquet(PRED / "recalls.parquet")
rec["owner"] = reglist.recall_owner(rec)
A = rec[rec.owner.notna()].assign(product_code=rec.codes.astype(str).str.split(";")).explode("product_code")
A = A[A.product_code.str.len() == 3][["res_event_number", *U_, "day_init", "day_public"]].drop_duplicates(["res_event_number", *U_])
L = reglist.products()
L["cday"] = L.created.map({v: (ymd_to_day(v.replace("-", "")) if v else np.nan) for v in L.created.unique()})
L = L.groupby(U_).agg(cday=("cday", "min"), n_sites=("fei", "nunique"), contract=("etype", lambda s: int(s.str.contains("Contract|Another Party").any()))).reset_index()
ko = reglist.key_owner()
ko = ko[~ko.g.str.startswith("self:")]
first_T = B.D.groupby(BOX)["T"].min().reset_index().merge(ko, on="firm_key").groupby(["g", "product_code"])["T"].min()   # owner x code: first month in MAUDE
code = pd.read_parquet(FC + "code.parquet")
reach = {yr: set(B.parts(S)[yr][0].index) for yr in (2017, 2018, 2019)}
# section 61: clearances linked to owners through the site keys, and the owner's devices in MAUDE
CL = pd.read_parquet(ROOT + "/data/prediction/exploratory/clearances.parquet")[["firm_key", "product_code", "day"]].merge(ko, on="firm_key").rename(columns={"g": "owner"})
DO = B.D[["firm_key", "product_code", "T", "vol12", "death12", "injury12", "hist36"]].merge(ko, on="firm_key").rename(columns={"g": "owner"})


def units(yr):
    T0, d0 = yr * 12, mi_to_day(yr * 12)
    inm = set(first_T[first_T <= T0 - 1].index)
    U = L[L.cday < d0].copy()
    U = U[[t not in inm for t in zip(U.owner, U.product_code)]].reset_index(drop=True)
    U["l_age"] = (d0 - U.cday) / 30.4
    g = A[A.day_public < d0].assign(age=lambda d: (d0 - d.day_public) / 30.4)
    f = g.groupby(U_).agg(u_n_ever=("age", "size"), u_m_since=("age", "min")).reset_index()
    U = U.merge(f, on=U_, how="left")
    co = g.groupby("owner").agg(o_n_ever=("res_event_number", "nunique"), o_m_since=("age", "min"), o_codes_recalled=("product_code", "nunique")).reset_index()
    for w in (12, 36, 60):
        co = co.merge(g[g.age <= w].groupby("owner").res_event_number.nunique().rename(f"o_n{w}").reset_index(), on="owner", how="left")
    U = U.merge(co, on="owner", how="left")
    U["o_listed"] = U.groupby("owner").product_code.transform("size")
    nb = pd.Series([a for a, _ in inm]).value_counts().rename("o_maude_boxes").rename_axis("owner").reset_index()
    U = U.merge(nb, on="owner", how="left")
    Tc = min(max(T0 - 1, code["T"].min()), code["T"].max())
    U = U.merge(code[code["T"] == Tc].drop(columns="T"), on="product_code", how="left")
    for c_ in U.columns:
        if c_ not in U_:
            U[c_] = U[c_].fillna(999 if "m_since" in c_ else 0)
    U["o_recall_share"] = U.o_n36 / (U.o_listed + 1)
    c = CL[CL.day < d0].assign(age=lambda d: (d0 - d.day) / 30.4)
    U = U.merge(c.groupby(U_).agg(c_m_since=("age", "min")).reset_index(), on=U_, how="left")
    U = U.merge(c[c.age <= 60].groupby(U_).size().rename("c_n60").reset_index(), on=U_, how="left")
    U = U.merge(c[c.age <= 24].groupby("owner").size().rename("oc_n24").reset_index(), on="owner", how="left")
    d = DO[DO["T"] == T0 - 1].assign(harm=lambda x: x.death12 + x.injury12, hist=lambda x: (x.hist36 > 0).astype(int))
    U = U.merge(d.groupby("owner").agg(om_vol12=("vol12", "sum"), om_harm12=("harm", "sum"), om_boxes_hist=("hist", "sum")).reset_index(), on="owner", how="left")
    U["c_m_since"] = U.c_m_since.fillna(999)
    for c_ in ("c_n60", "oc_n24", "om_vol12", "om_harm12", "om_boxes_hist"):
        U[c_] = U[c_].fillna(0)
    return U.drop(columns=["cday"]), d0


def label(U, d0, known=None):
    e = A[(A.day_init >= d0) & (A.day_init < d0 + 365)]
    if known is not None:
        e = e[e.day_public < known]
    return U[U_].merge(e[U_].drop_duplicates().assign(y=1), on=U_, how="left").y.fillna(0).values


for yr in YEARS:
    U, d0 = units(yr)
    feats = [c for c in U.columns if c not in U_]
    Tr = []
    for ty in range(2014, yr):
        Ut, dt = units(ty)
        Tr.append(Ut.assign(y=label(Ut, dt, known=d0)))
    Tr = pd.concat(Tr)
    p = np.mean([make_model(sd, PARAMS_S).fit(Tr[feats], Tr.y).predict_proba(U[feats])[:, 1] for sd in (0, 1, 2)], axis=0)
    yall = set(rec[(rec.day_init >= d0) & (rec.day_init < d0 + 365)].res_event_number)
    unre = yall - reach[yr]
    ev = A[(A.day_init >= d0) & (A.day_init < d0 + 365) & A.res_event_number.isin(unre)].merge(U[U_].assign(_u=np.arange(len(U))), on=U_)
    U["y_new"] = np.isin(np.arange(len(U)), ev._u.values)
    own_known = rec[rec.res_event_number.isin(unre)].owner.notna().mean()
    print(f"\n== January {yr}: listed units outside MAUDE {len(U):,} of {U.owner.nunique():,} owners; training rows {len(Tr):,} (positive {Tr.y.mean():.3%})")
    print(f"   recalls of the year {len(yall)}, unreachable {len(unre)}; owner known for {own_known:.1%} of them; on a listed unit {ev.res_event_number.nunique()} "
          f"({ev.res_event_number.nunique() / len(unre):.1%}); base rate of the units {U.y_new.mean():.3%}")
    rng = np.random.default_rng(0)
    scores = {"model": p, "rule: owner recalls 36 m, then code recall rate": U.o_n36.values + 1e-3 * U.k_code_recall_per_firm.rank(pct=True).values,
              "rule: unit recalled before, most recent first": -U.u_m_since.values}
    for nm_, s in list(scores.items()) + [("random (mean of 20)", None)]:
        out = []
        for Kk in (250, 500, 1000, 2000, 5000):
            if s is None:
                cc, hh = zip(*[(ev[ev._u.isin(t)].res_event_number.nunique(), U.y_new.values[t].mean()) for t in (rng.permutation(len(U))[:Kk] for _ in range(20))])
                c, h = np.mean(cc), np.mean(hh)
            else:
                top = np.argsort(-s)[:Kk]
                c, h = ev[ev._u.isin(top)].res_event_number.nunique(), U.y_new.values[top].mean()
            out.append(f"{Kk}: {c:.0f} = {c / len(unre):.1%} of unreachable, +{100 * c / len(yall):.1f}/100, hit {h:.2%}")
        print(f"   {nm_:48s} " + " | ".join(out))
    if yr == YEARS[0]:
        imp = pd.Series(make_model(0, PARAMS_S).fit(Tr[feats], Tr.y).booster_.feature_importance("gain"), index=feats)
        print("   model gain share:", (imp / imp.sum()).sort_values(ascending=False).head(8).round(3).to_dict())
    U.assign(p=p, cohort=yr).to_parquet(OUT + f"outside_listing_{yr}.parquet", index=False)
