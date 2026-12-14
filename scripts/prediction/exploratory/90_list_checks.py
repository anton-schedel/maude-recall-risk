"""Checks on the constant list of S for the results chapter (baselines sections 56 and 58), development cohorts only.
Counted per box (site x product code); the rule comparison and the breakdown per owner x product code, the adopted
list entry since 2026-12-14, are in `94_entry_list.py`. The calibration is a property of the model and holds for both.

  1. Simple rules against S: R1 most own recalls in the last 36 months, R2 most reports in the last 12 months, R3 the
     slots of S filled by these rules per side. Coverage at 500 / 1,000 / 2,000 and hit rate of the first K.
  2. Calibration of S: predicted against observed recall rates in ten probability bands per side.
  3. Where the list works: recalls of 2017 + 2018 on the list by recall class, device class, implant, life-sustaining
     and medical specialty (groups by the product codes a recall names), and by the report volume of the site.
Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/90_list_checks.py"""
import sys

import numpy as np
import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
from bench import BOX, DEV, Bench, S, slot_split  # noqa: E402
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402

FC = ROOT + "/data/prediction/exploratory/feat_cache/"
HISTORY_ORDER = (["hist36", "months_since_recall", "vol12"], [False, True, False])


def cohort(B, scores, D, year):
    """monthly device rows with the ranks of S and of the rules, the recall links of the year, the January list"""
    T0 = year * 12
    X = scores[(scores.cohort == year) & (scores["T"] >= T0 - 1)].merge(D, on=[*BOX, "T"], how="left")
    X["list_mi"] = X["T"] + 1
    X["rs"] = X.groupby(["T", "has_hist"]).p.rank(ascending=False, method="first")

    def rank(cols, asc, by):
        return X.sort_values(cols, ascending=asc).groupby(by).cumcount().reindex(X.index) + 1

    X["r1"] = rank(*HISTORY_ORDER, ["T"])
    X["r2"] = rank(["vol12"], [False], ["T"])
    X["r3"] = np.where(X.has_hist, rank(*HISTORY_ORDER, ["T", "has_hist"]), rank(["vol12"], [False], ["T", "has_hist"]))
    ev = B.rb[(B.rb.day_init >= mi_to_day(T0)) & (B.rb.day_init < mi_to_day(T0 + 12))].copy()
    ev["init_mi"] = ev.day_init.map(day_to_mi)
    J = X[X["T"] == T0 - 1].merge(ev[BOX].drop_duplicates().assign(y=True), on=BOX, how="left")
    J["y"] = J.y.fillna(False).astype(bool)
    return X, ev, J


def main():
    B = Bench()
    scores = B.scores(S)
    D = B.D[[*BOX, "T", "hist36", "months_since_recall"]]
    events, devices = [], []
    for year in DEV:
        X, ev, J = cohort(B, scores, D, year)
        e = ev.merge(X, left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])
        hh = e.groupby("res_event_number").has_hist.any()

        def cov(on):
            g = e.assign(on=on).groupby("res_event_number").on.any()
            return f"{100 * g.mean():.1f}% (no history {100 * g[~hh].mean():.1f}%)"

        print(f"\n== {year}: 1. rules against S. Reachable recalls on the list")
        for N in (500, 1000, 2000):
            n_hist, n_nohist = slot_split(J, N)
            side = np.where(e.has_hist, n_hist, n_nohist)
            print(f"   {N:5d}: S {cov(e.rs <= side)} | R1 recall history {cov(e.r1 <= N)} | R2 report volume {cov(e.r2 <= N)} | R3 sides + rules {cov(e.r3 <= side)}")
        n_hist, n_nohist = slot_split(J, 2000)
        side = np.where(J.has_hist, n_hist, n_nohist)
        on = J.rs <= side
        qS = J.p.where(on).rank(ascending=False, method="first")
        q3 = (J.r3 / side).where(J.r3 <= side).rank(method="first")
        print("   first K recalled within 12 months: " + "; ".join(
            f"{K}: S {100 * J.y[qS <= K].mean():.1f}%, R1 {100 * J.y[J.r1 <= K].mean():.1f}%, R2 {100 * J.y[J.r2 <= K].mean():.1f}%, R3 {100 * J.y[q3 <= K].mean():.1f}%"
            for K in (100, 250, 500, 2000)))
        print(f"== {year}: 2. calibration (predicted / observed % per probability band)")
        for h in (True, False):
            Js = J[J.has_hist == h]
            c = Js.groupby(pd.qcut(Js.p, 10, labels=False, duplicates="drop")).agg(pred=("p", "mean"), obs=("y", "mean"))
            print(f"   {'history' if h else 'no history':>10}: expected {Js.p.sum():.0f}, recalled {int(Js.y.sum())}; "
                  + ", ".join(f"{100 * a:.1f}/{100 * b:.1f}" for a, b in zip(c.pred, c.obs)))
        el = ev.merge(X[[*BOX, "list_mi", "rs", "has_hist"]], left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"], how="left")
        el["reach"] = el.rs.notna()
        el["on"] = el.rs <= np.where(el.has_hist.fillna(False).astype(bool), n_hist, n_nohist)
        events.append(el.assign(T=el.init_mi - 1))
        devices.append(J.assign(on=on))
    E, J = pd.concat(events), pd.concat(devices)

    print("\n== 3. Where the list works (2017 + 2018; constant list of 2,000)")
    rec = pd.read_parquet(PRED / "recalls.parquet")
    rec = rec[(rec.day_init >= mi_to_day(DEV[0] * 12)) & (rec.day_init < mi_to_day((DEV[-1] + 1) * 12))]
    flag = E.groupby("res_event_number").agg(reach=("reach", "any"), on=("on", "any"))
    A = rec[["res_event_number", "cls", "codes"]].assign(product_code=rec.codes.fillna("").str.split(";")).explode("product_code")
    A = A.merge(flag, left_on="res_event_number", right_index=True, how="left").fillna({"reach": False, "on": False})
    cl = pd.read_csv(ROOT + "/data/linking/product_code_classification.csv", dtype=str).drop_duplicates("product_code")
    kc = (pd.read_parquet(FC + "code.parquet", columns=["product_code", "T", "k_implant", "k_life"]).sort_values("T")
          .drop_duplicates("product_code", keep="last"))

    def attach(d):
        d = d.merge(cl[["product_code", "device_class", "medical_specialty"]], on="product_code", how="left").merge(
            kc[["product_code", "k_implant", "k_life"]], on="product_code", how="left")
        d["device class"] = d.device_class.map({"1": "device class I", "2": "device class II", "3": "device class III"}).fillna("unclassified")
        d["implant"] = np.where(d.k_implant.fillna(0) > 0, "implant", "not implant")
        d["life"] = np.where(d.k_life.fillna(0) > 0, "life-sustaining", "not life-sustaining")
        d["specialty"] = d.medical_specialty.fillna("?")
        return d

    A, J = attach(A), attach(J)
    n = A.res_event_number.nunique()
    print(f"all recalls {n}: reachable {100 * flag.reach.sum() / n:.1f}%, on the list {100 * flag.on.sum() / n:.1f}%")
    top = A.groupby("specialty").res_event_number.nunique().nlargest(10).index
    for dim in ("cls", "device class", "implant", "life", "specialty"):
        rows = []
        for g, a in A.groupby(dim):
            if dim == "specialty" and g not in top:
                continue
            per = a.groupby("res_event_number").agg(reach=("reach", "any"), on=("on", "any")).astype(bool)
            r = {dim: g, "recalls": len(per), "reachable %": 100 * per.reach.mean(), "on list, of all %": 100 * per.on.mean(),
                 "of reachable %": 100 * per.on[per.reach].mean()}
            if dim != "cls":
                j = J[J[dim] == g]
                r.update({"listed": int(j.on.sum()), "listed recalled %": 100 * j.y[j.on].mean() if j.on.any() else np.nan, "base rate %": 100 * j.y.mean()})
            rows.append(r)
        print("\n" + pd.DataFrame(rows).sort_values("recalls", ascending=False).round(1).to_string(index=False))
    co = pd.read_parquet(FC + "company.parquet", columns=["firm_key", "T", "co_reports12"])
    El = E.merge(co, on=["firm_key", "T"], how="left")
    El["band"] = pd.cut(El.co_reports12.fillna(0), [-1, 10, 100, 1000, 1e9], labels=["0-10", "11-100", "101-1,000", "over 1,000"])
    print("\nby reports of the site in the last 12 months (recalls with a device link only):")
    for g, a in El.groupby("band", observed=True):
        per = a.groupby("res_event_number").agg(reach=("reach", "any"), on=("on", "any")).astype(bool)
        print(f"   {g:>10}: recalls {len(per)}, reachable {100 * per.reach.mean():.1f}%, on the list {100 * per.on.mean():.1f}%")


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    main()
