"""The list with devices outside MAUDE in it (decision of 2026-12-09, baselines sections 62 and 63).
Built on the list by boxes (site x product code), the second reading since 2026-12-14; `94_entry_list.py` applies the
same rule to the adopted list with one entry per owner x product code.

Devices outside MAUDE are owner x product code pairs of FDA's registration and listing data without a MAUDE report on
1 January, ranked by the model of `86_outside_listing.py`. How many of them get a slot is decided every January by the
probabilities: the riskiest outside device replaces the listed MAUDE device with the lowest probability as long as
its own probability is higher (no number is tuned). The slots are kept for the year; the other slots are the main
list (model S, two sides, re-ranked monthly), shortened on the side that gave the slots. A fixed 100 outside devices
(the first version, section 63) is printed for comparison. Reported for the constant list of 2,000 and for the dynamic list (`89_size_rule.py`, factors of the
final years), each with and without the outside slots: share of all recalls of the year on the list in the month of
initiation, and share of the January list recalled within 12 months. A recall on an outside device counts when the
main list does not hold it already.
Needs the outputs of 86 (`bench/outside_listing_<year>.parquet`) and 89 (`bench/size_rule_k2017_2018_2019.csv`).
Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/91_mixed_list.py"""
import sys

import numpy as np
import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
import reglist  # noqa: E402
from bench import BOX, OUT, YEARS, Bench, S, slot_split  # noqa: E402
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402

FIXED = 100                         # the fixed number of the first version, for comparison
U_ = ["owner", "product_code"]
pct = lambda x: f"{100 * x:.1f}%"


def main():
    B = Bench(feats=False)
    scores = B.scores(S)
    rec = pd.read_parquet(PRED / "recalls.parquet")
    rec["owner"] = reglist.recall_owner(rec)
    A = rec[rec.owner.notna()].assign(product_code=rec.codes.astype(str).str.split(";")).explode("product_code")
    A = A[A.product_code.str.len() == 3][["res_event_number", *U_, "day_init"]].drop_duplicates()
    dyn = pd.read_csv(OUT + "size_rule_k2017_2018_2019.csv")
    pooled = {}
    for year in YEARS:
        T0, d0, d1 = year * 12, mi_to_day(year * 12), mi_to_day(year * 12 + 12)
        X = scores[(scores.cohort == year) & (scores["T"] >= T0 - 1)].copy()
        X["list_mi"] = X["T"] + 1
        X["rs"] = X.groupby(["T", "has_hist"]).p.rank(ascending=False, method="first")
        jan = X[X["T"] == T0 - 1]
        ev = B.rb[(B.rb.day_init >= d0) & (B.rb.day_init < d1)].copy()
        ev["init_mi"] = ev.day_init.map(day_to_mi)
        e = ev.merge(X, left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])
        J = jan.merge(ev[BOX].drop_duplicates().assign(y=True), on=BOX, how="left")
        J["y"] = J.y.fillna(False).astype(bool)
        ids = sorted(set(rec[(rec.day_init >= d0) & (rec.day_init < d1)].res_event_number))
        U = pd.read_parquet(OUT + f"outside_listing_{year}.parquet").sort_values("p", ascending=False).reset_index(drop=True)
        Ae = A[(A.day_init >= d0) & (A.day_init < d1)].merge(U[U_].assign(rank=np.arange(len(U)) + 1), on=U_)
        urank = Ae.groupby("res_event_number")["rank"].min()                 # best-ranked outside device of each recall
        recalled = np.isin(np.arange(len(U)) + 1, Ae["rank"].values)
        d = dyn[dyn.cohort == year].set_index("list_mi")
        base = {"constant": {m: slot_split(jan, 2000) for m in range(T0, T0 + 12)},
                "dynamic": {m: (int(d.history[m]), int(d.no_history[m])) for m in range(T0, T0 + 12)}}

        def by_probability(kind):
            """(outside slots, of them taken from the history side): outside devices that beat the listed device they replace"""
            listed = J[J.rs <= np.where(J.has_hist, *base[kind][T0])].sort_values("p")
            k = int((U.p.values[:len(listed)] > listed.p.values).cumprod().sum())
            return k, int(listed.has_hist.values[:k].sum())

        def fixed(kind):
            n_hist, n_nohist = base[kind][T0]
            return FIXED, round(FIXED * n_hist / (n_hist + n_nohist))

        print(f"\n== {year}: recalls {len(ids)}")
        for kind in ("constant", "dynamic"):
            for name, (k, k_hist) in (("MAUDE only", (0, 0)), (f"fixed {FIXED} outside", fixed(kind)), ("outside by probability", by_probability(kind))):
                sz = {m: (h - k_hist, n - (k - k_hist)) for m, (h, n) in base[kind].items()}
                side = np.array([sz[m][0] if h else sz[m][1] for m, h in zip(e.list_mi, e.has_hist)])
                caught = set(e[e.rs <= side].res_event_number) | set(urank[urank <= k].index)
                on = J.rs <= np.where(J.has_hist, *sz[T0])
                hit = (J.y[on].sum() + recalled[:k].sum()) / (on.sum() + k)
                print(f"   {kind:8s} list, {name:22s}: {k:3d} outside ({k_hist} from the history side), average length {np.mean([sum(v) for v in sz.values()]) + k:,.0f}; "
                      f"{pct(len(caught) / len(ids))} of all recalls; January list recalled within 12 months {pct(hit)}")
                pooled.setdefault((kind, name.split()[0]), []).append(np.array([i in caught for i in ids]))
    rng = np.random.default_rng(0)
    print("\n== all three years: share of all recalls, against the MAUDE-only list (paired bootstrap, 90% interval)")
    for kind in ("constant", "dynamic"):
        b = np.concatenate(pooled[kind, "MAUDE"]).astype(float)
        w = rng.poisson(1, (4000, len(b)))
        for name in ("fixed", "outside"):
            a = np.concatenate(pooled[kind, name]).astype(float)
            lo, hi = np.percentile((w @ a - w @ b) / w.sum(1), [5, 95])
            print(f"   {kind:8s}, {'fixed number' if name == 'fixed' else 'by probability':14s}: {100 * (a.mean() - b.mean()):+.2f} points ({100 * lo:+.2f} .. {100 * hi:+.2f})")


if __name__ == "__main__":
    main()
