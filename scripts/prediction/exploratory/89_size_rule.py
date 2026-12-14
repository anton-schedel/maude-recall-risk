"""The dynamic list, the main design: its length follows the recall volume (decision of 2026-11-02, confirmed
2026-12-03; baselines sections 29 and 52 to 55). The constant list of 2,000 (`bench.py`) runs alongside as the comparison.
The sizes written here are the slots of the adopted list; the catches printed here count boxes (site x product code),
the second reading since 2026-12-14. The headline per owner x product code is reported by `94_entry_list.py`.

Size of a side in list month m = k_side x number of devices of the side recalled in the last 12 months, counted from the
recalls public before m and corrected for the publication delay (each device weighs 1 / F(months since initiation); F
= share of recalls public within that many months, from recalls initiated 24 to 60 months before m and public by m).
The side of a recalled device is its side in the month before the recall. The count that sets the size is the mean of
the counts known at the last 6 list months (section 53: half the month-to-month swing, same accuracy). k_side is tuned so that the average size of
a side over the tuning cohorts equals its slots on the constant list of 2,000.

Prints, on the stored scores of S: the volume error of the count, the monthly sizes, and the recalls caught by the
dynamic list, by the constant list of 2,000 and by a constant list of the same average size. k tuned on 2017 shows the
rule out of sample in 2018 / 2019; k tuned on 2017-2019 is the rule for the final years (list years 2020-2025).
Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/89_size_rule.py"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from bench import BOX, OUT, YEARS, Bench, S, slot_split  # noqa: E402
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402

SIDES = (True, False)
SMOOTH = 6     # the size uses the mean of the counts known at the last 6 list months (section 53)
NAME = {True: "history", False: "no history"}
pct = lambda x: f"{100 * x:.1f}%"


def recall_table(B):
    """one row per recall x device box with a row in the month before the recall: months of initiation and
    publication, and the side of the box in the month before the recall"""
    rb = B.rb.assign(init_mi=B.rb.day_init.map(day_to_mi), pub_mi=B.rb.day_public.map(day_to_mi))
    side = B.D.set_index([*BOX, "T"]).has_hist
    rb["side"] = side.reindex(pd.MultiIndex.from_arrays([rb.firm_key, rb.product_code, rb.init_mi - 1])).values
    rb = rb[rb.side.notna()].copy()
    rb["side"] = rb.side.astype(bool)
    rb["delay"] = (rb.pub_mi - rb.init_mi).clip(lower=0)
    return rb


def delay_share(RB, m, side):
    """F(x): share of recalls public within x months of initiation, as known in month m"""
    old = np.sort(RB[(RB.init_mi >= m - 60) & (RB.init_mi < m - 24) & (RB.pub_mi < m) & (RB.side == side)].delay.values)
    return lambda x: np.maximum(np.searchsorted(old, np.maximum(x, 0), side="right") / len(old), 0.05)


def volume(RB, m, side):
    """delay-corrected number of devices of the side with a recall initiated in the 12 months before m, public before m"""
    x = RB[(RB.init_mi >= m - 12) & (RB.init_mi < m) & (RB.pub_mi < m) & (RB.side == side)]
    w = 1 / delay_share(RB, m, side)(m - 1 - x.init_mi.values)
    return x.assign(w=w).groupby(BOX).w.min().sum()


def actual(RB, m, side):
    """devices of the side with a recall initiated in the 12 months from m (true outcome, counted like `volume`)"""
    x = RB[(RB.init_mi >= m) & (RB.init_mi < m + 12) & (RB.side == side)]
    return x[BOX].drop_duplicates().shape[0]


def caught(e, on):
    g = e.assign(on=on).groupby("res_event_number").agg(on=("on", "any"), hh=("has_hist", "any"))
    return g.on.sum(), g.on[g.hh].mean(), g.on[~g.hh].mean()


def main():
    B = Bench()
    RB = recall_table(B)
    rec = pd.read_parquet(PRED / "recalls.parquet")
    scores = B.scores(S)
    months = {y: range(y * 12, y * 12 + 12) for y in YEARS}
    raw = {(m, s): volume(RB, m, s) for y in YEARS for m in range(y * 12 - SMOOTH + 1, y * 12 + 12) for s in SIDES}
    V = {(m, s): np.mean([raw[m - i, s] for i in range(SMOOTH)]) for y in YEARS for m in months[y] for s in SIDES}
    cohort = {}
    for year in YEARS:
        T0 = year * 12
        X = scores[(scores.cohort == year) & (scores["T"] >= T0 - 1)].copy()
        X["list_mi"] = X["T"] + 1
        X["rs"] = X.groupby(["T", "has_hist"]).p.rank(ascending=False, method="first")
        january = X[X["T"] == T0 - 1]
        n_all = rec[(rec.day_init >= mi_to_day(T0)) & (rec.day_init < mi_to_day(T0 + 12))].res_event_number.nunique()
        ev = B.rb[(B.rb.day_init >= mi_to_day(T0)) & (B.rb.day_init < mi_to_day(T0 + 12))].copy()
        ev["init_mi"] = ev.day_init.map(day_to_mi)
        e = ev.merge(X, left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])
        J = january.merge(ev[BOX].drop_duplicates().assign(y=True), on=BOX, how="left")
        J["y"] = J.y.fillna(False).astype(bool)
        cohort[year] = dict(e=e, J=J, n_all=n_all, slots=dict(zip(SIDES, slot_split(january, 2000))))

    print(f"== 1. Volume: delay-corrected count of the last 12 months (mean of the last {SMOOTH} list months) against the devices recalled in the next 12 months")
    for s in SIDES:
        line = []
        for year in YEARS:
            p, a = np.mean([V[m, s] for m in months[year]]), np.mean([actual(RB, m, s) for m in months[year]])
            line.append(f"{year}: {p:.0f} vs {a:.0f} ({100 * (p / a - 1):+.1f}%)")
        print(f"{NAME[s]:>10}: " + ", ".join(line))

    for label, tune in (("k tuned on 2017 (2018 and 2019 out of sample)", (2017,)), ("k tuned on 2017-2019 (rule for the final years 2020-2025)", YEARS)):
        k = {s: np.mean([cohort[y]["slots"][s] for y in tune]) / np.mean([V[m, s] for y in tune for m in months[y]]) for s in SIDES}
        print(f"\n== 2. Lists, {label}: k history {k[True]:.3f}, k no history {k[False]:.3f}")
        rows = []
        for year in YEARS:
            c = cohort[year]
            e, J = c["e"], c["J"]
            size = {(m, s): round(k[s] * V[m, s]) for m in months[year] for s in SIDES}
            total = [size[m, True] + size[m, False] for m in months[year]]
            avg = {s: round(np.mean([size[m, s] for m in months[year]])) for s in SIDES}
            dyn = e.rs <= np.array([size[m, s] for m, s in zip(e.list_mi, e.has_hist)])
            same = e.rs <= np.where(e.has_hist, avg[True], avg[False])
            const = e.rs <= np.where(e.has_hist, c["slots"][True], c["slots"][False])
            jan = (J.rs <= np.where(J.has_hist, size[year * 12, True], size[year * 12, False])).values
            n_reach = e.res_event_number.nunique()
            d, d_h, d_n = caught(e, dyn)
            print(f"{year}: size average {np.mean(total):,.0f} (min {min(total):,}, max {max(total):,}; history {avg[True]:,}, no history {avg[False]:,})\n"
                  f"      dynamic list: {pct(d / c['n_all'])} of all recalls, {pct(d / n_reach)} of reachable (history {pct(d_h)}, no history {pct(d_n)}); "
                  f"January list recalled within 12 months {pct(J.y[jan].mean())}\n"
                  f"      constant list of the same average size: {pct(caught(e, same)[0] / n_reach)} of reachable; "
                  f"constant 2,000: {pct(caught(e, const)[0] / c['n_all'])} of all, {pct(caught(e, const)[0] / n_reach)} of reachable")
            rows += [dict(tuned_on="+".join(map(str, tune)), cohort=year, list_mi=m, history=size[m, True], no_history=size[m, False]) for m in months[year]]
        pd.DataFrame(rows).to_csv(OUT + f"size_rule_k{'_'.join(map(str, tune))}.csv", index=False)


if __name__ == "__main__":
    main()
