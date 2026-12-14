"""All reported numbers of the constant recall list of 2,000 (model S, baselines sections 43, 45-47, 49 and 51), in one
place. The dynamic list, the main design, is reported by `89_size_rule.py` (baselines sections 52 to 55).
These numbers count boxes (site x product code) and MAUDE devices only: the second reading since 2026-12-14. The
headline counts one entry per owner x product code and is reported by `94_entry_list.py` (sections 78 and 79).

Reads the stored scores of S (bench.py writes them) and prints, per cohort 2017 / 2018 / 2019:
  1. headline: recalls of the year, reachable share, share on the list, coverage by side, hit rates by list position
  2. list size: coverage for 1,000 to 4,000 devices
  3. slot split: coverage by the number of history slots, and one list by probability without sides
  4. how long before the recall a caught device was already listed (cohorts with a full year of lists before them)
  Cohort 2019 is printed too: it was opened for the adopted design S (baselines sections 43 and 47).
  5. serious recalls: Class I events on the list
  6. list size curve: coverage, hit rate and the yield of the last 250 slots for 250 to 4,000 devices (section 51)
With the argument "ceiling" it also fits the same-year model (labels of the list year itself, cross-fitted by device):
the upper bound of what the features hold when the time gap is removed.
Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/88_list_report.py [ceiling]"""
import hashlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from bench import BOX, DEV, FIRST_K, HORIZON_DAYS, OUT, PARAMS_S, SEEDS, YEARS, Bench, S, make_model, slot_split  # noqa: E402
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402
from wl_features import known_label  # noqa: E402

pct = lambda x: f"{100 * x:.1f}%"


def year_events(B, rec, year):
    """recall events initiated in the year: ids of all of them, and the event x box rows with the initiation month"""
    T0 = year * 12
    ids = set(rec[(rec.day_init >= mi_to_day(T0)) & (rec.day_init < mi_to_day(T0 + 12))].res_event_number)
    ev = B.rb[B.rb.res_event_number.isin(ids)].copy()
    ev["init_mi"] = ev.day_init.map(day_to_mi)
    return ids, ev


def monthly_lists(scores, year):
    """scores of one cohort with the rank inside the side (rs) and over both sides (rg) for every monthly list"""
    X = scores[(scores.cohort == year) & (scores["T"] >= year * 12 - 1)].copy()
    X["list_mi"] = X["T"] + 1
    X["rs"] = X.groupby(["T", "has_hist"]).p.rank(ascending=False, method="first")
    X["rg"] = X.groupby("T").p.rank(ascending=False, method="first")
    return X


def coverage_by_side(e, on):
    """(all, history, no history): share of the events with a listed box. An event belongs to the history side if any
    of its boxes is a history box (as `hh` in Bench.parts), whichever of its boxes is the listed one."""
    g = e.assign(on=on).groupby("res_event_number").agg(on=("on", "any"), hh=("has_hist", "any"))
    return g.on.mean(), g.on[g.hh].mean(), g.on[~g.hh].mean()


def main():
    B = Bench(feats="ceiling" in sys.argv[1:])
    rec = pd.read_parquet(PRED / "recalls.parquet")
    scores = B.scores(S)
    parts = B.parts(S)

    print("== 1. Headline (list of 2,000, re-ranked monthly, slots split by expectation)")
    for year in YEARS:
        ids, ev = year_events(B, rec, year)
        E, J = parts[year]
        n_hist, n_nohist = slot_split(J, 2000)
        print(f"{year}: recalls {len(ids)}, reachable {len(E)} ({pct(len(E) / len(ids))}); on the list {pct(E.c2000.sum() / len(ids))} of all, "
              f"{pct(E.c2000.mean())} of reachable (history {pct(E.c2000[E.hh].mean())}, no history {pct(E.c2000[~E.hh].mean())}); "
              f"list of 1,000: {pct(E.c1000.mean())} of reachable; slots history / no history {n_hist} / {n_nohist}")
        print("      recalled within 12 months, first K in probability order: "
              + ", ".join(f"{K}: {pct(J.y[J[f'q{K}']].mean())} ({int((J[f'q{K}'] & ~J.has_hist).sum())} no-history)" for K in FIRST_K)
              + " | interleaved order: " + ", ".join(f"{K}: {pct(J.y[J[f'k{K}']].mean())}" for K in FIRST_K))

    print("\n== 2. List size and 3. slot split (share of the reachable events on the list in the month of initiation)")
    for year in YEARS:
        X = monthly_lists(scores, year)
        january = X[X["T"] == year * 12 - 1]
        _, ev = year_events(B, rec, year)
        e = ev.merge(X, left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])
        sizes = []
        for size in (1000, 2000, 3000, 4000):
            n_hist, n_nohist = slot_split(january, size)
            sizes.append(f"{size}: {pct(coverage_by_side(e, e.rs <= np.where(e.has_hist, n_hist, n_nohist))[0])}")
        print(f"{year}: list size  " + ", ".join(sizes))
        rule = slot_split(january, 2000)[0]
        for n_hist in sorted({900, rule, 1200, 1400, 1500, 1800}):
            a, h, n = coverage_by_side(e, e.rs <= np.where(e.has_hist, n_hist, 2000 - n_hist))
            print(f"      history slots {n_hist:5d}{' (rule)' if n_hist == rule else '       '}: all {pct(a)}, history {pct(h)}, no history {pct(n)}")
        a, h, n = coverage_by_side(e, e.rg <= 2000)
        print(f"      one list by probability: all {pct(a)}, history {pct(h)}, no history {pct(n)}; "
              f"no-history devices on it in January {int(((january.rg <= 2000) & ~january.has_hist).sum())}")

    print("\n== 4. Listed before the recall (lists of the year before and of the year itself)")
    for year in YEARS[1:]:
        lists = []
        for y in (year - 1, year):                               # every list is made by the model of its own year
            X = monthly_lists(scores, y)
            n_hist, n_nohist = slot_split(X[X["T"] == y * 12 - 1], 2000)
            lists.append(X[X.rs <= np.where(X.has_hist, n_hist, n_nohist)][[*BOX, "list_mi"]])
        lists = pd.concat(lists)
        _, ev = year_events(B, rec, year)
        reach = ev.merge(monthly_lists(scores, year)[[*BOX, "list_mi"]], left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])
        n = reach.res_event_number.nunique()
        m = reach[["res_event_number", *BOX, "init_mi"]].merge(lists, on=BOX)
        line = []
        for k in (1, 3, 6, 12):
            line.append(f"last {k}: {pct(m[(m.list_mi <= m.init_mi) & (m.list_mi > m.init_mi - k)].res_event_number.nunique() / n)}")
        m12 = m[(m.list_mi <= m.init_mi) & (m.list_mi > m.init_mi - 12)].assign(back=lambda d: d.init_mi - d.list_mi)
        at_init = set(m12[m12.back == 0].res_event_number)                 # events caught in the month of initiation
        c = m12[m12.res_event_number.isin(at_init)]
        share = lambda ids: pct(len(ids) / len(at_init))
        n_lists = c.groupby("res_event_number").back.nunique()
        distinct = lists[(lists.list_mi >= year * 12) & (lists.list_mi < year * 12 + 12)][BOX].drop_duplicates().shape[0]
        print(f"{year}: on one of the last k lists: " + ", ".join(line) + f"; distinct devices listed over the year {distinct:,}")
        print(f"      of the {len(at_init)} events caught in the month of initiation: device also listed 6 months earlier "
              f"{share(set(c[c.back == 6].res_event_number))}, 11 months earlier {share(set(c[c.back == 11].res_event_number))}, "
              f"on all 12 lists {share(n_lists[n_lists == 12].index)}")

    print("\n== 5. Serious recalls (Class I)")
    for years in (DEV, (2019,)):
        E = pd.concat([parts[y][0] for y in years])
        cls1 = set(rec[rec.cls == "Class I"].res_event_number)
        ids = set().union(*[year_events(B, rec, y)[0] for y in years]) & cls1
        r = E[E.index.isin(ids)]
        print(f"{'+'.join(map(str, years))}: Class I events {len(ids)}, reachable {len(r)}; on the list of 2,000: {int(r.c2000.sum())} = "
              f"{pct(r.c2000.sum() / len(ids))} of all, {pct(r.c2000.mean())} of reachable; list of 1,000: {pct(r.c1000.sum() / len(ids))} of all")

    print("\n== 6. List size curve (slots split by the expectation rule; block = the 250 slots added last)")
    for year in YEARS:
        X = monthly_lists(scores, year)
        january = X[X["T"] == year * 12 - 1]
        ids, ev = year_events(B, rec, year)
        e = ev.merge(X, left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])
        J = january.merge(ev[BOX].drop_duplicates().assign(y=True), on=BOX, how="left")
        J["y"] = J.y.fillna(False).astype(bool)
        print(f"{year}: January devices {len(J):,}, recalled within 12 months {pct(J.y.mean())}\n"
              "      size: of all / of reachable (no history) | list recalled within 12 months | block, devices outside the list")
        before = np.zeros(len(J), bool)
        for size in range(250, 4001, 250):
            n_hist, n_nohist = slot_split(january, size)
            a, _, n = coverage_by_side(e, e.rs <= np.where(e.has_hist, n_hist, n_nohist))
            on = (J.rs <= np.where(J.has_hist, n_hist, n_nohist)).values
            if size <= 3000 or size == 4000:
                print(f"      {size:5d}: {pct(a * e.res_event_number.nunique() / len(ids))} / {pct(a)} ({pct(n)}) | {pct(J.y[on].mean())} | "
                      f"{pct(J.y[on & ~before].mean())}, {pct(J.y[~on].mean())}")
            before = on

    if "ceiling" in sys.argv[1:]:
        print("\n== Ceiling: model trained on the list year itself (true labels, each device scored by the half that never saw it)")
        D, cols = B.D, B.COLS
        fold = np.array([int(hashlib.md5(f"{a}|{b}".encode()).hexdigest(), 16) % 2 for a, b in zip(D.firm_key, D.product_code)])
        out = []
        for year in DEV:
            T0 = year * 12
            m_score, m_train = ((D["T"] >= T0 - 1) & (D["T"] <= T0 + 10)).values, ((D["T"] >= T0 - 12) & (D["T"] <= T0 + 10)).values
            score, train = D[m_score], D[m_train]
            y = np.asarray(known_label(train, B.rb, (year + 3) * 12, HORIZON_DAYS))
            p = np.zeros(len(score))
            for side in (True, False):
                for f in (0, 1):
                    tr = (train.has_hist.values == side) & (fold[m_train] != f)
                    sc = (score.has_hist.values == side) & (fold[m_score] == f)
                    for seed in SEEDS:
                        p[sc] += make_model(seed, PARAMS_S).fit(train.loc[tr, cols], y[tr]).predict_proba(score.loc[sc, cols])[:, 1] / len(SEEDS)
            out.append(score[[*BOX, "T", "has_hist", "vol12"]].assign(p=p, cohort=year))
        pd.concat(out + [scores[scores.cohort == 2019]]).to_parquet(OUT + "scores_CEIL_sameyear.parquet", index=False)
        C = B.compare("CEIL_sameyear", ref=S)
        print(C[C.metric.str.contains("coverage|first")].to_string(index=False))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    main()
