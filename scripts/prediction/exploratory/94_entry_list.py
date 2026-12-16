"""The adopted list: one entry per owner x product code, with the slots for devices outside MAUDE (baselines sections
78 and 79). Every headline number of the design, for the dynamic list (main design) and the constant list of 2,000.

Nothing is trained: the stored scores of S (`bench.py`), the size rule (`89_size_rule.py`, factors of the final
years), the outside ranking (`86_outside_listing.py`) and the entries (`owners.entries(year)`) are put together.
  - Each side of a monthly list is filled in probability order with one box per entry, history side first; a box whose
    entry is already on the list is skipped.
  - Outside slots, set on the January list and kept for the year: the riskiest outside device replaces the listed
    entry with the lowest probability as long as its own probability is higher. An outside unit is dropped when a box
    with its owner (`owners.py`, per box) and product code is in MAUDE on the list date: it is ranked by S already.
  - A recall is caught when a box of its entry is on the list in the month of initiation, or when it is on a listed
    outside device.
Printed per cohort: (c) the adopted list (entries, measure per entry) with reachable share, sides, hit rates by list
position and Class I; (a) the list by boxes with the measure per site x product code and (b) the same list with the
measure per entry, so that the counting effect (b - a) and the freed-slot effect (c - b) stand apart; the rule R1
(most own recalls in 36 months) with one entry per pair and the same length; the list size curve of the constant
design; where the list works. Log: `bench/entry_list.log`; one row per recall and kind (reachable, side, on which
list) is stored as `bench/entry_list_events.parquet` (read by `95_knowable.py`), the MAUDE part of the adopted list
of every month as `bench/entry_list_months.parquet`.
Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/94_entry_list.py [dev]     (dev: 2017 and 2018 only)"""
import sys

import numpy as np
import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
import reglist  # noqa: E402
from bench import BOX, DEV, OUT, YEARS, Bench, S, slot_split  # noqa: E402
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402

FC = ROOT + "/data/prediction/exploratory/feat_cache/"
COHORTS = DEV if "dev" in sys.argv[1:] else YEARS
KINDS = ("dynamic", "constant")
U_ = ["owner", "product_code"]                                             # the unit of the devices outside MAUDE
R1_ORDER = (["hist36", "months_since_recall", "vol12"], [False, True, False])
FIRST_K = (100, 250, 500)
pct = lambda x: f"{100 * x:.1f}%"


def fill(G, n_hist, n_nohist, by):
    """the rows of one monthly list of S. by="box": the first boxes of each side; by="entry": one box per entry,
    history side first, a box whose entry is already listed is skipped"""
    G = G.sort_values("p", ascending=False, kind="stable")
    H, N = G[G.has_hist], G[~G.has_hist]
    if by == "box":
        return pd.concat([H.head(n_hist), N.head(n_nohist)])
    H = H.drop_duplicates("entry").head(n_hist)
    N = N[~N.entry.isin(set(H.entry))].drop_duplicates("entry").head(n_nohist)
    return pd.concat([H, N])


def fill_r1(G, size, by):
    """the rule R1: most own recalls in the last 36 months, then the most recent recall, then the report volume"""
    G = G.sort_values(R1_ORDER[0], ascending=R1_ORDER[1], kind="stable")
    return (G.drop_duplicates("entry") if by == "entry" else G).head(size)


def outside_slots(listed, U):
    """(outside slots, of them given by the history side): outside devices that beat the listed entry they replace"""
    L = listed.sort_values("p", kind="stable")
    k = int((U.p.values[:len(L)] > L.p.values[:len(U)]).cumprod().sum())
    return k, int(L.has_hist.values[:k].sum())


def boot(a, b, rng):
    w = rng.poisson(1, (4000, len(a)))
    lo, hi = np.percentile((w @ a - w @ b) / w.sum(1), [5, 95])
    return f"{100 * (a.mean() - b.mean()):+.2f} ({100 * lo:+.2f} .. {100 * hi:+.2f})"


def main():
    B = Bench()
    scores = B.scores(S)
    history = B.D[[*BOX, "T", "hist36", "months_since_recall"]]
    first_T = B.D.groupby(BOX, as_index=False)["T"].min().rename(columns={"T": "first_T"})
    owner = pd.read_parquet(OUT + "box_owner.parquet")[[*BOX, "owner"]]
    rec = pd.read_parquet(PRED / "recalls.parquet")
    rec["owner"] = reglist.recall_owner(rec)
    A = rec[rec.owner.notna()].assign(product_code=rec.codes.astype(str).str.split(";")).explode("product_code")
    A = A[A.product_code.str.len() == 3][["res_event_number", *U_, "day_init"]].drop_duplicates()
    class1 = set(rec[rec.cls == "Class I"].res_event_number)
    dyn = pd.read_csv(OUT + "size_rule_k2017_2018_2019.csv")
    months = []                                   # the MAUDE part of the adopted list, every month
    res, where = {}, []                           # res[list name, kind][year] = (ids, caught, class I, reach, history side)

    for year in COHORTS:
        T0, d0, d1 = year * 12, mi_to_day(year * 12), mi_to_day(year * 12 + 12)
        E = pd.read_parquet(OUT + f"box_entries_{year}.parquet")[[*BOX, "entry"]]

        def with_entry(F):
            F = F.merge(E, on=BOX, how="left")
            F["entry"] = F.entry.fillna(F.product_code + ":" + F.firm_key)       # a box without a name table is its own entry
            return F

        X = with_entry(scores[(scores.cohort == year) & (scores["T"] >= T0 - 1)].merge(history, on=[*BOX, "T"], how="left"))
        X["list_mi"] = X["T"] + 1
        jan = X[X["T"] == T0 - 1]
        ev = with_entry(B.rb[(B.rb.day_init >= d0) & (B.rb.day_init < d1)].copy())
        ev["init_mi"] = ev.day_init.map(day_to_mi)
        ids = sorted(set(rec[(rec.day_init >= d0) & (rec.day_init < d1)].res_event_number))
        recalled_entry, recalled_box = set(ev.entry), set(map(tuple, ev[BOX].values))
        r_e = ev.merge(X[["entry", "list_mi", "has_hist"]], left_on=["entry", "init_mi"], right_on=["entry", "list_mi"])
        reach_e = r_e.groupby("res_event_number").has_hist.any()                # reachable per entry; True = history side
        r_s = ev.merge(X[[*BOX, "list_mi", "has_hist"]], left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])
        reach_s = r_s.groupby("res_event_number").has_hist.any()

        U0 = pd.read_parquet(OUT + f"outside_listing_{year}.parquet").sort_values("p", ascending=False).reset_index(drop=True)
        in_maude = first_T[first_T.first_T <= T0 - 1].merge(owner, on=BOX)
        in_maude = set(map(tuple, in_maude[U_].values))
        keep = np.array([t not in in_maude for t in zip(U0.owner, U0.product_code)])
        Ue = U0[keep].reset_index(drop=True)

        def links(U):
            """(best outside rank of each recall of the year, per outside unit: recalled in the year)"""
            a = A[(A.day_init >= d0) & (A.day_init < d1)].merge(U[U_].assign(rank=np.arange(len(U)) + 1), on=U_)
            return a.groupby("res_event_number")["rank"].min(), np.isin(np.arange(len(U)) + 1, a["rank"].values)

        out = {"box": (U0, *links(U0)), "entry": (Ue, *links(Ue))}
        d = dyn[dyn.cohort == year].set_index("list_mi")
        base = {"constant": {m: slot_split(jan, 2000) for m in range(T0, T0 + 12)},
                "dynamic": {m: (int(d.history[m]), int(d.no_history[m])) for m in range(T0, T0 + 12)}}

        def build(sizes, by, outside, rule="S"):
            """monthly lists (rows of X), outside slots k, and the January list in probability order with y"""
            k = k_hist = 0
            U, urank, urecalled = out[by]
            if outside:
                k, k_hist = outside_slots(fill(jan, *sizes[T0], by), U)
            L = pd.concat([fill(G, sizes[m][0] - k_hist, sizes[m][1] - (k - k_hist), by) if rule == "S"
                           else fill_r1(G, sum(sizes[m]), by) for m, G in X.groupby("list_mi")])
            J = L[L.list_mi == T0][[*BOX, "entry", "has_hist", "p"]].assign(outside=False)
            J["y"] = J.entry.isin(recalled_entry) if by == "entry" else [t in recalled_box for t in zip(J.firm_key, J.product_code)]
            if k:
                J = pd.concat([J, pd.DataFrame({"p": U.p.values[:k], "has_hist": False, "outside": True, "y": urecalled[:k]})])
            if rule == "S":
                J = J.sort_values("p", ascending=False, kind="stable")
            return L, k, k_hist, set(urank[urank <= k].index), J.reset_index(drop=True)

        def caught(L, measure):
            on = ["entry"] if measure == "entry" else BOX
            return set(ev.merge(L[[*on, "list_mi"]].drop_duplicates(), left_on=[*on, "init_mi"], right_on=[*on, "list_mi"]).res_event_number)

        def keep_result(name, kind, got, reach):
            res.setdefault((name, kind), {})[year] = (ids, np.array([i in got for i in ids], float), np.array([i in class1 for i in ids]),
                                                      np.array([i in reach.index for i in ids]), np.array([bool(reach.get(i, False)) for i in ids]))

        n_drop = int((~keep).sum())
        print(f"\n== {year}: recalls {len(ids)}; reachable per entry {pct(len(reach_e) / len(ids))}, per site x product code {pct(len(reach_s) / len(ids))}; "
              f"outside units {len(U0):,}, of them in MAUDE under the owner per box and dropped {n_drop:,}")
        for kind in KINDS:
            sizes = base[kind]
            length = np.mean([sum(v) for v in sizes.values()])
            # (c) the adopted list: entries, outside slots, measure per entry
            L, k, k_hist, got_out, J = build(sizes, "entry", True)
            main_ = caught(L, "entry")
            months.append(L[[*BOX, "entry", "list_mi", "has_hist", "p"]].assign(cohort=year, kind=kind))
            got = main_ | got_out
            keep_result("c entries + outside", kind, got, reach_e)
            hist = reach_e[reach_e].index; nohist = reach_e[~reach_e].index
            print(f" {kind} list, average length {length:,.0f}")
            print(f"   (c) ADOPTED, entries + {k} outside slots ({k_hist} from the history side): {pct(len(got) / len(ids))} of all recalls ({len(got)}); "
                  f"{pct(len(main_) / len(reach_e))} of reachable (history {pct(len(main_ & set(hist)) / len(hist))}, no history {pct(len(main_ & set(nohist)) / len(nohist))}); "
                  f"only through an outside device {len(got_out - main_)}")
            print(f"       January list: {len(J):,} entries, recalled within 12 months {pct(J.y.mean())}; first "
                  + ", ".join(f"{K}: {pct(J.y.head(K).mean())} ({int((~J.has_hist.head(K).astype(bool) & ~J.outside.head(K)).sum())} no-history, {int(J.outside.head(K).sum())} outside)" for K in FIRST_K)
                  + (f"; outside devices alone {pct(J.y[J.outside].mean())} (their probabilities expect {pct(J.p[J.outside].mean())})" if k else ""))
            if kind == "dynamic":
                where.append(pd.DataFrame({"res_event_number": ids, "on": [i in got for i in ids], "reach": [i in reach_e.index for i in ids]}))
            # the same without outside slots (section 77)
            Lm, _, _, _, Jm = build(sizes, "entry", False)
            got_m = caught(Lm, "entry")
            keep_result("entries, MAUDE only", kind, got_m, reach_e)
            print(f"       entries, MAUDE only: {pct(len(got_m) / len(ids))} of all ({len(got_m)}), January list recalled {pct(Jm.y.mean())}; first "
                  + ", ".join(f"{K}: {pct(Jm.y.head(K).mean())}" for K in FIRST_K) + f"; expected by the probabilities {pct(Jm.p.mean())}")
            # (a), (b): the list by boxes with the outside slots of section 63
            Lb, kb, _, got_out_b, Jb = build(sizes, "box", True)
            a, b = caught(Lb, "site") | got_out_b, caught(Lb, "entry") | got_out_b
            keep_result("a boxes, per site", kind, a, reach_s)
            keep_result("b boxes, per entry", kind, b, reach_e)
            Lbm = build(sizes, "box", False)[0]
            print(f"   (a) list by boxes + {kb} outside, measure per site x product code: {pct(len(a) / len(ids))} of all ({len(a)}), January list recalled {pct(Jb.y.mean())}; first "
                  + ", ".join(f"{K}: {pct(Jb.y[~Jb.outside].head(K).mean())}" for K in FIRST_K) + f" (MAUDE boxes); MAUDE only {pct(len(caught(Lbm, 'site')) / len(ids))}")
            print(f"   (b) the same list, measure per entry: {pct(len(b) / len(ids))} of all ({len(b)}); distinct entries on its January list "
                  f"{Jb.entry.nunique() + kb:,} of {len(Jb):,}; MAUDE only {pct(len(caught(Lbm, 'entry')) / len(ids))}")
            # the rule R1 with one entry per pair, same length
            Lr, _, _, _, Jr = build(sizes, "entry", False, rule="R1")
            got_r = caught(Lr, "entry")
            keep_result("R1 entries", kind, got_r, reach_e)
            print(f"   R1 with one entry per pair, same length: {pct(len(got_r) / len(ids))} of all ({len(got_r)}); no-history recalls {pct(len(got_r & set(nohist)) / len(nohist))} "
                  f"(adopted list {pct(len(main_ & set(nohist)) / len(nohist))}); first " + ", ".join(f"{K}: {pct(Jr.y.head(K).mean())}" for K in FIRST_K)
                  + f"; whole list {pct(Jr.y.mean())}")
        print(" list size curve, constant design, entries, MAUDE only: size: of all / of reachable | January list recalled within 12 months")
        line = []
        for size in (500, 1000, 1500, 2000, 2500, 3000):
            sz = {m: slot_split(jan, size) for m in range(T0, T0 + 12)}
            Ls, _, _, _, Js = build(sz, "entry", False)
            g = caught(Ls, "entry")
            line.append(f"{size}: {pct(len(g) / len(ids))} / {pct(len(g) / len(reach_e))} | {pct(Js.y.mean())}")
        print("   " + "; ".join(line))

    rng = np.random.default_rng(0)
    groups = [g for g in (DEV, (2019,), YEARS) if all(y in COHORTS for y in g)]
    for years in groups:
        print(f"\n== pooled {' + '.join(map(str, years))}: share of all recalls (paired bootstrap, 90% interval)")
        for kind in KINDS:
            v = {name: np.concatenate([res[name, kind][y][1] for y in years]) for name, k_ in res if k_ == kind}
            c1 = np.concatenate([res["c entries + outside", kind][y][2] for y in years])
            print(f" {kind}: (a) per site {pct(v['a boxes, per site'].mean())} -> (b) per entry {pct(v['b boxes, per entry'].mean())} -> (c) adopted {pct(v['c entries + outside'].mean())}; "
                  f"counting effect (b - a) {100 * (v['b boxes, per entry'].mean() - v['a boxes, per site'].mean()):+.2f}, "
                  f"freed slots (c - b) {boot(v['c entries + outside'], v['b boxes, per entry'], rng)}")
            print(f"      outside slots on the entry list: {boot(v['c entries + outside'], v['entries, MAUDE only'], rng)}; adopted - R1: {boot(v['c entries + outside'], v['R1 entries'], rng)}; "
                  f"MAUDE-only entries - R1: {boot(v['entries, MAUDE only'], v['R1 entries'], rng)}")
            nh = np.concatenate([res["entries, MAUDE only", kind][y][3] & ~res["entries, MAUDE only", kind][y][4] for y in years])
            print(f"      reachable no-history recalls {int(nh.sum())}: entries of S, MAUDE only {pct(v['entries, MAUDE only'][nh].mean())}, R1 {pct(v['R1 entries'][nh].mean())}, "
                  f"S - R1 {boot(v['entries, MAUDE only'][nh], v['R1 entries'][nh], rng)}")
            print(f"      Class I recalls {int(c1.sum())}: on the adopted list {pct(v['c entries + outside'][c1].mean())}, on (a) {pct(v['a boxes, per site'][c1].mean())}, R1 {pct(v['R1 entries'][c1].mean())}")

    names = {"c entries + outside": "on_adopted", "entries, MAUDE only": "on_entries_maude", "R1 entries": "on_r1", "a boxes, per site": "on_boxes_site"}
    ev_rows = []
    for kind in KINDS:                               # one row per recall and kind: reachable per entry, side, on which list
        for year in COHORTS:
            ids, _, _, reach, hist = res["c entries + outside", kind][year]
            ev_rows.append(pd.DataFrame({"cohort": year, "kind": kind, "res_event_number": ids, "reach": reach, "history": hist,
                                         **{col: res[name, kind][year][1].astype(bool) for name, col in names.items()}}))
    pd.concat(ev_rows).to_parquet(OUT + "entry_list_events.parquet", index=False)
    pd.concat(months).to_parquet(OUT + "entry_list_months.parquet", index=False)

    print(f"\n== where the adopted dynamic list works ({' + '.join(map(str, COHORTS[:2]))}; recalls on the list, by the product codes a recall names)")
    flag = pd.concat(where[:2]).set_index("res_event_number")
    G = rec[rec.res_event_number.isin(flag.index)][["res_event_number", "cls", "codes"]]
    G = G.assign(product_code=G.codes.fillna("").str.split(";")).explode("product_code").merge(flag, left_on="res_event_number", right_index=True)
    cl = pd.read_csv(ROOT + "/data/linking/product_code_classification.csv", dtype=str).drop_duplicates("product_code")
    kc = pd.read_parquet(FC + "code.parquet", columns=["product_code", "T", "k_implant", "k_life"]).sort_values("T").drop_duplicates("product_code", keep="last")
    G = G.merge(cl[["product_code", "device_class", "medical_specialty"]], on="product_code", how="left").merge(kc[["product_code", "k_implant", "k_life"]], on="product_code", how="left")
    G["device class"] = G.device_class.map({"1": "device class I", "2": "device class II", "3": "device class III"}).fillna("unclassified")
    G["implant"] = np.where(G.k_implant.fillna(0) > 0, "implant", "not implant")
    G["life"] = np.where(G.k_life.fillna(0) > 0, "life-sustaining", "not life-sustaining")
    G["specialty"] = G.medical_specialty.fillna("?")
    print(f"all recalls {len(flag)}: reachable {pct(flag.reach.mean())}, on the list {pct(flag.on.mean())}")
    top = G.groupby("specialty").res_event_number.nunique().nlargest(10).index
    for dim in ("cls", "device class", "implant", "life", "specialty"):
        rows = []
        for g, a in G.groupby(dim):
            if dim == "specialty" and g not in top:
                continue
            per = a.groupby("res_event_number").agg(reach=("reach", "any"), on=("on", "any"))
            rows.append({dim: g, "recalls": len(per), "reachable %": 100 * per.reach.mean(), "on the list, of all %": 100 * per.on.mean()})
        print("\n" + pd.DataFrame(rows).sort_values("recalls", ascending=False).round(1).to_string(index=False))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    main()
