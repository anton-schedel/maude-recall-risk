"""One entry per owner x product code on the list (baselines section 68, variant 152; adopted as the list entry and
the headline on 2026-12-14, section 78). In the output "by boxes" names the list per site x product
code, the design before that.

The list by boxes ranks site x product code. About 135 of 2,000 slots go to a further site of an owner that is
already listed with the same product code. Here the same scores of S are used, but a box is skipped when its owner x
product code is already on the list (history side first), and the slot goes to the next box of the side. The rule R1
(most own recalls in 36 months) is built the same way for comparison. Nothing is trained.
Measure for all lists: a recall is caught when a box of its owner x product code is on the list in the month of
initiation; share of the January list's pairs recalled within 12 months. Which boxes are one entry comes from
`owners.entries(year)`: same registration number on the reports before the list year, or same owner and like names.
Needs `bench/size_rule_k2017_2018_2019.csv` (89). Log: `bench/owner_entries.log`.
Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/92_owner_entries.py [confirm]"""
import sys
import numpy as np, pandas as pd
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, ROOT + "/scripts/prediction"); sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
import owners
from bench import BOX, OUT, Bench, S, slot_split
from pred_rules import PRED, day_to_mi, mi_to_day
YRS = (2017, 2018, 2019) if "confirm" in sys.argv else (2017, 2018)
B = Bench(); sc = B.scores(S)
KO = {y: pd.read_parquet(OUT + f"box_entries_{y}.parquet")[[*BOX, "entry"]].rename(columns={"entry": "owner"}) for y in YRS}   # owners.entries(year): one id per list entry
rec = pd.read_parquet(PRED / "recalls.parquet")
dyn = pd.read_csv(OUT + "size_rule_k2017_2018_2019.csv")
Dh = B.D[[*BOX, "T", "hist36", "months_since_recall"]]
PU = ["owner", "product_code"]
res = {}
for yr in YRS:
    T0, d0, d1 = yr * 12, mi_to_day(yr * 12), mi_to_day(yr * 12 + 12)
    ko = KO[yr]
    rb = B.rb.merge(ko, on=BOX, how="left"); rb["owner"] = rb.owner.fillna("self:" + rb.firm_key)
    X = sc[(sc.cohort == yr) & (sc["T"] >= T0 - 1)].merge(Dh, on=[*BOX, "T"], how="left").merge(ko, on=BOX, how="left")
    X["owner"] = X.owner.fillna("self:" + X.firm_key); X["list_mi"] = X["T"] + 1
    ev = rb[(rb.day_init >= d0) & (rb.day_init < d1)].copy(); ev["init_mi"] = ev.day_init.map(day_to_mi)
    ids = sorted(set(rec[(rec.day_init >= d0) & (rec.day_init < d1)].res_event_number))
    jan = X[X["T"] == T0 - 1]
    d = dyn[dyn.cohort == yr].set_index("list_mi")
    sizes = {"constant": {m: slot_split(jan, 2000) for m in range(T0, T0 + 12)}, "dynamic": {m: (int(d.history[m]), int(d.no_history[m])) for m in range(T0, T0 + 12)}}
    yU = set(map(tuple, ev[PU].values))                       # owner x code recalled in the year
    for kind in ("dynamic", "constant"):
        lists = {k: [] for k in ("S by boxes", "S one entry", "R1 by boxes", "R1 one entry")}
        for m, G in X.groupby("list_mi"):
            h, n = sizes[kind][m]
            Gs = G.sort_values("p", ascending=False)
            a = pd.concat([Gs[Gs.has_hist].head(h), Gs[~Gs.has_hist].head(n)])
            seen, keep = set(), []
            for side, k in ((True, h), (False, n)):
                c = 0
                for i, u in zip(Gs.index[Gs.has_hist.values == side], map(tuple, Gs.loc[Gs.has_hist.values == side, PU].values)):
                    if c >= k:
                        break
                    if u in seen:
                        continue
                    seen.add(u); keep.append(i); c += 1
            Gr = G.sort_values(["hist36", "months_since_recall", "vol12"], ascending=[False, True, False])
            lists["S by boxes"].append(a); lists["S one entry"].append(G.loc[keep])
            lists["R1 by boxes"].append(Gr.head(h + n)); lists["R1 one entry"].append(Gr.drop_duplicates(PU).head(h + n))
        for nm, parts in lists.items():
            Lm = pd.concat(parts)[[*PU, "list_mi"]].drop_duplicates()
            caught = set(ev.merge(Lm, left_on=[*PU, "init_mi"], right_on=[*PU, "list_mi"]).res_event_number)
            J = Lm[Lm.list_mi == T0]
            hit = np.mean([t in yU for t in map(tuple, J[PU].values)])
            print(f"{yr} {kind:8s} {nm:13s}: January pairs {len(J):5d}; caught {len(caught)} of {len(ids)} = {len(caught)/len(ids):.1%}; pairs recalled within 12 months {hit:.1%}")
            res.setdefault((kind, nm), {})[yr] = np.array([i in caught for i in ids], float)
rng = np.random.default_rng(0)
for grp in ((2017, 2018), (2019,)):
    if not all(y in YRS for y in grp):
        continue
    for kind in ("dynamic", "constant"):
        for mdl in ("S", "R1"):
            a = np.concatenate([res[kind, mdl + " one entry"][y] for y in grp]); b = np.concatenate([res[kind, mdl + " by boxes"][y] for y in grp])
            w = rng.poisson(1, (4000, len(a))); lo, hi = np.percentile((w @ a - w @ b) / w.sum(1), [5, 95])
            print(f"POOLED {grp} {kind} {mdl}: one entry - by boxes {100*(a.mean()-b.mean()):+.2f} points of all recalls ({100*lo:+.2f} .. {100*hi:+.2f})")
        a = np.concatenate([res[kind, "S one entry"][y] for y in grp]); b = np.concatenate([res[kind, "R1 one entry"][y] for y in grp])
        w = rng.poisson(1, (4000, len(a))); lo, hi = np.percentile((w @ a - w @ b) / w.sum(1), [5, 95])
        print(f"POOLED {grp} {kind}: S - R1, both one entry {100*(a.mean()-b.mean()):+.2f} ({100*lo:+.2f} .. {100*hi:+.2f})")
