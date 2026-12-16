"""How many recalls were knowable in advance? The judge run of the linking study next to the adopted list (baselines
section 80). Description on the recalls of 2017 and 2018; nothing is trained and 2019 is not read.

For every recall of the two years: the trace it left before the list date (first day of the month of initiation),
from the two judge runs (core_t1t3 and core_t4, raw labels of both judges, twin expansion):
  level 3  confirmed warning: a report received before the list date that both judges call the same problem and
           neither attributes to an earlier recall
  level 2  possible warning: one judge calls a report the same problem
  level 1  reports without a warning: the device has a report in the 12 months before, or the judges read a report
  level 0  silent
and whether the recall is on the adopted list (`94_entry_list.py`, dynamic list, measure per entry) and on the list
of the rule R1. Groups: reachable with history, reachable without history, not reachable. For the no-history group
also by root cause (FDA's categories, set after the recall: description only) and by the reports of 12 months.
Reads `bench/entry_list_events.parquet` (94) and the judge files in data/linking/candidates/. The table of recalls
is cached as `bench/knowable_events.parquet`; the argument "rebuild" reads the judge files again (a few minutes).
Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/95_knowable.py [rebuild]"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
from bench import BOX, DEV, OUT, Bench, S  # noqa: E402
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402

C = ROOT + "/data/linking/candidates/"
JUDGES = ("qwen3_8_flash_next_awq_int4", "gemma_4_31b_it")
CACHE = OUT + "knowable_events.parquet"
LEVEL = {3: "3 confirmed warning", 2: "2 possible warning (one judge)", 1: "1 reports, no warning", 0: "0 silent"}
# FDA's root cause categories (a closed list of the recall database), grouped by where the fault arises
CAUSE = [("not determined", ("Under Investigation", "Unknown/Undetermined", "Other")),
         ("design", ("design", "Design", "Software in the Use Environment")),
         ("labeling", ("abeling", "expiration date")),
         ("production and supply", ("Process control", "Nonconforming", "Employee error", "Mixed-up", "Contamination", "maintenance", "change control",
                                    "Change Control", "Packaging", "Software Manufacturing", "Environmental control", "Release of Material", "Storage",
                                    "material removal", "Reprocessing"))]
pct = lambda x: f"{100 * x:.1f}%"


def cause_group(c):
    for name, keys in CAUSE:
        if any(k in str(c) for k in keys):
            return name
    return "other (regulatory, use error, none given)"


def judge_pairs(events, list_day):
    """one row per judged pair of the events: res_event_number, set, report key, day received, strict, lenient, echo"""
    out = []
    for name in ("core_t1t3", "core_t4"):
        parts = [x[x.res_event_number.isin(events)] for x in pd.read_csv(C + f"judge_sample_{name}.csv.gz", dtype=str, keep_default_na=False, chunksize=500_000,
                                                                         usecols=["pair_id", "res_event_number", "mdr_report_key", "day"])]
        P = pd.concat(parts)
        P = P.merge(pd.read_parquet(C + f"judge_dups_{name}.parquet")[["pair_id", "rep_id"]], on="pair_id")
        need = set(P.rep_id)
        for tag, j in zip(("q", "g"), JUDGES):
            rows = {}
            with open(C + f"judge_results_{name}__{j}__compact.jsonl") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if r.get("pair_id") in need:
                        rows[r["pair_id"]] = (r.get("problem_match"), r.get("known_recall"))
            P[f"pm_{tag}"] = P.rep_id.map(lambda k: rows.get(k, (None, None))[0])
            P[f"kr_{tag}"] = P.rep_id.map(lambda k: rows.get(k, (None, None))[1])
            print(f"  {name} {tag}: {len(rows):,} verdicts for {len(need):,} prompts", flush=True)
        P = P[P.pm_q.notna() & P.pm_g.notna()].copy()                       # judged by both
        named = lambda s: s.fillna("").astype(str).str.match(r"\d")
        same_q, same_g = P.pm_q == "SAME_PROBLEM", P.pm_g == "SAME_PROBLEM"
        echo = named(P.kr_q) | named(P.kr_g)
        P["strict"], P["lenient"], P["set"] = same_q & same_g & ~echo, (same_q | same_g) & ~echo, name
        P["day"] = pd.to_numeric(P.day)
        P["before"] = P.day < P.res_event_number.map(list_day)
        out.append(P[["res_event_number", "set", "mdr_report_key", "day", "strict", "lenient", "before"]])
    return pd.concat(out)


def build():
    B = Bench(feats=False)
    rec = pd.read_parquet(PRED / "recalls.parquet")
    rec = rec[(rec.day_init >= mi_to_day(DEV[0] * 12)) & (rec.day_init < mi_to_day((DEV[-1] + 1) * 12))].copy()
    rec["init_mi"] = rec.day_init.map(day_to_mi)
    rec["list_day"] = rec.init_mi.map(mi_to_day)
    ev = pd.read_parquet(OUT + "entry_list_events.parquet")
    ev = ev[(ev.kind == "dynamic") & ev.cohort.isin(DEV)].drop(columns="kind")
    T = rec[["res_event_number", "cls", "root_cause", "init_mi", "list_day", "day_init"]].merge(ev, on="res_event_number")
    # reports of the last 12 months on the boxes of the recall's entries, on the row of the list month
    scores = B.scores(S)
    vol = []
    for year in DEV:
        E = pd.read_parquet(OUT + f"box_entries_{year}.parquet")[[*BOX, "entry"]]
        X = scores[scores.cohort == year].merge(E, on=BOX, how="left")
        X["entry"] = X.entry.fillna(X.product_code + ":" + X.firm_key)
        X["list_mi"] = X["T"] + 1
        rb = B.rb[B.rb.res_event_number.isin(set(T.res_event_number[T.cohort == year]))].merge(E, on=BOX, how="left")
        rb["entry"] = rb.entry.fillna(rb.product_code + ":" + rb.firm_key)
        rb["init_mi"] = rb.day_init.map(day_to_mi)
        m = rb[["res_event_number", "entry", "init_mi"]].drop_duplicates().merge(X[["entry", "list_mi", *BOX, "vol12"]], left_on=["entry", "init_mi"], right_on=["entry", "list_mi"])
        vol.append(m.drop_duplicates(["res_event_number", *BOX]).groupby("res_event_number").vol12.sum())
    T["vol12"] = T.res_event_number.map(pd.concat(vol)).fillna(0)
    P = judge_pairs(set(T.res_event_number), dict(zip(T.res_event_number, T.list_day)))
    P = P.merge(T[["res_event_number", "list_day"]], on="res_event_number")
    b = P[P.before]
    g = lambda mask, col="mdr_report_key": b[mask].groupby("res_event_number")[col].nunique()
    T["read"] = T.res_event_number.map(b.groupby("res_event_number").size()).fillna(0).astype(int)                # pairs read, received before the list date
    T["n_strict"] = T.res_event_number.map(g(b.strict)).fillna(0).astype(int)
    T["n_lenient"] = T.res_event_number.map(g(b.lenient)).fillna(0).astype(int)
    T["n_strict_t13"] = T.res_event_number.map(g(b.strict & (b.set == "core_t1t3"))).fillna(0).astype(int)
    first = b[b.strict].assign(lead=lambda d: d.list_day - d.day).groupby("res_event_number").lead.max()
    T["lead_days"] = T.res_event_number.map(first)
    T["in_judge_run"] = T.res_event_number.isin(set(P.res_event_number))
    T["level"] = np.select([T.n_strict > 0, T.n_lenient > 0, (T.vol12 > 0) | (T["read"] > 0)], [3, 2, 1], 0)
    T["cause"] = T.root_cause.map(cause_group)
    T["group"] = np.select([T.reach & T.history, T.reach], ["reachable, history", "reachable, no history"], "not reachable")
    T.to_parquet(CACHE, index=False)
    return T


def table(T, by, label, order=None):
    rows = []
    for k, x in T.groupby(by, observed=True):
        rows.append({label: k, "recalls": len(x), "share": pct(len(x) / len(T)), "on the adopted list": pct(x.on_adopted.mean()),
                     "entries, MAUDE only": pct(x.on_entries_maude.mean()), "on R1": pct(x.on_r1.mean()), "confirmed warning": pct((x.level == 3).mean())})
    R = pd.DataFrame(rows)
    if order is not None:
        R = R.set_index(label).reindex([o for o in order if o in set(R[label])]).reset_index()
    return R.to_string(index=False)


def main():
    T = build() if "rebuild" in sys.argv[1:] or not os.path.exists(CACHE) else pd.read_parquet(CACHE)
    T["trace"] = T.level.map(LEVEL)
    print(f"recalls of {' + '.join(map(str, DEV))}: {len(T):,}; in a judge run (identifier-matched reports in the 36 months before) {pct(T.in_judge_run.mean())}; "
          f"confirmed warning before the list date {pct((T.level == 3).mean())}, confirmed or possible {pct((T.level >= 2).mean())}")
    print("\n== all recalls by group\n" + table(T, "group", "group"))
    for grp in ("reachable, no history", "reachable, history", "not reachable"):
        G = T[T.group == grp]
        print(f"\n== {grp}: {len(G)} recalls, by trace before the list date\n" + table(G, "trace", "trace", list(LEVEL.values())))
        w = G[G.level == 3]
        if len(w):
            n = pd.cut(w.n_strict, [0, 1, 4, 1e9], labels=["1 report", "2 to 4", "5 or more"]).value_counts(sort=False)
            print(f"   confirmed warnings: through T1-T3 {pct((w.n_strict_t13 > 0).mean())}, only through T4 {pct((w.n_strict_t13 == 0).mean())}; "
                  + ", ".join(f"{k}: {v} ({pct(w.on_adopted[pd.cut(w.n_strict, [0, 1, 4, 1e9], labels=['1 report', '2 to 4', '5 or more']) == k].mean())} on the list)" for k, v in n.items())
                  + f"; earliest at least 6 months before the list date {pct((w.lead_days >= 183).mean())}")
    G = T[T.group == "reachable, no history"].copy()
    print("\n== reachable, no history: by root cause of the recall (set after the fact)\n" + table(G, "cause", "root cause"))
    G["reports of 12 months"] = pd.cut(G.vol12, [-1, 0, 2, 10, 100, 1e9], labels=["0", "1-2", "3-10", "11-100", "over 100"])
    print("\n== reachable, no history: by reports of the device in the 12 months before\n" + table(G, "reports of 12 months", "reports of 12 months"))
    print("\n== reachable, no history: trace by root cause (recalls)\n" + pd.crosstab(G.cause, G.trace).reindex(columns=list(LEVEL.values()), fill_value=0).to_string())
    k = G[G.level == 3]
    print(f"\nno-history recalls with a confirmed warning: {len(k)} of {len(G)} ({pct(len(k) / len(G))}); the adopted list holds {int(k.on_adopted.sum())} of them ({pct(k.on_adopted.mean())}), "
          f"R1 {int(k.on_r1.sum())} ({pct(k.on_r1.mean())}); without a confirmed warning: list {pct(G.on_adopted[G.level < 3].mean())}, R1 {pct(G.on_r1[G.level < 3].mean())}")
    print(f"of the {int(G.on_adopted.sum())} no-history recalls on the adopted list, {pct(G.level[G.on_adopted].eq(3).mean())} had a confirmed warning, {pct(G.level[G.on_adopted].le(1).mean())} no warning of any kind")


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    main()
