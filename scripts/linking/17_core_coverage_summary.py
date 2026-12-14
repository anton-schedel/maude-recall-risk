#!/usr/bin/env python3
"""Coverage summary of a core judge run (core_t1t3, default, or core_t4) with twin expansion (same definitions as docs/handoff-2026-10-14.md
section 2): strict = both models SAME_PROBLEM; lenient = either; not echo = neither model attributes the report to an
earlier recall of the device (known_recall NONE/UNCLEAR); confirmed warning = strict and not echo.
Pair shares, recall-level coverage (>= 1 confirmed warning) by class and tier, lead times, report-level split.
Writes data/linking/candidates/<set>_coverage_summary.json and <set>_events.parquet (one row per recall: class, warned,
earliest confirmed warning in days) and prints the summary. With both sets summarised, `combine` adds the recalls that get
their first warning only through T4.
Usage: .venv/bin/python scripts/linking/17_core_coverage_summary.py [core_t1t3|core_t4|combine]"""
import json
import pathlib
import sys

import pandas as pd

C = pathlib.Path(__file__).resolve().parents[2] / "data" / "linking" / "candidates"
M = 30.44
SET = sys.argv[1] if len(sys.argv) > 1 else "core_t1t3"


def combine():
    """recalls of T1-T3 and T4 together: who is warned at all, and who only through T4"""
    a, b = pd.read_parquet(C / "core_t1t3_events.parquet"), pd.read_parquet(C / "core_t4_events.parquet")
    U = a.merge(b, on="res_event_number", how="outer", suffixes=("_13", "_4"))
    U["cls"] = U.cls_13.fillna(U.cls_4)
    for c in ("warned_13", "warned_4", "warned_len_13", "warned_len_4"):
        U[c] = U[c].fillna(False).astype(bool)
    U["warned"], U["only_t4"] = U.warned_13 | U.warned_4, U.warned_4 & ~U.warned_13
    U["earliest"] = U[["earliest_days_13", "earliest_days_4"]].max(axis=1)
    out = {"recalls_in_either_set": int(len(U)), "in_t1t3": int(U.cls_13.notna().sum()), "in_t4": int(U.cls_4.notna().sum()),
           "in_t4_only": int(U.cls_13.isna().sum()),
           "warned_t1t3": int(U.warned_13.sum()), "warned_t4": int(U.warned_4.sum()), "warned_either": int(U.warned.sum()),
           "first_warning_only_through_t4": int(U.only_t4.sum()),
           "warned_either_pct_of_recalls_in_either_set": round(100 * U.warned.mean(), 1),
           "lenient_either_pct": round(100 * (U.warned_len_13 | U.warned_len_4).mean(), 1),
           "by_class": {c: {"n": int(len(x)), "warned_t1t3_pct": round(100 * x.warned_13.mean(), 1), "warned_either_pct": round(100 * x.warned.mean(), 1),
                            "only_t4": int(x.only_t4.sum())} for c, x in U.groupby("cls")},
           "earliest_warning_months_median": {"t1t3": round(float(U.earliest_days_13.median()) / M, 1), "either": round(float(U.earliest.median()) / M, 1)},
           "recalls_moved_earlier_by_t4": int((U.warned_13 & (U.earliest_days_4 > U.earliest_days_13)).sum())}
    (C / "core_t1t4_combined_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if SET == "combine":
    combine()
    sys.exit()


def verdicts(tag):
    rows = []
    with open(C / f"judge_results_{SET}__{tag}__compact.jsonl") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return pd.DataFrame(rows).drop_duplicates("pair_id", keep="last")[["pair_id", "device_match", "problem_match", "known_recall"]]


q, g = verdicts("qwen3_8_flash_next_awq_int4"), verdicts("gemma_4_31b_it")
V = q.merge(g, on="pair_id", how="outer", suffixes=("_q", "_g")).rename(columns={"pair_id": "rep_id"})
S = pd.read_csv(C / f"judge_sample_{SET}.csv.gz", dtype=str, keep_default_na=False,
                usecols=["pair_id", "res_event_number", "tier", "class", "mdr_report_key", "days_before_recall", "known_recalls"])
P = pd.read_parquet(C / f"judge_dups_{SET}.parquet")[["pair_id", "rep_id"]].merge(S, on="pair_id").merge(V, on="rep_id", how="left")
P["days"] = pd.to_numeric(P.days_before_recall, errors="coerce")
both = P.problem_match_q.notna() & P.problem_match_g.notna()
sp = lambda s: s == "SAME_PROBLEM"
named = lambda s: s.fillna("").str.match(r"\d")
P["same_q"], P["same_g"] = sp(P.problem_match_q), sp(P.problem_match_g)
P["strict"] = P.same_q & P.same_g
P["lenient"] = P.same_q | P.same_g
P["echo"] = named(P.known_recall_q) | named(P.known_recall_g)
P["confirmed"] = P.strict & ~P.echo
P["confirmed_len"] = P.lenient & ~P.echo
SAMEDEV = {"SAME_PRODUCT"}
out = {"pairs_total": int(len(P)), "pairs_judged_qwen": int(P.problem_match_q.notna().sum()),
       "pairs_judged_gemma": int(P.problem_match_g.notna().sum()), "pairs_judged_both": int(both.sum())}
B = P[both]
pair = {
    "same product (device label)": {"qwen": (P.device_match_q.isin(SAMEDEV))[P.device_match_q.notna()].mean(),
                                    "gemma": (P.device_match_g.isin(SAMEDEV))[P.device_match_g.notna()].mean(),
                                    "strict": (B.device_match_q.isin(SAMEDEV) & B.device_match_g.isin(SAMEDEV)).mean(),
                                    "lenient": (B.device_match_q.isin(SAMEDEV) | B.device_match_g.isin(SAMEDEV)).mean()},
    "same problem": {"qwen": P.same_q[P.problem_match_q.notna()].mean(), "gemma": P.same_g[P.problem_match_g.notna()].mean(),
                     "strict": B.strict.mean(), "lenient": B.lenient.mean()},
    "same problem and not echo": {"qwen": (P.same_q & ~named(P.known_recall_q))[P.problem_match_q.notna()].mean(),
                                  "gemma": (P.same_g & ~named(P.known_recall_g))[P.problem_match_g.notna()].mean(),
                                  "strict": B.confirmed.mean(), "lenient": B.confirmed_len.mean()},
}
out["pair_shares"] = {k: {m: round(100 * float(v), 1) for m, v in d.items()} for k, d in pair.items()}
out["confirmed_by_tier_pct"] = {t: round(100 * float(x.confirmed.mean()), 1) for t, x in B.groupby("tier")}
# recall level: events whose pairs are judged by both models (an event counts once it has >= 1 judged pair)
E = B.groupby("res_event_number").agg(cls=("class", "first"), warned=("confirmed", "any"), warned_len=("confirmed_len", "any"),
                                      warned_any_strict=("strict", "any"))
out["recalls_with_judged_pairs"] = int(len(E))
out["recalls_in_set"] = int(P.res_event_number.nunique())
out["recalls_warned_pct"] = {"strict (confirmed)": round(100 * E.warned.mean(), 1), "lenient": round(100 * E.warned_len.mean(), 1),
                             "strict incl. echo": round(100 * E.warned_any_strict.mean(), 1)}
out["recalls_warned_by_class_pct"] = {c: {"n": int(len(x)), "warned": round(100 * x.warned.mean(), 1)} for c, x in E.groupby("cls")}
# lead times (days between report receipt and recall initiation)
cp = B[B.confirmed & B.days.notna()]
out["lead_confirmed_pairs_months"] = {"median": round(float(cp.days.median()) / M, 1), "p75": round(float(cp.days.quantile(0.75)) / M, 1)}
first = cp.groupby("res_event_number").days.max()
out["earliest_warning_per_recall_months"] = {"median": round(float(first.median()) / M, 1),
                                             "share_ge_6m_pct": round(100 * float((first >= 6 * M).mean()), 1),
                                             "share_ge_12m_pct": round(100 * float((first >= 12 * M).mean()), 1)}
# report level, fully judged reports: no history (no earlier recall listed) vs history
P["has_known"] = P.known_recalls != ""          # not "hist": DataFrame.hist is a method
R = P.groupby("mdr_report_key").agg(full=("rep_id", "size"), judged=("problem_match_g", "count"), judged_q=("problem_match_q", "count"),
                                    has_known=("has_known", "any"), conf=("confirmed", "any"),
                                    strict=("strict", "any"), echo=("echo", "any"))
R = R[(R.judged == R.full) & (R.judged_q == R.full)]
nh, hh = R[~R.has_known], R[R.has_known]
out["reports_fully_judged"] = int(len(R))
out["report_level_pct"] = {
    "no history: confirmed warning": round(100 * nh.conf.mean(), 1),
    "history: new warning (strict, not echo)": round(100 * hh.conf.mean(), 1),
    "history: repeat (strict, echo)": round(100 * (~hh.conf & hh.strict).mean(), 1),
    "history: echo by text only": round(100 * (~hh.strict & hh.echo).mean(), 1),
    "history: unrelated": round(100 * (~hh.strict & ~hh.echo).mean(), 1),
    "share of reports in history class": round(100 * R.has_known.mean(), 1)}
# agreement: which judge calls a pair a warning (same problem and not attributed to an earlier recall by that judge)
wq = B.same_q & ~named(B.known_recall_q)
wg = B.same_g & ~named(B.known_recall_g)
out["agreement_pairs"] = {"pairs judged by both": int(len(B)), "warning by both (strict confirmed)": int(B.confirmed.sum()),
                          "warning by Qwen only": int((wq & ~B.confirmed).sum()), "warning by Gemma only": int((wg & ~B.confirmed).sum()),
                          "warning by Qwen (total)": int(wq.sum()), "warning by Gemma (total)": int(wg.sum()),
                          "same problem by both": int(B.strict.sum()), "same problem by Qwen only": int((B.same_q & ~B.same_g).sum()),
                          "same problem by Gemma only": int((B.same_g & ~B.same_q).sum())}
Ea = B.assign(wq=wq, wg=wg).groupby("res_event_number").agg(both=("confirmed", "any"), q=("wq", "any"), g=("wg", "any"))
out["agreement_recalls"] = {"recalls with judged pairs": int(len(Ea)), "warned by both (same pair)": int(Ea.both.sum()),
                            "warned by Qwen (any pair)": int(Ea.q.sum()), "warned by Gemma (any pair)": int(Ea.g.sum()),
                            "warned by Qwen only": int((Ea.q & ~Ea.g).sum()), "warned by Gemma only": int((Ea.g & ~Ea.q).sum()),
                            "warned by neither": int((~Ea.q & ~Ea.g).sum())}
out["distinct_reports_with_confirmed_warning"] = int(B[B.confirmed].mdr_report_key.nunique())
out["distinct_reports_judged_by_both"] = int(B.mdr_report_key.nunique())
(C / f"{SET}_coverage_summary.json").write_text(json.dumps(out, indent=2))
E.join(first.rename("earliest_days")).reset_index().to_parquet(C / f"{SET}_events.parquet", index=False)
print(json.dumps(out, indent=2))
