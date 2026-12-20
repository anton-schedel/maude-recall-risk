#!/usr/bin/env python3
"""Coverage summary of a core judge run (core_t1t3, default, or core_t4) with twin expansion (same definitions as
docs/handoff-2026-10-14.md section 2): strict = both models SAME_PROBLEM; lenient = either; not echo = neither model
attributes the report to an earlier recall of the device (known_recall NONE/UNCLEAR); confirmed warning = strict and
not echo.
Pair shares, recall-level coverage (>= 1 confirmed warning) by class and tier, lead times, report-level split.
Writes data/linking/candidates/<set>_coverage_summary.json and <set>_events.parquet (one row per recall: class, warned,
earliest confirmed warning in days) and prints the summary. With both sets summarised, `combine` adds the recalls that
get their first warning only through T4.
Usage: .venv/bin/python scripts/linking/17_core_coverage_summary.py [core_t1t3|core_t4|combine]
"""

import contextlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

type Summary = dict[str, Any]

C = Path(__file__).resolve().parents[2] / "data" / "linking" / "candidates"
M = 30.44  # days per month
DEFAULT_SET = "core_t1t3"
QWEN = "qwen3_8_flash_next_awq_int4"
GEMMA = "gemma_4_31b_it"
SAMEDEV = {"SAME_PRODUCT"}
VERDICT_COLUMNS = ["pair_id", "device_match", "problem_match", "known_recall"]
SAMPLE_COLUMNS = [
    "pair_id",
    "res_event_number",
    "tier",
    "class",
    "mdr_report_key",
    "days_before_recall",
    "known_recalls",
]


def combine() -> None:
    """Recalls of T1-T3 and T4 together: who is warned at all, and who only through T4."""
    t1t3, t4 = pd.read_parquet(C / "core_t1t3_events.parquet"), pd.read_parquet(C / "core_t4_events.parquet")
    recalls = t1t3.merge(t4, on="res_event_number", how="outer", suffixes=("_13", "_4"))
    recalls["cls"] = recalls.cls_13.fillna(recalls.cls_4)
    for column in ("warned_13", "warned_4", "warned_len_13", "warned_len_4"):
        recalls[column] = recalls[column].fillna(False).astype(bool)
    recalls["warned"] = recalls.warned_13 | recalls.warned_4
    recalls["only_t4"] = recalls.warned_4 & ~recalls.warned_13
    recalls["earliest"] = recalls[["earliest_days_13", "earliest_days_4"]].max(axis=1)
    out = {
        "recalls_in_either_set": int(len(recalls)),
        "in_t1t3": int(recalls.cls_13.notna().sum()),
        "in_t4": int(recalls.cls_4.notna().sum()),
        "in_t4_only": int(recalls.cls_13.isna().sum()),
        "warned_t1t3": int(recalls.warned_13.sum()),
        "warned_t4": int(recalls.warned_4.sum()),
        "warned_either": int(recalls.warned.sum()),
        "first_warning_only_through_t4": int(recalls.only_t4.sum()),
        "warned_either_pct_of_recalls_in_either_set": round(100 * recalls.warned.mean(), 1),
        "lenient_either_pct": round(100 * (recalls.warned_len_13 | recalls.warned_len_4).mean(), 1),
        "by_class": {
            name: {
                "n": int(len(group)),
                "warned_t1t3_pct": round(100 * group.warned_13.mean(), 1),
                "warned_either_pct": round(100 * group.warned.mean(), 1),
                "only_t4": int(group.only_t4.sum()),
            }
            for name, group in recalls.groupby("cls")
        },
        "earliest_warning_months_median": {
            "t1t3": round(float(recalls.earliest_days_13.median()) / M, 1),
            "either": round(float(recalls.earliest.median()) / M, 1),
        },
        "recalls_moved_earlier_by_t4": int(
            (recalls.warned_13 & (recalls.earliest_days_4 > recalls.earliest_days_13)).sum()
        ),
    }
    (C / "core_t1t4_combined_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def verdicts(set_name: str, tag: str) -> pd.DataFrame:
    """The last verdict of one model per judged prompt: pair_id, device_match, problem_match, known_recall."""
    rows = []
    with open(C / f"judge_results_{set_name}__{tag}__compact.jsonl") as handle:
        for line in handle:
            with contextlib.suppress(json.JSONDecodeError):
                rows.append(json.loads(line))
    return pd.DataFrame(rows).drop_duplicates("pair_id", keep="last")[VERDICT_COLUMNS]


def is_same_problem(labels: pd.Series) -> pd.Series:
    """Whether the problem label is SAME_PROBLEM."""
    return labels == "SAME_PROBLEM"


def names_recall(known_recall: pd.Series) -> pd.Series:
    """Whether the model attributes the report to an earlier recall (the answer starts with its number)."""
    return known_recall.fillna("").str.match(r"\d")


def judged_pairs(set_name: str) -> pd.DataFrame:
    """Every pair of the set (twins expanded) with the verdicts of both models and the derived flags.

    strict = both models SAME_PROBLEM, lenient = either, echo = a model names an earlier recall,
    confirmed = strict and not echo, confirmed_len = lenient and not echo.
    """
    both_verdicts = (
        verdicts(set_name, QWEN)
        .merge(verdicts(set_name, GEMMA), on="pair_id", how="outer", suffixes=("_q", "_g"))
        .rename(columns={"pair_id": "rep_id"})
    )
    sample = pd.read_csv(
        C / f"judge_sample_{set_name}.csv.gz", dtype=str, keep_default_na=False, usecols=SAMPLE_COLUMNS
    )
    pairs = (
        pd.read_parquet(C / f"judge_dups_{set_name}.parquet")[["pair_id", "rep_id"]]
        .merge(sample, on="pair_id")
        .merge(both_verdicts, on="rep_id", how="left")
    )
    pairs["days"] = pd.to_numeric(pairs.days_before_recall, errors="coerce")
    pairs["same_q"], pairs["same_g"] = is_same_problem(pairs.problem_match_q), is_same_problem(pairs.problem_match_g)
    pairs["strict"] = pairs.same_q & pairs.same_g
    pairs["lenient"] = pairs.same_q | pairs.same_g
    pairs["echo"] = names_recall(pairs.known_recall_q) | names_recall(pairs.known_recall_g)
    pairs["confirmed"] = pairs.strict & ~pairs.echo
    pairs["confirmed_len"] = pairs.lenient & ~pairs.echo
    return pairs


def pair_shares(pairs: pd.DataFrame, judged_by_both: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Share of the pairs with each verdict: per model, strict (both models) and lenient (either), in percent."""
    has_q, has_g = pairs.problem_match_q.notna(), pairs.problem_match_g.notna()
    same_device_q = judged_by_both.device_match_q.isin(SAMEDEV)
    same_device_g = judged_by_both.device_match_g.isin(SAMEDEV)
    shares = {
        "same product (device label)": {
            "qwen": (pairs.device_match_q.isin(SAMEDEV))[pairs.device_match_q.notna()].mean(),
            "gemma": (pairs.device_match_g.isin(SAMEDEV))[pairs.device_match_g.notna()].mean(),
            "strict": (same_device_q & same_device_g).mean(),
            "lenient": (same_device_q | same_device_g).mean(),
        },
        "same problem": {
            "qwen": pairs.same_q[has_q].mean(),
            "gemma": pairs.same_g[has_g].mean(),
            "strict": judged_by_both.strict.mean(),
            "lenient": judged_by_both.lenient.mean(),
        },
        "same problem and not echo": {
            "qwen": (pairs.same_q & ~names_recall(pairs.known_recall_q))[has_q].mean(),
            "gemma": (pairs.same_g & ~names_recall(pairs.known_recall_g))[has_g].mean(),
            "strict": judged_by_both.confirmed.mean(),
            "lenient": judged_by_both.confirmed_len.mean(),
        },
    }
    return {
        name: {reader: round(100 * float(value), 1) for reader, value in by_reader.items()}
        for name, by_reader in shares.items()
    }


def report_level(pairs: pd.DataFrame) -> tuple[int, dict[str, float]]:
    """Report level, fully judged reports: no history (no earlier recall listed) vs history.

    Returns the number of fully judged reports and the shares in percent.
    """
    pairs["has_known"] = pairs.known_recalls != ""  # not "hist": DataFrame.hist is a method
    reports = pairs.groupby("mdr_report_key").agg(
        full=("rep_id", "size"),
        judged=("problem_match_g", "count"),
        judged_q=("problem_match_q", "count"),
        has_known=("has_known", "any"),
        conf=("confirmed", "any"),
        strict=("strict", "any"),
        echo=("echo", "any"),
    )
    reports = reports[(reports.judged == reports.full) & (reports.judged_q == reports.full)]
    no_history, history = reports[~reports.has_known], reports[reports.has_known]
    shares = {
        "no history: confirmed warning": round(100 * no_history.conf.mean(), 1),
        "history: new warning (strict, not echo)": round(100 * history.conf.mean(), 1),
        "history: repeat (strict, echo)": round(100 * (~history.conf & history.strict).mean(), 1),
        "history: echo by text only": round(100 * (~history.strict & history.echo).mean(), 1),
        "history: unrelated": round(100 * (~history.strict & ~history.echo).mean(), 1),
        "share of reports in history class": round(100 * reports.has_known.mean(), 1),
    }
    return int(len(reports)), shares


def agreement(judged_by_both: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
    """Agreement of the two judges on warnings, at pair level and at recall level.

    A judge calls a pair a warning if it says same problem and does not attribute the report to an earlier recall.
    """
    warning_q = judged_by_both.same_q & ~names_recall(judged_by_both.known_recall_q)
    warning_g = judged_by_both.same_g & ~names_recall(judged_by_both.known_recall_g)
    pairs = {
        "pairs judged by both": int(len(judged_by_both)),
        "warning by both (strict confirmed)": int(judged_by_both.confirmed.sum()),
        "warning by Qwen only": int((warning_q & ~judged_by_both.confirmed).sum()),
        "warning by Gemma only": int((warning_g & ~judged_by_both.confirmed).sum()),
        "warning by Qwen (total)": int(warning_q.sum()),
        "warning by Gemma (total)": int(warning_g.sum()),
        "same problem by both": int(judged_by_both.strict.sum()),
        "same problem by Qwen only": int((judged_by_both.same_q & ~judged_by_both.same_g).sum()),
        "same problem by Gemma only": int((judged_by_both.same_g & ~judged_by_both.same_q).sum()),
    }
    by_recall = (
        judged_by_both.assign(wq=warning_q, wg=warning_g)
        .groupby("res_event_number")
        .agg(both=("confirmed", "any"), q=("wq", "any"), g=("wg", "any"))
    )
    recalls = {
        "recalls with judged pairs": int(len(by_recall)),
        "warned by both (same pair)": int(by_recall.both.sum()),
        "warned by Qwen (any pair)": int(by_recall.q.sum()),
        "warned by Gemma (any pair)": int(by_recall.g.sum()),
        "warned by Qwen only": int((by_recall.q & ~by_recall.g).sum()),
        "warned by Gemma only": int((by_recall.g & ~by_recall.q).sum()),
        "warned by neither": int((~by_recall.q & ~by_recall.g).sum()),
    }
    return pairs, recalls


def summarise(set_name: str) -> None:
    """Write and print the coverage summary of one core set, and write its table of recalls."""
    pairs = judged_pairs(set_name)
    both = pairs.problem_match_q.notna() & pairs.problem_match_g.notna()
    out: Summary = {
        "pairs_total": int(len(pairs)),
        "pairs_judged_qwen": int(pairs.problem_match_q.notna().sum()),
        "pairs_judged_gemma": int(pairs.problem_match_g.notna().sum()),
        "pairs_judged_both": int(both.sum()),
    }
    judged_by_both = pairs[both]
    out["pair_shares"] = pair_shares(pairs, judged_by_both)
    out["confirmed_by_tier_pct"] = {
        tier: round(100 * float(group.confirmed.mean()), 1) for tier, group in judged_by_both.groupby("tier")
    }
    # recall level: events whose pairs are judged by both models (an event counts once it has >= 1 judged pair)
    recalls = judged_by_both.groupby("res_event_number").agg(
        cls=("class", "first"),
        warned=("confirmed", "any"),
        warned_len=("confirmed_len", "any"),
        warned_any_strict=("strict", "any"),
    )
    out["recalls_with_judged_pairs"] = int(len(recalls))
    out["recalls_in_set"] = int(pairs.res_event_number.nunique())
    out["recalls_warned_pct"] = {
        "strict (confirmed)": round(100 * recalls.warned.mean(), 1),
        "lenient": round(100 * recalls.warned_len.mean(), 1),
        "strict incl. echo": round(100 * recalls.warned_any_strict.mean(), 1),
    }
    out["recalls_warned_by_class_pct"] = {
        name: {"n": int(len(group)), "warned": round(100 * group.warned.mean(), 1)}
        for name, group in recalls.groupby("cls")
    }
    # lead times (days between report receipt and recall initiation)
    confirmed_pairs = judged_by_both[judged_by_both.confirmed & judged_by_both.days.notna()]
    out["lead_confirmed_pairs_months"] = {
        "median": round(float(confirmed_pairs.days.median()) / M, 1),
        "p75": round(float(confirmed_pairs.days.quantile(0.75)) / M, 1),
    }
    earliest = confirmed_pairs.groupby("res_event_number").days.max()
    out["earliest_warning_per_recall_months"] = {
        "median": round(float(earliest.median()) / M, 1),
        "share_ge_6m_pct": round(100 * float((earliest >= 6 * M).mean()), 1),
        "share_ge_12m_pct": round(100 * float((earliest >= 12 * M).mean()), 1),
    }
    out["reports_fully_judged"], out["report_level_pct"] = report_level(pairs)
    out["agreement_pairs"], out["agreement_recalls"] = agreement(judged_by_both)
    out["distinct_reports_with_confirmed_warning"] = int(
        judged_by_both[judged_by_both.confirmed].mdr_report_key.nunique()
    )
    out["distinct_reports_judged_by_both"] = int(judged_by_both.mdr_report_key.nunique())
    (C / f"{set_name}_coverage_summary.json").write_text(json.dumps(out, indent=2))
    recalls.join(earliest.rename("earliest_days")).reset_index().to_parquet(
        C / f"{set_name}_events.parquet", index=False
    )
    print(json.dumps(out, indent=2))


def main() -> None:
    """Summarise the set given as argument, or combine the two summarised sets."""
    set_name = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SET
    if set_name == "combine":
        combine()
        sys.exit()
    summarise(set_name)


if __name__ == "__main__":
    main()
