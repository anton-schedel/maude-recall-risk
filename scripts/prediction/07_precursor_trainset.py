#!/usr/bin/env python3
"""Training set of the precursor model for one cutoff (spec S4.1).

strict = both models SAME_PROBLEM, twins expanded via rep_id; repeat = either model names an earlier known recall.
Reports with only T4 candidates are excluded from the negatives (no verdict). Reports never in the candidate table are
negatives (no recall of a matching device ahead within the 36-month window), subsampled to NEG_RATIO x positives.

Caveat: the candidate table caps pools at 5,000 reports per recall (handoff item 6), so a few true precursors of
very large recalls can sit among these negatives.

Usage: .venv/bin/python scripts/prediction/07_precursor_trainset.py <cutoff YYYYMMDD> [window_days=365]
"""

import contextlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pred_rules import CAND, PRED, Day, precursor_labels, ymd_to_day  # noqa: E402

JUDGES = ("qwen3_8_flash_next_awq_int4", "gemma_4_31b_it")  # the two models that judged every pair
NEG_RATIO = 10  # negatives without any candidate recall per positive
DEFAULT_WINDOW_DAYS = 365
JUDGED_TIERS = ["T1", "T2", "T3"]  # candidates of these tiers have verdicts
NO_KNOWN_RECALL = ["NONE", "UNCLEAR"]  # values of known_recall that do not name an earlier recall
LABEL_COLUMNS = ["mdr_report_key", "label", "repeat"]


def verdicts(judge: str) -> pd.DataFrame:
    """The last verdict of one judge per pair: pair_id, problem_match, known_recall. Broken lines are skipped."""
    rows = []
    with open(CAND / f"judge_results_core_t1t3__{judge}__compact.jsonl") as lines:
        for line in lines:
            with contextlib.suppress(json.JSONDecodeError):
                rows.append(json.loads(line))
    return pd.DataFrame(rows).drop_duplicates("pair_id", keep="last")[["pair_id", "problem_match", "known_recall"]]


def judged_pairs() -> pd.DataFrame:
    """Every judged report-recall pair with the combined verdict of the two judges (columns strict, repeat)."""
    first, second = verdicts(JUDGES[0]), verdicts(JUDGES[1])
    combined = first.merge(second, on="pair_id", suffixes=("_q", "_g")).rename(columns={"pair_id": "rep_id"})
    combined["strict"] = (combined.problem_match_q == "SAME_PROBLEM") & (combined.problem_match_g == "SAME_PROBLEM")
    combined["repeat"] = ~combined.known_recall_q.isin(NO_KNOWN_RECALL) | ~combined.known_recall_g.isin(NO_KNOWN_RECALL)
    sample = pd.read_csv(
        CAND / "judge_sample_core_t1t3.csv.gz",
        dtype=str,
        keep_default_na=False,
        usecols=["pair_id", "res_event_number", "mdr_report_key"],
    )
    return (
        pd.read_parquet(CAND / "judge_dups_core_t1t3.parquet")
        .merge(combined[["rep_id", "strict", "repeat"]], on="rep_id")
        .merge(sample, on="pair_id")
    )


def candidates_known_at(cutoff: Day, recalls: pd.DataFrame) -> pd.DataFrame:
    """Candidate report-recall links of the recalls public by the cutoff: res_event_number, mdr_report_key, tier."""
    candidates = pd.read_parquet(
        CAND / "candidate_table.parquet", columns=["res_event_number", "mdr_report_key", "tier"]
    )
    candidates["mdr_report_key"] = candidates.mdr_report_key.astype(str)
    candidates["res_event_number"] = candidates.res_event_number.astype(str)
    # only candidates of recalls public by the cutoff are knowable then (final review I3)
    return candidates[candidates.res_event_number.isin(set(recalls.res_event_number[recalls.day_public <= cutoff]))]


def visible_texts(report_keys: set[str], cutoff: Day) -> pd.Series:
    """The text of each report as visible at the cutoff: its entries joined, description before narrative."""
    text_files = sorted((PRED / "texts").glob("*.parquet"))
    entries = pd.concat(
        part[(part.mdr_report_key.isin(report_keys)) & (part.day <= cutoff)]
        for part in (pd.read_parquet(path) for path in text_files)
    )
    entries = entries.sort_values(["mdr_report_key", "kind", "seq"])  # desc before mfr, entries in order
    return entries.groupby("mdr_report_key").text.apply(lambda texts: " ".join(texts)).rename("text")


def main() -> None:
    """Label the reports as known at the cutoff, attach their visible text and write the training set."""
    cutoff = ymd_to_day(sys.argv[1])
    if cutoff is None:
        raise SystemExit(f"not a date YYYYMMDD: {sys.argv[1]}")
    window = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_WINDOW_DAYS

    pairs = judged_pairs()
    recalls = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
    reports = pd.concat(
        pd.read_parquet(path, columns=["mdr_report_key", "day_received"])
        for path in sorted((PRED / "reports").glob("*.parquet"))
    )
    pairs = pairs.merge(recalls, on="res_event_number").merge(reports, on="mdr_report_key")
    candidates = candidates_known_at(cutoff, recalls)
    judged_reports = set(candidates.mdr_report_key[candidates.tier.isin(JUDGED_TIERS)])
    t4_only = set(candidates.mdr_report_key) - judged_reports
    labels = precursor_labels(pairs, t4_only, cutoff, window)

    # reports with no candidate recall at all: negatives if their window is closed, subsampled
    reports = reports[reports.day_received + window <= cutoff]  # only reports whose window closed by the cutoff
    without_candidate = reports[~reports.mdr_report_key.isin(set(candidates.mdr_report_key))]
    n_negatives = NEG_RATIO * int((labels.label == 1).sum())
    without_candidate = without_candidate.sample(n=min(n_negatives, len(without_candidate)), random_state=0).assign(
        label=0, repeat=False
    )
    labels = pd.concat([labels, without_candidate[LABEL_COLUMNS]]).drop_duplicates("mdr_report_key")
    labels = labels.merge(reports, on="mdr_report_key")
    labels = labels.merge(visible_texts(set(labels.mdr_report_key), cutoff), left_on="mdr_report_key", right_index=True)

    (PRED / "train").mkdir(exist_ok=True)
    out = PRED / "train" / f"precursor_cutoff{sys.argv[1][:4]}.parquet"
    labels.to_parquet(out, index=False, compression="zstd")
    print(
        f"{out.name}: {len(labels):,} reports, positives {int(labels.label.sum()):,} "
        f"(repeat {int(labels.repeat.sum()):,}), negatives {int((labels.label == 0).sum()):,}; "
        f"judged pairs used {len(pairs):,}"
    )


if __name__ == "__main__":
    main()
