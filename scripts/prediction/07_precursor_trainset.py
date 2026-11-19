#!/usr/bin/env python3
"""Training set of the precursor model for one cutoff (spec S4.1): strict = both models SAME_PROBLEM,
twins expanded via rep_id; repeat = either model names an earlier known recall. Reports with only T4 candidates
are excluded from the negatives (no verdict). Reports never in the candidate table are negatives (no recall of a
matching device ahead within the 36-month window), subsampled to NEG_RATIO x positives.
Caveat: the candidate table caps pools at 5,000 reports per recall (handoff item 6), so a few true precursors of
very large recalls can sit among these negatives.
Usage: .venv/bin/python scripts/prediction/07_precursor_trainset.py <cutoff YYYYMMDD> [window_days=365]"""
import json
import sys

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from pred_rules import CAND, PRED, precursor_labels, ymd_to_day  # noqa: E402

NEG_RATIO = 10
cutoff = ymd_to_day(sys.argv[1]); window = int(sys.argv[2]) if len(sys.argv) > 2 else 365


def verdicts(tag):
    rows = []
    with open(CAND / f"judge_results_core_t1t3__{tag}__compact.jsonl") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return pd.DataFrame(rows).drop_duplicates("pair_id", keep="last")[["pair_id", "problem_match", "known_recall"]]


q, g = verdicts("qwen3_8_flash_next_awq_int4"), verdicts("gemma_4_31b_it")
V = q.merge(g, on="pair_id", suffixes=("_q", "_g")).rename(columns={"pair_id": "rep_id"})
V["strict"] = (V.problem_match_q == "SAME_PROBLEM") & (V.problem_match_g == "SAME_PROBLEM")
V["repeat"] = ~V.known_recall_q.isin(["NONE", "UNCLEAR"]) | ~V.known_recall_g.isin(["NONE", "UNCLEAR"])
S = pd.read_csv(CAND / "judge_sample_core_t1t3.csv.gz", dtype=str, keep_default_na=False, usecols=["pair_id", "res_event_number", "mdr_report_key"])
pairs = pd.read_parquet(CAND / "judge_dups_core_t1t3.parquet").merge(V[["rep_id", "strict", "repeat"]], on="rep_id").merge(S, on="pair_id")
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rep = pd.concat(pd.read_parquet(f, columns=["mdr_report_key", "day_received"]) for f in sorted((PRED / "reports").glob("*.parquet")))
pairs = pairs.merge(rec, on="res_event_number").merge(rep, on="mdr_report_key")
C = pd.read_parquet(CAND / "candidate_table.parquet", columns=["res_event_number", "mdr_report_key", "tier"])
C["mdr_report_key"] = C.mdr_report_key.astype(str); C["res_event_number"] = C.res_event_number.astype(str)
# only candidates of recalls public by the cutoff are knowable then (final review I3)
C = C[C.res_event_number.isin(set(rec.res_event_number[rec.day_public <= cutoff]))]
t13 = set(C.mdr_report_key[C.tier.isin(["T1", "T2", "T3"])])
t4_only = set(C.mdr_report_key) - t13
L = precursor_labels(pairs, t4_only, cutoff, window)
# reports with no candidate recall at all: negatives if their window is closed, subsampled
rep = rep[rep.day_received + window <= cutoff]             # explicit: only reports whose window closed by the cutoff
none = rep[~rep.mdr_report_key.isin(set(C.mdr_report_key))]
n_neg = NEG_RATIO * int((L.label == 1).sum())
none = none.sample(n=min(n_neg, len(none)), random_state=0).assign(label=0, repeat=False)
L = pd.concat([L, none[["mdr_report_key", "label", "repeat"]]]).drop_duplicates("mdr_report_key")
L = L.merge(rep, on="mdr_report_key")
keys = set(L.mdr_report_key)
T = pd.concat(t[(t.mdr_report_key.isin(keys)) & (t.day <= cutoff)] for t in
              (pd.read_parquet(f) for f in sorted((PRED / "texts").glob("*.parquet"))))
T = T.sort_values(["mdr_report_key", "kind", "seq"])          # desc before mfr, entries in order
txt = T.groupby("mdr_report_key").text.apply(lambda s: " ".join(s)).rename("text")
L = L.merge(txt, left_on="mdr_report_key", right_index=True)
(PRED / "train").mkdir(exist_ok=True)
out = PRED / "train" / f"precursor_cutoff{sys.argv[1][:4]}.parquet"
L.to_parquet(out, index=False, compression="zstd")
print(f"{out.name}: {len(L):,} reports, positives {int(L.label.sum()):,} (repeat {int(L.repeat.sum()):,}), "
      f"negatives {int((L.label == 0).sum()):,}; judged pairs used {len(pairs):,}")
