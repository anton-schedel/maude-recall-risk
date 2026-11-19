"""EXPLORATORY (P3 step 1): training and check pairs for a "same problem" matcher (report narrative vs recall reason),
learned from the core_t1t3 judge verdicts. Clean labels only: positive = both judges SAME_PROBLEM, negative = both
UNRELATED (RELATED_PROBLEM, UNCLEAR and disagreements dropped).
Time-correct: training pairs only from recalls initiated AND made public before 2017-01-01 (the validation alarms start
2017-01); check pairs from recalls initiated 2018-2020 (validation years, never trained on).
Writes data/prediction/exploratory/matcher_pairs.parquet (text_a = narrative, text_b = recall reason, label, split).
Usage: .venv/bin/python scripts/prediction/exploratory/26_matcher_trainset.py"""
import json
from datetime import date

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis/"
C = ROOT + "data/linking/candidates/"
CUT = date(2017, 1, 1).toordinal()


def verdicts(tag):
    rows = []
    with open(C + f"judge_results_core_t1t3__{tag}__compact.jsonl") as fh:
        for line in fh:
            try:
                d = json.loads(line)
                rows.append((d["pair_id"], d["problem_match"]))
            except (json.JSONDecodeError, KeyError):
                pass
    return pd.DataFrame(rows, columns=["rep_id", "pm"]).drop_duplicates("rep_id", keep="last")


V = verdicts("qwen3_8_flash_next_awq_int4").merge(verdicts("gemma_4_31b_it"), on="rep_id", suffixes=("_q", "_g"))
V["label"] = np.where((V.pm_q == "SAME_PROBLEM") & (V.pm_g == "SAME_PROBLEM"), 1,
                      np.where((V.pm_q == "UNRELATED") & (V.pm_g == "UNRELATED"), 0, -1))
V = V[V.label >= 0]
# representatives only (twins share the prompt, so they add no new text)
S = pd.read_csv(C + "judge_sample_core_t1t3.csv.gz", dtype=str, keep_default_na=False, usecols=["pair_id", "res_event_number", "mdr_report_key"])
S = S.rename(columns={"pair_id": "rep_id"}).merge(V[["rep_id", "label"]], on="rep_id")
rec = pd.read_parquet(ROOT + "data/prediction/recalls.parquet", columns=["res_event_number", "day_init", "day_public", "reason"])
S = S.merge(rec, on="res_event_number")
S = S[S.reason.str.len() >= 20]
S["split"] = np.where((S.day_init < CUT) & (S.day_public < CUT), "train",
                      np.where((S.day_init >= date(2018, 1, 1).toordinal()) & (S.day_init < date(2021, 1, 1).toordinal()), "check", ""))
S = S[S.split != ""]
print(S.groupby(["split", "label"]).size().to_string(), flush=True)
rng = np.random.default_rng(0)
parts = []
for sp, n_pos in (("train", 150_000), ("check", 20_000)):
    x = S[S.split == sp]
    pos, neg = x[x.label == 1], x[x.label == 0]
    parts.append(pos.sample(min(n_pos, len(pos)), random_state=1))
    parts.append(neg.sample(min(2 * n_pos, len(neg)), random_state=2))
P = pd.concat(parts)
# 5% of the training RECALLS held out for early stopping (no recall in both)
ev = P[P.split == "train"].res_event_number.unique()
dev = set(rng.choice(ev, size=max(1, len(ev) // 20), replace=False))
P.loc[(P.split == "train") & P.res_event_number.isin(dev), "split"] = "dev"
N = pd.read_csv(C + "narratives_core_t1t3.csv.gz", dtype=str, keep_default_na=False, usecols=["mdr_report_key", "narrative"])
N = N.drop_duplicates("mdr_report_key").set_index("mdr_report_key").narrative
P["text_a"] = P.mdr_report_key.map(N).fillna("").str.replace(r"\(B\)\(\d\)", " ", regex=True).str.slice(0, 1500)
P["text_b"] = P.reason.str.slice(0, 1500)
P = P[P.text_a.str.strip().str.len() >= 20]
P[["res_event_number", "mdr_report_key", "text_a", "text_b", "label", "split"]].to_parquet(ROOT + "data/prediction/exploratory/matcher_pairs.parquet", index=False)
print(P.groupby(["split", "label"]).size().to_string(), "\nrecalls per split:", P.groupby("split").res_event_number.nunique().to_dict(), flush=True)
