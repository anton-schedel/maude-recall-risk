"""EXPLORATORY (premise check B, laptop): inputs for 38_emergence_premise.py (server GPU).
Cases: recalls initiated 2014-2016 without a recall of the device public in the 36 months before (as 35_...), their
company boxes and initiation month; precursors: reports of the core_t1t3 run CONFIRMED for that recall (both judges
SAME_PROBLEM, neither names an earlier recall), with twin expansion; controls: up to 1,500 boxes of the same product
codes without any recall 2011-2018 that have reports 2013-2016.
Writes data/prediction/exploratory/emergence_{cases,precursors,controls}.parquet
Usage: .venv/bin/python scripts/prediction/exploratory/37_emergence_prep.py"""
import json
import sys
from datetime import date

import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis/"
sys.path.insert(0, ROOT + "scripts/prediction")
from pred_rules import PRED, day_to_mi  # noqa: E402

C = ROOT + "data/linking/candidates/"
S = ROOT + "data/prediction/exploratory/"
BOX = ["firm_key", "product_code"]
D0, D1 = date(2014, 1, 1).toordinal(), date(2017, 1, 1).toordinal()
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
cases = rb[(rb.day_init >= D0) & (rb.day_init < D1) & ~rb.res_event_number.isin(set(h.res_event_number))].copy()
cases["init_mi"] = cases.day_init.map(day_to_mi)
cases[["res_event_number", *BOX, "init_mi"]].to_parquet(S + "emergence_cases.parquet", index=False)


def verdicts(tag):
    rows = []
    for line in open(C + f"judge_results_core_t1t3__{tag}__compact.jsonl"):
        try:
            d = json.loads(line)
            rows.append((d["pair_id"], d["problem_match"], d["known_recall"]))
        except (json.JSONDecodeError, KeyError):
            pass
    return pd.DataFrame(rows, columns=["rep_id", "pm", "kr"]).drop_duplicates("rep_id", keep="last")


V = verdicts("qwen3_8_flash_next_awq_int4").merge(verdicts("gemma_4_31b_it"), on="rep_id", suffixes=("_q", "_g"))
named = lambda s: s.fillna("").str.match(r"\d")
V = V[(V.pm_q == "SAME_PROBLEM") & (V.pm_g == "SAME_PROBLEM") & ~named(V.kr_q) & ~named(V.kr_g)]
Sm = pd.read_csv(C + "judge_sample_core_t1t3.csv.gz", dtype=str, keep_default_na=False, usecols=["pair_id", "res_event_number", "mdr_report_key"])
Sm = Sm[Sm.res_event_number.isin(set(cases.res_event_number))]
P = pd.read_parquet(C + "judge_dups_core_t1t3.parquet")[["pair_id", "rep_id"]].merge(Sm, on="pair_id")
P = P[P.rep_id.isin(set(V.rep_id))][["mdr_report_key", "res_event_number"]].drop_duplicates()
P.to_parquet(S + "emergence_precursors.parquet", index=False)
rep = pd.read_parquet(S + "matcher_reports.parquet", columns=[*BOX, "mi"])
rep = rep[(rep.mi >= 2013 * 12) & (rep.mi < 2017 * 12) & rep.product_code.isin(set(cases.product_code))]
ever = set(map(tuple, rb[(rb.day_init >= date(2011, 1, 1).toordinal()) & (rb.day_init < date(2019, 1, 1).toordinal())][BOX].values))
cand = rep[BOX].drop_duplicates()
cand = cand[[tuple(x) not in ever for x in cand.values]]
cand.sample(min(1500, len(cand)), random_state=0).to_parquet(S + "emergence_controls.parquet", index=False)
print(f"cases: {cases.res_event_number.nunique():,} recalls on {cases[BOX].drop_duplicates().shape[0]:,} boxes; confirmed precursor "
      f"pairs {len(P):,} for {P.res_event_number.nunique():,} recalls; control boxes {min(1500, len(cand)):,}", flush=True)
