"""EXPLORATORY (report triage, bar fixed in docs/prediction-baselines-2026-10.md section 16 before running):
which reports should a reviewer read first? Stream = manufacturer narratives (mfr_scores) of device boxes without a recall
public in the 36 months before the visibility month; cohorts 2017 (development), 2018, 2019. Positive report = confirmed
warning (core_t1t3 strict, no named recall, twin expansion) for a recall of the same box initiated after the report
month and before 2021. Rankings inside each month: random, severity first, reader, matcher, severity then reader,
reader + matcher. Metrics at a 1% / 5% monthly reading budget: share of positive reports read, share of recalls with
>= 1 warning read, median months from the first warning read to initiation.
Usage: .venv/bin/python scripts/prediction/exploratory/54_triage_eval.py"""
import glob
import json
import sys
from datetime import date

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
sys.path.insert(0, ROOT + "/scripts/prediction")
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
C = ROOT + "/data/linking/candidates/"
BOX = ["firm_key", "product_code"]
M0, M1 = 2017 * 12, 2020 * 12          # report months 2017-01 .. 2019-12
END = date(2021, 1, 1).toordinal()

A = pd.read_parquet(S + "mfr_scores.parquet", columns=["mdr_report_key", *BOX, "mi", "p_confirmed"])
A = A[(A.mi >= M0) & (A.mi < M1)].copy()
# no recall of the box public in the 36 months before the start of the report month
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
hist = []
for mi in range(M0, M1):
    d = mi_to_day(mi)
    h = rb[(rb.day_public < d) & (rb.day_public >= d - 1096)][BOX].drop_duplicates()
    hist.append(h.assign(mi=mi))
hist = pd.concat(hist).assign(h=1)
A = A.merge(hist, on=[*BOX, "mi"], how="left")
A = A[A.h.isna()].drop(columns="h")
# severity
ev = []
for f in sorted(glob.glob(str(PRED / "reports" / "*.parquet"))):
    r = pd.read_parquet(f, columns=["mdr_report_key", "event_type"])
    ev.append(r[r.mdr_report_key.isin(set(A.mdr_report_key))])
ev = pd.concat(ev).drop_duplicates("mdr_report_key")
A = A.merge(ev, on="mdr_report_key", how="left")
A["sev"] = A.event_type.map({"Death": 2, "Injury": 1}).fillna(0)
ms = pd.read_parquet(S + "matcher_scores.parquet", columns=["mdr_report_key", "max_sim"])
A = A.merge(ms, on="mdr_report_key", how="left")
A["max_sim"] = A.max_sim.fillna(-1)


# positives: confirmed warnings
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
P = pd.read_parquet(C + "judge_dups_core_t1t3.parquet")[["pair_id", "rep_id"]].merge(Sm, on="pair_id")
P = P[P.rep_id.isin(set(V.rep_id))][["mdr_report_key", "res_event_number"]]
P["mdr_report_key"] = P.mdr_report_key.astype(A.mdr_report_key.dtype)
P = P.merge(A[["mdr_report_key", *BOX, "mi"]], on="mdr_report_key").merge(rb[[*BOX, "res_event_number", "day_init"]], on=[*BOX, "res_event_number"])
P = P[(P.day_init < END) & (P.day_init.map(day_to_mi) > P.mi)].drop_duplicates(["mdr_report_key", "res_event_number"])
A["pos"] = A.mdr_report_key.isin(set(P.mdr_report_key))
A["year"] = A.mi // 12
print(f"stream: {len(A):,} reports of no-history devices 2017-2019; positive {A.pos.sum():,} ({A.pos.mean():.3%}); "
      f"recalls with a warning {P.res_event_number.nunique():,}; severity {A.event_type.value_counts(normalize=True).round(3).to_dict()}", flush=True)

rng = np.random.default_rng(0)
A["tie"] = rng.random(len(A))
pct = lambda c: A.groupby("mi")[c].rank(pct=True)
SC = {"severity first": A.sev + A.tie * 1e-3, "reader": A.p_confirmed + A.tie * 1e-6, "matcher": A.max_sim + A.tie * 1e-6,
      "severity then reader": A.sev + A.p_confirmed * 0.5 + A.tie * 1e-6, "reader + matcher": pct("p_confirmed") + pct("max_sim") + A.tie * 1e-6}
for sd in range(5):
    SC[f"random{sd}"] = pd.Series(np.random.default_rng(sd + 1).random(len(A)), index=A.index)
n_m = A.groupby("mi").mi.transform("size")
rows = []
for nm, s in SC.items():
    rk = s.groupby(A.mi).rank(ascending=False, method="first")
    for b in (0.01, 0.05):
        read = rk <= np.ceil(b * n_m)
        for yr in (2017, 2018, 2019):
            y = (A.year == yr)
            pr = P[P.mdr_report_key.isin(set(A[y & read].mdr_report_key))]
            allev = P[P.mdr_report_key.isin(set(A[y].mdr_report_key))]
            first = pr.groupby("res_event_number").agg(mi=("mi", "min"), di=("day_init", "first"))
            rows.append({"score": "random" if nm.startswith("random") else nm, "budget": b, "cohort": yr,
                         "reports_read_pos": (A[y & read].pos.sum()) / A[y].pos.sum(),
                         "recalls_caught": pr.res_event_number.nunique() / allev.res_event_number.nunique(),
                         "lead_months": float((first.di.map(day_to_mi) - first.mi).median()) if len(first) else np.nan,
                         "n_recalls": allev.res_event_number.nunique()})
R = pd.DataFrame(rows).groupby(["score", "budget", "cohort"]).mean().reset_index()
R.to_csv(S + "triage_eval.csv", index=False)
pd.set_option("display.width", 250)
for met in ("recalls_caught", "reports_read_pos", "lead_months"):
    print(f"\n{met} (cohort 2017 = development)")
    print(R.pivot_table(index="score", columns=["budget", "cohort"], values=met).round(3).to_string())
print("\nrecalls with >= 1 warning in the cohort year:", R.groupby("cohort").n_recalls.first().to_dict())
