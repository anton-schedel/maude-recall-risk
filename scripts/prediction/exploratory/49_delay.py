"""EXPLORATORY (Anton 2026-10-25): how spread out is the delay from the first confirmed warning to the recall?
If the delay varies from weeks to years, no report-based alarm can hit the recall date within a fixed window.
Confirmed warning = core_t1t3 pair judged SAME_PROBLEM by both judges, neither names an earlier recall (twin expansion).
Per recall (initiated 2013+): first warning (largest days_before_recall), third warning (onset of a cluster), count of
warnings; delay distribution overall, by class, by recall history (prediction recall boxes, 36 months), by root cause;
share of recalls whose recall falls within 12 months of the first / third warning; and how well simple report-side
quantities (number of warnings, warnings per month, class) predict the delay (Spearman, R^2 of a small GB on log delay).
Usage: .venv/bin/python scripts/prediction/exploratory/49_delay.py"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score

ROOT = "/Users/antonschedel/Documents/projects/thesis"
sys.path.insert(0, ROOT + "/scripts/prediction")
from pred_rules import PRED  # noqa: E402

C = ROOT + "/data/linking/candidates/"
BOX = ["firm_key", "product_code"]
M = 30.44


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
S = pd.read_csv(C + "judge_sample_core_t1t3.csv.gz", dtype=str, keep_default_na=False, usecols=["pair_id", "res_event_number", "class", "days_before_recall"])
P = pd.read_parquet(C + "judge_dups_core_t1t3.parquet")[["pair_id", "rep_id"]].merge(S, on="pair_id")
P = P[P.rep_id.isin(set(V.rep_id))]
P["d"] = pd.to_numeric(P.days_before_recall, errors="coerce")
P = P[P.d > 0]
E = P.sort_values("d", ascending=False).groupby("res_event_number").agg(cls=("class", "first"), first=("d", "first"), n=("d", "size"),
                                                                       third=("d", lambda s: s.iloc[2] if len(s) >= 3 else np.nan),
                                                                       span=("d", lambda s: s.max() - s.min())).reset_index()
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
WH = set(h.res_event_number)
E["history"] = np.where(~E.res_event_number.isin(set(rb.res_event_number)), "unmapped", np.where(E.res_event_number.isin(WH), "with history", "no history"))
E = E.merge(rec[["res_event_number", "root_cause"]], on="res_event_number", how="left")
E["first_m"], E["third_m"] = E["first"] / M, E["third"] / M
E["rate"] = E.n / (E.span / M + 1)
q = lambda s: f"p10 {s.quantile(.1):.1f} | p25 {s.quantile(.25):.1f} | median {s.median():.1f} | p75 {s.quantile(.75):.1f} | p90 {s.quantile(.9):.1f}"
print(f"recalls with >= 1 confirmed warning: {len(E):,}; with >= 3: {E.third.notna().sum():,}")
print("months from FIRST confirmed warning to initiation:", q(E.first_m))
print("months from THIRD confirmed warning to initiation:", q(E.third_m.dropna()))
bins = [0, 3, 6, 12, 24, 36, 60, 1e9]
labs = ["0-3 m", "3-6", "6-12", "12-24", "24-36", "36-60", "> 60"]
print("\ndistribution of the first-warning delay (share of recalls):")
print(pd.crosstab(pd.cut(E.first_m, bins, labels=labs), E.history, normalize="columns").round(3).to_string())
for col, nm in (("first_m", "first"), ("third_m", "third")):
    x = E.dropna(subset=[col])
    print(f"share of recalls initiated within 12 months of the {nm} warning: {(x[col] <= 12).mean():.1%} "
          f"(no history {(x[x.history == 'no history'][col] <= 12).mean():.1%}); within 6 months {(x[col] <= 6).mean():.1%}")
print("\nmedian first-warning delay (months) by class / root cause (n >= 50):")
print(E.groupby("cls").first_m.agg(["size", "median", lambda s: s.quantile(.75) - s.quantile(.25)]).round(1).rename(columns={"<lambda_0>": "IQR"}).to_string())
rc = E.groupby("root_cause").first_m.agg(["size", "median"])
print(rc[rc["size"] >= 50].sort_values("median").round(1).to_string())
print("\ncoefficient of variation of the first-warning delay:", round(float(E.first_m.std() / E.first_m.mean()), 2))
# does anything on the report side predict the delay?
r1 = spearmanr(E.n, E.first_m).correlation
r2 = spearmanr(E.rate, E.first_m).correlation
X = pd.get_dummies(E[["n", "rate", "cls", "history", "root_cause"]].fillna("NA"), columns=["cls", "history", "root_cause"]).astype(float)
r2cv = cross_val_score(HistGradientBoostingRegressor(max_iter=200, random_state=0), X, np.log1p(E.first_m), cv=5, scoring="r2").mean()
print(f"Spearman(delay, number of warnings) {r1:.2f}; Spearman(delay, warnings per month) {r2:.2f}; "
      f"cross-validated R^2 of log delay from count, rate, class, history, root cause: {r2cv:.2f}")
E.to_csv(ROOT + "/data/prediction/exploratory/warning_delay_per_recall.csv", index=False)
# count and rate grow mechanically with a longer delay (more time to accumulate warnings); the clean test uses only
# what is fixed at the recall: class, history, root cause
X2 = pd.get_dummies(E[["cls", "history", "root_cause"]].fillna("NA")).astype(float)
r2c = cross_val_score(HistGradientBoostingRegressor(max_iter=200, random_state=0), X2, np.log1p(E.first_m), cv=5, scoring="r2").mean()
print(f"cross-validated R^2 of log delay from class, history, root cause only: {r2c:.2f}")
