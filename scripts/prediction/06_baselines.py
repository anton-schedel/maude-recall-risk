#!/usr/bin/env python3
"""Count, history and PRR baselines on the validation years 2018-2020 (spec S7), plus the count-only
gradient-boosting combination trained on months whose 12-month label was known by 2018-01 (spec S3 'past labels').
Usage: .venv/bin/python scripts/prediction/06_baselines.py [D|A|B] [train_start=2013 | 201508] [active|all]"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from pred_eval import alarm_precision, event_coverage, summary, top_k, top_k_new  # noqa: E402
from pred_rules import PRED, VAL_END_MI, VAL_START_MI, assert_not_test, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402

mode = sys.argv[1] if len(sys.argv) > 1 else "D"
arg = sys.argv[2] if len(sys.argv) > 2 else "2013"
train_start = arg
universe = sys.argv[3] if len(sys.argv) > 3 else "active"
suffix = "" if universe == "active" else f"_{universe}"
train_start_mi = int(arg[:4]) * 12 + (int(arg[4:6]) - 1 if len(arg) == 6 else 0)
P = pd.read_parquet(PRED / f"panel_{mode}{suffix}.parquet")
assert_not_test(int(P["T"].max()))
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
# split (spec S1/S7): an event has recall history if another recall of one of its boxes became public in the 36 months before it
h = rb.merge(rb[["firm_key", "product_code", "res_event_number", "day_public"]], on=["firm_key", "product_code"], suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
WITH_HIST = set(h.res_event_number)
FEATS = ["p3", "p6", "p12", "growth", "new_code", "prr", "vol12", "death12", "injury12", "hist36", "hist60", "months_since_recall"]
# count-only GB: train months with a closed 12-month label at the validation cutoff (2018-01): T + 12 <= 2018-01
# Alarms start 12 months before the validation events so 2018 recalls can reach a full 12-month lead (review I1);
# the count model is trained on labels knowable at that first alarm month: window closed and recall public (I2).
ALARM_START_MI = VAL_START_MI - 12
VAL_END_DAY = mi_to_day(VAL_END_MI + 1) - 1          # validation outcomes censored here, no test-year recalls (I4)
tr = P[(P["T"] >= train_start_mi) & (P["T"] + 12 <= ALARM_START_MI)]
y = label_known_at(tr, rb, cutoff_day=mi_to_day(ALARM_START_MI), horizon_days=365)
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[FEATS], y)
V = P[(P["T"] >= ALARM_START_MI) & (P["T"] <= VAL_END_MI)].copy()
V["gb_counts"] = gb.predict_proba(V[FEATS])[:, 1]
V["neg_months_since"] = -V.months_since_recall
V["random"] = np.random.default_rng(0).random(len(V))
scores = {"random": "random", "history (months since recall)": "neg_months_since", "hist36": "hist36", "volume": "vol12",
          "new problem code": "new_code", "problem growth": "growth", "PRR": "prr", "deaths": "death12",
          "count-only gradient boosting": "gb_counts"}
ev_from, ev_to = mi_to_day(VAL_START_MI), mi_to_day(VAL_END_MI + 1) - 1
rows = []
for k in (5, 10, 20, 50, 100):
    for name, col in scores.items():
        for listing, a in (("plain", top_k(V, col, k)), ("cooldown 12m", top_k_new(V, col, k, cooldown_months=12)),
                           ("device, cooldown 12m", top_k_new(V, col, k, cooldown_months=12, unit="device"))):
            prec = alarm_precision(a, 365, VAL_END_DAY)
            for window, lead in (("12m", 365), ("36m", 1096)):
                cov = event_coverage(a, rb, ev_from, ev_to, max_lead_days=lead)
                for split, c in (("all", cov), ("with recall history", cov[cov.res_event_number.isin(WITH_HIST)]),
                                 ("no recall history", cov[~cov.res_event_number.isin(WITH_HIST)])):
                    rows.append({"k": k, "score": name, "listing": listing, "catch_window": window, "split": split,
                                 "alarm_precision_12m": prec, **summary(c)})
R = pd.DataFrame(rows)
(PRED / "eval").mkdir(exist_ok=True)
R.to_csv(PRED / "eval" / f"baselines_{mode}{suffix}_train{train_start}.csv", index=False)
pd.set_option("display.width", 200)
print(R[(R.k == 20) & (R.listing == "cooldown 12m") & (R.catch_window == "12m")].round(3).to_string(index=False))
print("events in validation window:", R[(R.k == 20) & (R.split != "all")].groupby("split").events.first().to_dict())
print("training box-months", len(tr), "positives", int(y.sum()), "| validation box-months", len(V))
