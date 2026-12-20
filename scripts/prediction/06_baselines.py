#!/usr/bin/env python3
"""Count, history and PRR baselines on the validation years 2018-2020 (spec S7).

Also the count-only gradient-boosting combination, trained on months whose 12-month label was known by the first
alarm month (spec S3 'past labels').

Usage: .venv/bin/python scripts/prediction/06_baselines.py [D|A|B] [train_start=2013 | 201508] [active|all]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pred_eval import alarm_precision, event_coverage, summary, top_k, top_k_new  # noqa: E402
from pred_rules import (  # noqa: E402
    PRED,
    VAL_END_MI,
    VAL_START_MI,
    Day,
    MonthIndex,
    assert_not_test,
    mi_to_day,
)
from replay import label_known_at  # noqa: E402

BOX = ["firm_key", "product_code"]
FEATS = [
    "p3",
    "p6",
    "p12",
    "growth",
    "new_code",
    "prr",
    "vol12",
    "death12",
    "injury12",
    "hist36",
    "hist60",
    "months_since_recall",
]
# name of the score in the result table -> panel column the boxes are ranked by
SCORES = {
    "random": "random",
    "history (months since recall)": "neg_months_since",
    "hist36": "hist36",
    "volume": "vol12",
    "new problem code": "new_code",
    "problem growth": "growth",
    "PRR": "prr",
    "deaths": "death12",
    "count-only gradient boosting": "gb_counts",
}
ALARMS_PER_MONTH = (5, 10, 20, 50, 100)
CATCH_WINDOWS = (("12m", 365), ("36m", 1096))  # name, largest lead in days at which an alarm catches an event
HORIZON_DAYS = 365  # label and precision horizon
HISTORY_DAYS = 1096  # an event has recall history if another recall of its box became public this long before it
# Alarms start 12 months before the validation events so 2018 recalls can reach a full 12-month lead (review I1);
# the count model is trained on labels knowable at that first alarm month: window closed and recall public (I2).
ALARM_START_MI: MonthIndex = VAL_START_MI - 12
# validation outcomes censored here, no test-year recalls (I4)
VAL_END_DAY: Day = mi_to_day(VAL_END_MI + 1) - 1
PRINT_K = 20  # the printed extract of the result table shows this number of alarms per month


def load_recall_boxes() -> pd.DataFrame:
    """Recall events per box with their initiation and public day."""
    recalls = pd.read_parquet(PRED / "recalls.parquet")
    return pd.read_parquet(PRED / "recall_boxes.parquet").merge(
        recalls[["res_event_number", "day_init", "day_public"]], on="res_event_number"
    )


def events_with_recall_history(recall_boxes: pd.DataFrame) -> set[str]:
    """Split (spec S1/S7): the events with another recall of one of their boxes public in the 36 months before."""
    pairs = recall_boxes.merge(recall_boxes[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
    pairs = pairs[
        (pairs.res_event_number_o != pairs.res_event_number)
        & (pairs.day_public_o < pairs.day_init)
        & (pairs.day_public_o >= pairs.day_init - HISTORY_DAYS)
    ]
    return set(pairs.res_event_number)


def train_start_month(arg: str) -> MonthIndex:
    """Month index of a start given as YYYY (January) or YYYYMM."""
    return int(arg[:4]) * 12 + (int(arg[4:6]) - 1 if len(arg) == 6 else 0)


def evaluate(alarm_rows: pd.DataFrame, recall_boxes: pd.DataFrame, with_history: set[str]) -> pd.DataFrame:
    """Precision and coverage of every score, list size, listing rule, catch window and event split."""
    events_from, events_to = mi_to_day(VAL_START_MI), mi_to_day(VAL_END_MI + 1) - 1
    rows = []
    for k in ALARMS_PER_MONTH:
        for score_name, column in SCORES.items():
            listings = (
                ("plain", top_k(alarm_rows, column, k)),
                ("cooldown 12m", top_k_new(alarm_rows, column, k, cooldown_months=12)),
                ("device, cooldown 12m", top_k_new(alarm_rows, column, k, cooldown_months=12, unit="device")),
            )
            for listing, alarms in listings:
                precision = alarm_precision(alarms, HORIZON_DAYS, VAL_END_DAY)
                for window, max_lead_days in CATCH_WINDOWS:
                    coverage = event_coverage(alarms, recall_boxes, events_from, events_to, max_lead_days=max_lead_days)
                    has_history = coverage.res_event_number.isin(with_history)
                    splits = (
                        ("all", coverage),
                        ("with recall history", coverage[has_history]),
                        ("no recall history", coverage[~has_history]),
                    )
                    for split, split_coverage in splits:
                        rows.append(
                            {
                                "k": k,
                                "score": score_name,
                                "listing": listing,
                                "catch_window": window,
                                "split": split,
                                "alarm_precision_12m": precision,
                                **summary(split_coverage),
                            }
                        )
    return pd.DataFrame(rows)


def main() -> None:
    """Fit the count model, score the alarm months and write the baseline table."""
    mode = sys.argv[1] if len(sys.argv) > 1 else "D"
    train_start = sys.argv[2] if len(sys.argv) > 2 else "2013"
    universe = sys.argv[3] if len(sys.argv) > 3 else "active"
    suffix = "" if universe == "active" else f"_{universe}"

    panel = pd.read_parquet(PRED / f"panel_{mode}{suffix}.parquet")
    assert_not_test(int(panel["T"].max()))
    recall_boxes = load_recall_boxes()
    with_history = events_with_recall_history(recall_boxes)

    # count-only GB: train months with a closed 12-month label at the first alarm month: T + 12 <= ALARM_START_MI
    train = panel[(panel["T"] >= train_start_month(train_start)) & (panel["T"] + 12 <= ALARM_START_MI)]
    labels = label_known_at(train, recall_boxes, cutoff_day=mi_to_day(ALARM_START_MI), horizon_days=HORIZON_DAYS)
    count_model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(
        train[FEATS], labels
    )
    alarm_rows = panel[(panel["T"] >= ALARM_START_MI) & (panel["T"] <= VAL_END_MI)].copy()
    alarm_rows["gb_counts"] = count_model.predict_proba(alarm_rows[FEATS])[:, 1]
    alarm_rows["neg_months_since"] = -alarm_rows.months_since_recall
    alarm_rows["random"] = np.random.default_rng(0).random(len(alarm_rows))

    results = evaluate(alarm_rows, recall_boxes, with_history)
    (PRED / "eval").mkdir(exist_ok=True)
    results.to_csv(PRED / "eval" / f"baselines_{mode}{suffix}_train{train_start}.csv", index=False)

    pd.set_option("display.width", 200)
    extract = results[(results.k == PRINT_K) & (results.listing == "cooldown 12m") & (results.catch_window == "12m")]
    print(extract.round(3).to_string(index=False))
    events_per_split = results[(results.k == PRINT_K) & (results.split != "all")].groupby("split").events.first()
    print("events in validation window:", events_per_split.to_dict())
    print("training box-months", len(train), "positives", int(labels.sum()), "| validation box-months", len(alarm_rows))


if __name__ == "__main__":
    main()
