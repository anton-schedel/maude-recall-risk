"""EXPLORATORY (baselines section 49): the case-control design of Slivinskis et al. (West J Emerg Med 2025) with plain
MAUDE report counts instead of Google Trends / PubMed.

Cases: Class I recall events initiated 2017-2019; controls 4:1, never recalled: (A) random registered owner x product
code units, (B) random MAUDE device boxes.

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/87_slivinskis_replica.py
"""

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import reglist  # noqa: E402
from pred_rules import PRED, MonthIndex, day_to_mi, mi_to_day  # noqa: E402

type BoxRows = list[np.ndarray]  # per unit: the row numbers of its boxes in the count table (empty = not in MAUDE)

BOX = ["firm_key", "product_code"]
COUNT_COLUMNS = ("n", "n_death", "n_injury")
CASE_YEARS = (2017, 2020)  # cases are initiated from January of the first year to before January of the second
CONTROLS_PER_CASE = 4
LEADS = (3, 6, 12)  # months between the end of the feature window and the reference day
WINDOW_MONTHS = 60  # the feature window
RECENT_MONTHS = 12
N_SPLITS = 50  # random 80 / 20 splits of the random forest
TEST_SHARE = 5  # one in this many units is in the test part of a split
MANY_REPORTS = 20  # threshold of the rule ">= 20 reports"
SELF_OWNER_PREFIX = "self:"
NO_BOX = np.array([], int)


class BoxCounts(NamedTuple):
    """Monthly report counts of every MAUDE device box, as running totals."""

    boxes: pd.DataFrame  # firm_key, product_code, _i (row number in the arrays)
    first_month: MonthIndex  # first month with a report
    n_months: int  # number of columns of the arrays
    cumulative: dict[str, np.ndarray]  # count column -> boxes x months; column j = reports before month first_month + j


def load_box_counts() -> BoxCounts:
    """Read the device counts per box and month and turn them into running totals."""
    dev = pd.read_parquet(PRED / "box_dev_D.parquet")
    boxes = dev[BOX].drop_duplicates().reset_index(drop=True)
    boxes["_i"] = np.arange(len(boxes))
    first_month = dev.mi.min()
    n_months = dev.mi.max() - first_month + 2
    monthly = {column: np.zeros((len(boxes), n_months), np.float32) for column in COUNT_COLUMNS}
    numbered = dev.merge(boxes, on=BOX)
    for column in monthly:
        np.add.at(
            monthly[column],
            (numbered._i.to_numpy(), numbered.mi.to_numpy() - first_month + 1),
            numbered[column].to_numpy(),
        )
    cumulative = {column: counts.cumsum(1) for column, counts in monthly.items()}
    return BoxCounts(boxes, first_month, n_months, cumulative)


def count_features(counts: BoxCounts, box_rows: BoxRows, reference_days: np.ndarray, lead: int) -> np.ndarray:
    """Four count features per unit: reports, deaths and injuries in the window, and reports in its last 12 months.

    The window is the 60 months ending `lead` months before the reference day (the report stream starts 2013-01, so
    early windows are shorter). A unit that is not in MAUDE has zeros.
    """
    total = counts.cumulative
    rows = []
    for box_rows_of_unit, reference_day in zip(box_rows, reference_days):
        end = int(np.clip(day_to_mi(int(reference_day)) - lead - counts.first_month, 0, counts.n_months - 1))
        if len(box_rows_of_unit) == 0:
            rows.append((0, 0, 0, 0))
            continue
        start, recent_start = max(end - WINDOW_MONTHS, 0), max(end - RECENT_MONTHS, 0)
        rows.append(
            (
                (total["n"][box_rows_of_unit, end] - total["n"][box_rows_of_unit, start]).sum(),
                (total["n_death"][box_rows_of_unit, end] - total["n_death"][box_rows_of_unit, start]).sum(),
                (total["n_injury"][box_rows_of_unit, end] - total["n_injury"][box_rows_of_unit, start]).sum(),
                (total["n"][box_rows_of_unit, end] - total["n"][box_rows_of_unit, recent_start]).sum(),
            )
        )
    return np.array(rows, float)


def forest_scores(features: np.ndarray, is_case: np.ndarray) -> tuple[float, float, float]:
    """Mean sensitivity, specificity and AUC of a random forest over the random splits."""
    sensitivity, specificity, auc = [], [], []
    for split in range(N_SPLITS):
        order = np.random.default_rng(split).permutation(len(is_case))
        test, train = order[: len(is_case) // TEST_SHARE], order[len(is_case) // TEST_SHARE :]
        score = (
            RandomForestRegressor(n_estimators=200, random_state=split, n_jobs=4)
            .fit(features[train], is_case[train])
            .predict(features[test])
        )
        sensitivity.append(((score >= 0.5) & (is_case[test] == 1)).sum() / max((is_case[test] == 1).sum(), 1))
        specificity.append(((score < 0.5) & (is_case[test] == 0)).sum() / max((is_case[test] == 0).sum(), 1))
        auc.append(roc_auc_score(is_case[test], score))
    return float(np.mean(sensitivity)), float(np.mean(specificity)), float(np.mean(auc))


def print_design(
    name: str,
    counts: BoxCounts,
    case_rows: BoxRows,
    case_days: np.ndarray,
    control_rows: BoxRows,
    control_days: np.ndarray,
    is_case: np.ndarray,
) -> None:
    """Print the results of one control design for every lead."""
    print(
        f"\n== {name} (controls in MAUDE: {np.mean([len(rows) > 0 for rows in control_rows]):.1%}; "
        f"cases in MAUDE: {np.mean([len(rows) > 0 for rows in case_rows]):.1%})"
    )
    for lead in LEADS:
        features = np.vstack(
            [
                count_features(counts, case_rows, case_days, lead),
                count_features(counts, control_rows, control_days, lead),
            ]
        )
        sensitivity, specificity, auc = forest_scores(features, is_case)
        reports = features[:, 0]
        any_report = reports > 0
        print(
            f"   T-{lead:<2d} random forest on 4 count features: sensitivity {sensitivity:.0%}, "
            f"specificity {specificity:.0%}, AUC {auc:.3f} | "
            f"rule 'any report in the window': sensitivity {any_report[is_case == 1].mean():.0%}, "
            f"specificity {(~any_report[is_case == 0]).mean():.0%} | "
            f"rule '>= 20 reports': sensitivity {(reports[is_case == 1] >= MANY_REPORTS).mean():.0%}, "
            f"specificity {(reports[is_case == 0] < MANY_REPORTS).mean():.0%} | "
            f"AUC of the report count alone {roc_auc_score(is_case, reports):.3f}"
        )


def main() -> None:
    """Draw the cases and the two control groups and print both designs."""
    rng = np.random.default_rng(0)
    recalls = pd.read_parquet(PRED / "recalls.parquet")
    recall_boxes = pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", *BOX]].drop_duplicates()
    counts = load_box_counts()
    boxes = counts.boxes

    cases = recalls[
        (recalls.cls == "Class I")
        & (recalls.day_init >= mi_to_day(CASE_YEARS[0] * 12))
        & (recalls.day_init < mi_to_day(CASE_YEARS[1] * 12))
    ][["res_event_number", "day_init"]]
    rows_of_event = {
        event: np.array(sorted(set(rows)))
        for event, rows in recall_boxes.merge(boxes, on=BOX).groupby("res_event_number")._i
    }
    case_rows = [rows_of_event.get(event, NO_BOX) for event in cases.res_event_number]
    print(
        f"cases: {len(cases)} Class I recall events 2017-2019; "
        f"with a MAUDE box {sum(len(rows) > 0 for rows in case_rows)}"
    )

    recalled_boxes = set(map(tuple, recall_boxes[BOX].to_numpy()))
    never_recalled = boxes[[box not in recalled_boxes for box in zip(boxes.firm_key, boxes.product_code)]]
    key_owner = reglist.key_owner()
    key_owner = key_owner[~key_owner.g.str.startswith(SELF_OWNER_PREFIX)]
    listed_units = reglist.products().drop_duplicates(["owner", "product_code"])
    rows_of_unit = {
        unit: np.array(sorted(set(rows)))
        for unit, rows in boxes.merge(key_owner, on="firm_key").groupby(["g", "product_code"])._i
    }
    # owner x code pairs with any recall (through the boxes' owners)
    recalled_units = set()
    for unit, rows in rows_of_unit.items():
        if any((boxes.firm_key[row], boxes.product_code[row]) in recalled_boxes for row in rows):
            recalled_units.add(unit)

    n_controls = CONTROLS_PER_CASE * len(cases)
    box_controls = never_recalled.sample(n_controls, random_state=0)
    box_control_rows = [np.array([row]) for row in box_controls._i.to_numpy()]
    unit_controls = listed_units[
        [unit not in recalled_units for unit in zip(listed_units.owner, listed_units.product_code)]
    ].sample(n_controls, random_state=0)
    unit_control_rows = [
        rows_of_unit.get(unit, NO_BOX) for unit in zip(unit_controls.owner, unit_controls.product_code)
    ]
    case_days: np.ndarray = cases.day_init.to_numpy()
    control_days: np.ndarray = rng.choice(case_days, n_controls)  # a control gets the reference day of a random case
    is_case = np.r_[np.ones(len(cases)), np.zeros(n_controls)]
    designs = (
        ("A: controls = random registered devices", unit_control_rows),
        ("B: controls = random MAUDE device boxes", box_control_rows),
    )
    for name, control_rows in designs:
        print_design(name, counts, case_rows, case_days, control_rows, control_days, is_case)


if __name__ == "__main__":
    main()
