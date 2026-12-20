"""Replay at month T (spec S3, S5): what was known about each device box at the start of month T.

Features use months < T only; the recall history uses recalls public in a month < T; the outcome is the next recall
initiated on or after the first day of T.
"""

from typing import Literal

import numpy as np
import pandas as pd

from pred_rules import Day, MonthIndex, mi_to_day

type Universe = Literal["active", "all"]  # which boxes get a row, see `snapshot`

KEY = ["firm_key", "product_code"]  # a device box
PROBLEM_KEY = KEY + ["problem"]  # a problem box: one problem code within a device box
COUNT_WINDOWS = (3, 6, 12)  # months before T over which reports are counted (columns p3, p6, p12)
HISTORY_WINDOWS = (36, 60)  # months before T over which public recalls are counted (columns hist36, hist60)
ALL_PAST = -(10**6)  # window start in months relative to T that reaches every earlier month
NEVER_RECALLED = 999  # months_since_recall of a box without a public recall
# count columns that are 0 for a box without reports or without recalls in the window
ZERO_IF_MISSING = {"vol12": 0, "death12": 0, "injury12": 0, "hist36": 0, "hist60": 0}


def _months(counts: pd.DataFrame, T: MonthIndex, first: int, end: int) -> pd.DataFrame:
    """Rows of the months T + first .. T + end - 1 (`first` and `end` are offsets from T, `end` is excluded)."""
    return counts[(counts.mi >= T + first) & (counts.mi < T + end)]


def _with_quiet_device_boxes(
    boxes: pd.DataFrame, T: MonthIndex, dev: pd.DataFrame, rec_box: pd.DataFrame
) -> pd.DataFrame:
    """Add one row (problem "") for every device box seen before T that has no problem box among `boxes`."""
    seen = pd.concat([_months(dev, T, ALL_PAST, 0)[KEY], rec_box[rec_box.public_mi < T][KEY]]).drop_duplicates()
    with_problem_box = boxes.reset_index()[KEY].drop_duplicates()
    quiet = seen.merge(with_problem_box, on=KEY, how="left", indicator=True)
    quiet = quiet[quiet._merge == "left_only"][KEY].assign(problem="")
    quiet_rows = pd.DataFrame(0.0, index=pd.MultiIndex.from_frame(quiet), columns=["p3", "p6", "p12"])
    return pd.concat([boxes, quiet_rows])


def _prr(boxes: pd.DataFrame, prob: pd.DataFrame, T: MonthIndex) -> np.ndarray:
    """Proportional reporting ratio of each problem box over the last 12 months.

    The share of the problem among the reports of the box, against its share among the reports of the same product
    code's other boxes.
    """
    last_year = _months(prob, T, -12, 0)
    box_total = last_year.groupby(KEY).n.sum()
    code_problem_total = last_year.groupby(["product_code", "problem"]).n.sum()
    code_total = last_year.groupby("product_code").n.sum()
    # the 2 x 2 table of report counts: this problem / other problems, in this box / in the other boxes of the code
    problem_here = boxes.p12.to_numpy()
    other_here = box_total.reindex(pd.MultiIndex.from_frame(boxes[KEY])).fillna(0).to_numpy() - problem_here
    problem_elsewhere = (
        code_problem_total.reindex(pd.MultiIndex.from_frame(boxes[["product_code", "problem"]])).fillna(0).to_numpy()
        - problem_here
    )
    other_elsewhere = (
        code_total.reindex(boxes.product_code).fillna(0).to_numpy() - problem_here - other_here - problem_elsewhere
    )
    share_here = problem_here / np.maximum(problem_here + other_here, 1)
    share_elsewhere = (problem_elsewhere + 0.5) / np.maximum(problem_elsewhere + other_elsewhere, 1)
    return share_here / np.maximum(share_elsewhere, 1e-9)


def _with_recall_history(boxes: pd.DataFrame, rec_box: pd.DataFrame, T: MonthIndex) -> pd.DataFrame:
    """Add hist36, hist60 (recall events public in the window) and months_since_recall, per device box."""
    known = rec_box[rec_box.public_mi < T]
    for window in HISTORY_WINDOWS:
        n_recalls = known[known.public_mi >= T - window].groupby(KEY).res_event_number.nunique().rename(f"hist{window}")
        boxes = boxes.merge(n_recalls, left_on=KEY, right_index=True, how="left")
    last_public = known.groupby(KEY).public_mi.max().rename("last_public_mi")
    boxes = boxes.merge(last_public, left_on=KEY, right_index=True, how="left")
    boxes["months_since_recall"] = (T - boxes.last_public_mi).fillna(NEVER_RECALLED)
    return boxes.drop(columns="last_public_mi")


def snapshot(
    T: MonthIndex,
    dev: pd.DataFrame,
    prob: pd.DataFrame,
    rec_box: pd.DataFrame,
    min_active: int = 3,
    universe: Universe = "active",
) -> pd.DataFrame:
    """The feature row of every problem box at month T.

    universe "active": problem boxes with >= min_active reports in the last 12 months (build of 2026-10-17).
    universe "all" (2026-10-18): every problem box with a report in the last 12 months, plus one device row
    (problem "") for every device box with a report before T or a recall public before T but no such problem box,
    so boxes with few reports or only a recall history can still be alarmed (validation register: alarm universe).

    Args:
        T: the month of the snapshot.
        dev: device counts per box and month (pred_rules.box_rows): firm_key, product_code, mi, n, n_death, n_injury.
        prob: problem counts per box and month: firm_key, product_code, problem, mi, n.
        rec_box: recall events per box: firm_key, product_code, res_event_number, public_mi.
        min_active: smallest number of reports in the last 12 months for universe "active".
        universe: which boxes get a row.

    Returns:
        firm_key, product_code, problem, p3, p6, p12, p_base, growth, new_code, prr, vol12, death12, injury12,
        hist36, hist60, months_since_recall, T.
    """
    recent = {window: _months(prob, T, -window, 0).groupby(PROBLEM_KEY).n.sum() for window in COUNT_WINDOWS}
    yearly_baseline = _months(prob, T, -48, -12).groupby(PROBLEM_KEY).n.sum() / 3  # mean of the three years before
    before_last_year = _months(prob, T, ALL_PAST, -12).groupby(PROBLEM_KEY).n.sum()

    boxes = pd.DataFrame({"p3": recent[3], "p6": recent[6], "p12": recent[12]}).fillna(0)
    boxes = boxes[boxes.p12 >= (1 if universe == "all" else min_active)]
    if universe == "all":
        boxes = _with_quiet_device_boxes(boxes, T, dev, rec_box)

    boxes["p_base"] = yearly_baseline.reindex(boxes.index).fillna(0)
    boxes["growth"] = (boxes.p12 + 1) / (boxes.p_base + 1)
    is_first_year = before_last_year.reindex(boxes.index).fillna(0) == 0
    boxes["new_code"] = (is_first_year & (boxes.index.get_level_values("problem") != "")).astype(int)

    boxes = boxes.reset_index()
    boxes["prr"] = _prr(boxes, prob, T)
    device_volume = _months(dev, T, -12, 0).groupby(KEY)[["n", "n_death", "n_injury"]].sum()
    boxes = boxes.merge(
        device_volume.rename(columns={"n": "vol12", "n_death": "death12", "n_injury": "injury12"}),
        left_on=KEY,
        right_index=True,
        how="left",
    )
    boxes = _with_recall_history(boxes, rec_box, T).fillna(ZERO_IF_MISSING)
    boxes["T"] = T
    return boxes


def next_initiation(T: MonthIndex, rec_box: pd.DataFrame) -> pd.DataFrame:
    """Days from the first day of T to the next recall initiation of each device box: firm_key, product_code,
    days_to_next. Boxes without a later recall have no row."""
    first_day = mi_to_day(T)
    later = rec_box[rec_box.day_init >= first_day]
    next_recall = later.groupby(KEY).day_init.min().rename("next_init").reset_index()
    next_recall["days_to_next"] = next_recall.next_init - first_day
    return next_recall[KEY + ["days_to_next"]]


def label_known_at(panel: pd.DataFrame, rec_box: pd.DataFrame, cutoff_day: Day, horizon_days: int) -> pd.Series:
    """Training label of a box-month as knowable at cutoff_day (spec S3, review I2).

    1 if a recall of the box was initiated within horizon_days after the first day of T AND was public by the cutoff,
    else 0. Returns one value per row of `panel`, with the panel's index.
    """
    known = rec_box[rec_box.day_public <= cutoff_day]
    first_day = panel["T"].map(mi_to_day).rename("t0")
    candidates = (
        panel[KEY]
        .assign(t0=first_day.to_numpy(), row=range(len(panel)))
        .merge(known[KEY + ["day_init"]], on=KEY, how="left")
    )
    candidates["hit"] = (candidates.day_init >= candidates.t0) & (candidates.day_init <= candidates.t0 + horizon_days)
    return (
        candidates.groupby("row").hit.any().astype(int).reindex(range(len(panel)), fill_value=0).set_axis(panel.index)
    )
