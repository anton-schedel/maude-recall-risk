"""Shared loader of the recall list (bench.py and every analysis on it).

Device-months of panel_D_all with the count / history features and the cached feature families (52, 57, 58).

Time convention (fixed after the code review of 2026-11-09, baselines section 35):
  - Row T is used for the list of the first day of month T+1.
  - Report-based features of row T cover the months before T: the last month before the list date is not used. MAUDE is
    published with a lag of about a month, so this is the publication buffer.
  - The device's own recall history (hist36, hist60, months_since_recall, family rhist) counts every recall PUBLIC by
    the end of month T (recomputed here; the panel stops one month earlier). Clearances (57) likewise include month T.
  - Training labels (`known_label`) start on the first day of T+1, like the evaluation.
  - Universe (fixed 2026-12-03, baselines section 50): a box has a row for month T only if it has a report in a month
    before T. The panel also holds rows of boxes with an earlier recall whose FIRST report comes later (the box table
    is built from the reports of all years); such a row is known only with hindsight and is dropped here.
  - Company-level and code-level recall counts (families company, code) stop one month earlier than the box's own
    history: recalls public in [T-60, T). Conservative, kept as built.
  - Deaths and injuries are counted by the event type of the latest report version in the month of receipt (rule D is
    applied to problem codes only); a later change of the event type is a known, unmeasured limit.

Removed after the review: families contag and emerg (their inputs kept only product codes with a recall by 2020-12:
future information) and the empty feature x_evaluated.

Tested and rejected (baselines section 36): setting features with a look-back before the start of the report stream
(2013-01) to missing and starting the training in 2014-01 lowered the no-history list.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pred_rules import FEAT_CACHE_DIR, PRED, MonthIndex, day_to_mi, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402

BOX = ["firm_key", "product_code"]  # a device box
# count and history features built here from the panel
BASE = [
    "p3",
    "p12",
    "p12_max",
    "growth_max",
    "prr_max",
    "new_codes",
    "n_problems",
    "vol12",
    "death12",
    "injury12",
    "hist36",
    "hist60",
    "months_since_recall",
]
# cached feature families: name of the table in the feature cache, and the columns it is merged on (plus T)
FAMILIES = (
    ("extra", BOX),
    ("mfr", BOX),
    ("text", BOX),
    ("long", BOX),
    ("insp", ["firm_key"]),
    ("company", ["firm_key"]),
    ("code", ["product_code"]),
    ("clear", BOX),
    ("rhist", BOX),
)
DROP = ["x_evaluated"]  # cached columns that are not used
TRAIN_START: MonthIndex = 2013 * 12 + 6  # first panel month
NEVER = 999  # value of a "months since" feature when the thing never happened
HISTORY_WINDOWS = (36, 60)  # months of the recall history counts hist36 and hist60
# a box-month without a row in a family table gets NEVER in a "months since" column, -1 in a column whose name holds
# one of these parts, and 0 in every other column
UNDEFINED_WITHOUT_ROWS = ("mean", "share", "rise", "x_", "txt_m")


def _recalls_public_by(rows: pd.DataFrame, recall_months: pd.DataFrame, shift: int) -> tuple[np.ndarray, np.ndarray]:
    """For every row: the recalls of its box public by the end of month T - shift, and the month of the last one."""
    query = rows.assign(Tq=rows["T"] - shift).sort_values("Tq")
    matched = pd.merge_asof(
        query, recall_months[[*BOX, "pm", "cum"]], left_on="Tq", right_on="pm", by=BOX, direction="backward"
    ).sort_values("_i")
    return matched.cum.fillna(0).to_numpy(), matched.pm.to_numpy()


def own_history(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """hist36, hist60, months_since_recall with every recall public by the end of month T (windows (T-w, T])."""
    recalls = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_public"])
    recall_months = (
        pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", *BOX]]
        .drop_duplicates()
        .merge(recalls, on="res_event_number")
    )
    recall_months["pm"] = recall_months.day_public.map(day_to_mi)  # month the recall became public
    recall_months = recall_months.sort_values("pm")
    recall_months["cum"] = recall_months.groupby(BOX).cumcount() + 1  # recalls of the box public by that month
    numbered = rows[[*BOX, "T"]].assign(_i=np.arange(len(rows)))

    n_now, last_month = _recalls_public_by(numbered, recall_months, 0)
    history = {
        f"hist{window}": n_now - _recalls_public_by(numbered, recall_months, window)[0] for window in HISTORY_WINDOWS
    }
    history["months_since_recall"] = np.where(np.isnan(last_month), NEVER, rows["T"].to_numpy() - last_month)
    return history


def _box_months() -> pd.DataFrame:
    """One row per box and month T with the count features, from the panel of problem boxes."""
    panel = pd.read_parquet(PRED / "panel_D_all.parquet")
    panel["has_prob"] = (panel.problem != "").astype(int)
    return (
        panel.groupby([*BOX, "T"])
        .agg(
            p3=("p3", "sum"),
            p12=("p12", "sum"),
            p12_max=("p12", "max"),
            growth_max=("growth", "max"),
            prr_max=("prr", "max"),
            new_codes=("new_code", "sum"),
            n_problems=("has_prob", "sum"),
            vol12=("vol12", "first"),
            death12=("death12", "first"),
            injury12=("injury12", "first"),
        )
        .reset_index()
    )


def _value_without_rows(column: str) -> int:
    """Value of a family column for a box-month that has no row in the family table."""
    if "m_since" in column:
        return NEVER
    if any(part in column for part in UNDEFINED_WITHOUT_ROWS):
        return -1
    return 0


def _with_company_recalls_elsewhere(rows: pd.DataFrame) -> pd.DataFrame:
    """Add co_recalls_other60: recalls of the company in OTHER product codes over 60 months."""
    company_recalls = pd.read_parquet(FEAT_CACHE_DIR / "company_recalls_raw.parquet").drop_duplicates(
        ["firm_key", "product_code", "res_event_number", "T"]
    )
    total = company_recalls.groupby(["firm_key", "T"]).res_event_number.nunique().rename("tot")
    same_code = company_recalls.groupby(["firm_key", "product_code", "T"]).res_event_number.nunique().rename("same")
    rows = rows.merge(total.reset_index(), on=["firm_key", "T"], how="left").merge(
        same_code.reset_index(), on=[*BOX, "T"], how="left"
    )
    rows["co_recalls_other60"] = rows.tot.fillna(0) - rows.same.fillna(0)
    return rows.drop(columns=["tot", "same"])


def _without_hindsight_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep a row only if the box has a report in a month before T (see "Universe" in the module docstring)."""
    first_report = pd.read_parquet(PRED / "box_dev_D.parquet", columns=[*BOX, "mi", "n"])
    first_report = first_report[first_report.n > 0].groupby(BOX).mi.min().rename("first_report").reset_index()
    rows = rows.merge(first_report, on=BOX, how="left")
    return rows[rows.first_report < rows["T"]].drop(columns="first_report").reset_index(drop=True)


def load() -> tuple[pd.DataFrame, list[str], dict[str, list[str]]]:
    """The feature table of the list.

    Returns:
        (rows, base columns, family columns): one row per box and month T; BASE; and for every family its columns.
    """
    rows = _box_months()
    for column, values in own_history(rows).items():
        rows[column] = values
    families: dict[str, list[str]] = {}
    for family, keys in FAMILIES:
        table = pd.read_parquet(FEAT_CACHE_DIR / f"{family}.parquet").drop(columns=DROP, errors="ignore")
        columns = [column for column in table.columns if column not in (*BOX, "T")]
        rows = rows.merge(table, on=[*keys, "T"], how="left")
        for column in columns:
            rows[column] = rows[column].fillna(_value_without_rows(column))
        families[family] = columns
    rows = _with_company_recalls_elsewhere(rows)
    families["company"] = families["company"] + ["co_recalls_other60"]
    return _without_hindsight_rows(rows), list(BASE), families


def known_label(rows: pd.DataFrame, recall_boxes: pd.DataFrame, T0: MonthIndex, horizon_days: int) -> pd.Series:
    """Training label of `rows` as knowable on the first day of month T0.

    1 if a recall of the box was initiated within horizon_days after the first day of T+1 (the list date of row T) and
    was public by the first day of T0.
    """
    return label_known_at(
        rows.assign(T=rows["T"] + 1), recall_boxes, cutoff_day=mi_to_day(T0), horizon_days=horizon_days
    )
