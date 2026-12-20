"""Evaluation of the alarm lists (spec S7).

k alarms per month, alarm precision with censoring, recall coverage with lead time and lead-time weighting
(Kleinman & Abrams 2006).
"""

from typing import Literal, cast

import numpy as np
import pandas as pd

from pred_rules import Day, MonthIndex, mi_to_day

type AlarmUnit = Literal["problem", "device"]  # what one alarm is counted on, see `top_k_new`

KEY = ["firm_key", "product_code"]  # a device box
PROBLEM_KEY = KEY + ["problem"]  # a problem box
NEVER_ALARMED = -(10**6)  # month of the last alarm of a unit that was never alarmed
LEAD_MONTHS = (3, 6, 12)  # the summary reports the share of events caught at least this many months ahead
DAYS_PER_MONTH = 30.44


def top_k(panel: pd.DataFrame, score: str, k: int) -> pd.DataFrame:
    """The k rows with the highest `score` of every month T; ties go to the higher volume, then by key."""
    ranked = panel.sort_values(
        ["T", score, "vol12", "firm_key", "product_code", "problem"], ascending=[True, False, False, True, True, True]
    )
    return ranked.groupby("T", sort=False).head(k).reset_index(drop=True)


def top_k_new(
    panel: pd.DataFrame, score: str, k: int, cooldown_months: int = 12, unit: AlarmUnit = "problem"
) -> pd.DataFrame:
    """k alarms per month among boxes NOT alarmed in the previous cooldown_months.

    A reviewed signal leaves the queue for that time, so the budget counts new reviews (vigiRank / Dal Pozzolo
    practice). unit="device": at most one alarm (its best problem box) per firm + code box, cooldown on the device box
    (entity-level counting).
    """
    ranked = panel.sort_values(["T", score, "vol12", *PROBLEM_KEY], ascending=[True, False, False, True, True, True])
    last_alarm: dict[tuple, MonthIndex] = {}
    alarms = []
    for group_key, month_rows in ranked.groupby("T", sort=True):
        month = cast(MonthIndex, group_key)  # groupby does not tell the type checker what its keys are
        n_alarms = 0
        alarmed_this_month = set()
        for problem_box in month_rows[PROBLEM_KEY].itertuples(index=False, name=None):
            alarm_unit = problem_box if unit == "problem" else problem_box[:2]
            if alarm_unit in alarmed_this_month or month - last_alarm.get(alarm_unit, NEVER_ALARMED) < cooldown_months:
                continue
            alarmed_this_month.add(alarm_unit)
            last_alarm[alarm_unit] = month
            alarms.append((month, *problem_box))
            n_alarms += 1
            if n_alarms == k:
                break
    keys = pd.DataFrame(alarms, columns=["T", *PROBLEM_KEY])
    return keys.merge(panel, on=["T", *PROBLEM_KEY], how="left")


def alarm_precision(alarms: pd.DataFrame, horizon_days: int, end_day: Day) -> float:
    """Share of the alarms followed by a recall initiation within horizon_days.

    Only alarms whose horizon ends by end_day count (censoring); nan if there is none.
    """
    first_day = alarms["T"].map(mi_to_day)
    complete = alarms[first_day + horizon_days <= end_day]
    if len(complete) == 0:
        return float("nan")
    return float((complete.days_to_next.fillna(np.inf) <= horizon_days).mean())


def event_coverage(
    alarms: pd.DataFrame,
    rec_box: pd.DataFrame,
    ev_from_day: Day,
    ev_to_day: Day,
    max_lead_days: int = 365,
    full_credit_days: int = 365,
) -> pd.DataFrame:
    """Which recall events initiated in [ev_from_day, ev_to_day] the alarms caught.

    An event is caught by the earliest alarm on one of its boxes at most max_lead_days before initiation
    (headline 12 months; 1096 = 36-month sensitivity).

    Returns:
        One row per event: res_event_number, lead_days (of the earliest alarm), caught, weight (lead_days /
        full_credit_days, at most 1; 0 if not caught).
    """
    events = rec_box[(rec_box.day_init >= ev_from_day) & (rec_box.day_init <= ev_to_day)]
    alarm_months = alarms[KEY + ["T"]].drop_duplicates().assign(t0=lambda frame: frame["T"].map(mi_to_day))
    pairs = events.merge(alarm_months, on=KEY, how="left")
    pairs["lead"] = pairs.day_init - pairs.t0
    pairs = pairs[(pairs.lead >= 0) & (pairs.lead <= max_lead_days)]
    longest_lead = pairs.groupby("res_event_number").lead.max()  # earliest alarm = longest lead
    coverage = pd.DataFrame({"res_event_number": events.res_event_number.unique()})
    coverage["lead_days"] = coverage.res_event_number.map(longest_lead)
    coverage["caught"] = coverage.lead_days.notna()
    coverage["weight"] = (coverage.lead_days.fillna(0) / full_credit_days).clip(upper=1.0).where(coverage.caught, 0.0)
    return coverage


def summary(coverage: pd.DataFrame) -> dict[str, float | int]:
    """Key figures of an `event_coverage` table; nan where the table has no event (or no caught event)."""
    caught = coverage[coverage.caught]
    result: dict[str, float | int] = {
        "events": int(len(coverage)),
        "caught_share": float(coverage.caught.mean()) if len(coverage) else float("nan"),
        "weighted_score": float(coverage.weight.mean()) if len(coverage) else float("nan"),
        "lead_median_days": float(caught.lead_days.median()) if len(caught) else float("nan"),
    }
    for months in LEAD_MONTHS:
        result[f"caught_ge_{months}m"] = (
            float((coverage.lead_days >= months * DAYS_PER_MONTH).mean()) if len(coverage) else float("nan")
        )
    return result
