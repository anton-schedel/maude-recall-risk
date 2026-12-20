"""The dynamic list, the main design: its length follows the recall volume (decision of 2026-11-02, confirmed
2026-12-03; baselines sections 29 and 52 to 55). The constant list of 2,000 (`bench.py`) runs alongside as the
comparison. The sizes written here are the slots of the adopted list; the catches printed here count boxes (site x
product code), the second reading since 2026-12-14. The headline per owner x product code is reported by
`94_entry_list.py`.

Size of a side in list month m = k_side x number of devices of the side recalled in the last 12 months, counted from
the recalls public before m and corrected for the publication delay (each device weighs 1 / F(months since
initiation); F = share of recalls public within that many months, from recalls initiated 24 to 60 months before m and
public by m). The side of a recalled device is its side in the month before the recall. The count that sets the size
is the mean of the counts known at the last 6 list months (section 53: half the month-to-month swing, same accuracy).
k_side is tuned so that the average size of a side over the tuning cohorts equals its slots on the constant list of
2,000.

Prints, on the stored scores of S: the volume error of the count, the monthly sizes, and the recalls caught by the
dynamic list, by the constant list of 2,000 and by a constant list of the same average size. k tuned on 2017 shows the
rule out of sample in 2018 / 2019; k tuned on 2017-2019 is the rule for the final years (list years 2020-2025).

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/89_size_rule.py
"""

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BOX, MAIN_LIST_SIZE, MODEL_S, YEARS, Bench, slot_split  # noqa: E402
from pred_rules import BENCH_DIR, PRED, MonthIndex, day_to_mi, mi_to_day  # noqa: E402

type Side = bool  # True = history side, False = no-history side
type PerMonthAndSide = dict[tuple[MonthIndex, Side], float]

SIDES: tuple[Side, Side] = (True, False)
SIDE_NAME = {True: "history", False: "no history"}
SMOOTH = 6  # the size uses the mean of the counts known at the last 6 list months (section 53)
MIN_DELAY_SHARE = 0.05  # floor of F, so that a very recent recall does not get an extreme weight
# the two tunings of k that are reported: label, cohorts k is tuned on
TUNINGS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("k tuned on 2017 (2018 and 2019 out of sample)", (2017,)),
    ("k tuned on 2017-2019 (rule for the final years 2020-2025)", YEARS),
)


class Cohort(NamedTuple):
    """The lists and recalls of one cohort year."""

    reached: pd.DataFrame  # recall event x box with a row on the list of the month of initiation; rs = rank on its side
    january: pd.DataFrame  # the January list with y (recalled within the year)
    n_events: int  # every recall event initiated in the year
    slots: dict[Side, int]  # slots of each side on the constant list of 2,000


def percent(share: float) -> str:
    """A share as text with one decimal, such as 12.3%."""
    return f"{100 * share:.1f}%"


def recall_table(bench: Bench) -> pd.DataFrame:
    """One row per recall x device box with a row in the month before the recall.

    Adds the months of initiation and publication (init_mi, pub_mi), the delay between them in months, and the side of
    the box in the month before the recall.
    """
    recall_boxes = bench.recall_boxes.assign(
        init_mi=bench.recall_boxes.day_init.map(day_to_mi), pub_mi=bench.recall_boxes.day_public.map(day_to_mi)
    )
    side = bench.rows.set_index([*BOX, "T"]).has_hist
    month_before = pd.MultiIndex.from_arrays(
        [recall_boxes.firm_key, recall_boxes.product_code, recall_boxes.init_mi - 1]
    )
    recall_boxes["side"] = side.reindex(month_before).to_numpy()
    recall_boxes = recall_boxes[recall_boxes.side.notna()].copy()
    recall_boxes["side"] = recall_boxes.side.astype(bool)
    recall_boxes["delay"] = (recall_boxes.pub_mi - recall_boxes.init_mi).clip(lower=0)
    return recall_boxes


def delay_share(
    recalls: pd.DataFrame, month: MonthIndex, side: Side, months_since_initiation: np.ndarray
) -> np.ndarray:
    """F(x): share of recalls public within x months of initiation, as known in `month`."""
    settled = recalls[
        (recalls.init_mi >= month - 60)
        & (recalls.init_mi < month - 24)
        & (recalls.pub_mi < month)
        & (recalls.side == side)
    ]
    delays = np.sort(settled.delay.to_numpy())
    public_within = np.searchsorted(delays, np.maximum(months_since_initiation, 0), side="right") / len(delays)
    return np.maximum(public_within, MIN_DELAY_SHARE)


def volume(recalls: pd.DataFrame, month: MonthIndex, side: Side) -> float:
    """Delay-corrected number of devices of the side with a recall initiated in the 12 months before `month`.

    Only recalls public before `month` are counted.
    """
    recent = recalls[
        (recalls.init_mi >= month - 12) & (recalls.init_mi < month) & (recalls.pub_mi < month) & (recalls.side == side)
    ]
    weight = 1 / delay_share(recalls, month, side, month - 1 - recent.init_mi.to_numpy())
    return recent.assign(w=weight).groupby(BOX).w.min().sum()


def actual(recalls: pd.DataFrame, month: MonthIndex, side: Side) -> int:
    """Devices of the side with a recall initiated in the 12 months from `month`.

    The true outcome, counted like `volume`.
    """
    following = recalls[(recalls.init_mi >= month) & (recalls.init_mi < month + 12) & (recalls.side == side)]
    return following[BOX].drop_duplicates().shape[0]


def caught(reached: pd.DataFrame, on_list: pd.Series) -> tuple[int, float, float]:
    """(events caught, share caught of the history events, share caught of the no-history events)."""
    events = reached.assign(on=on_list).groupby("res_event_number").agg(on=("on", "any"), hh=("has_hist", "any"))
    return int(events.on.sum()), events.on[events.hh].mean(), events.on[~events.hh].mean()


def load_cohort(bench: Bench, scores: pd.DataFrame, recalls: pd.DataFrame, year: int) -> Cohort:
    """The monthly lists of a cohort year joined with the recalls initiated in that year."""
    T0 = year * 12
    monthly = scores[(scores.cohort == year) & (scores["T"] >= T0 - 1)].copy()
    monthly["list_mi"] = monthly["T"] + 1
    monthly["rs"] = monthly.groupby(["T", "has_hist"]).p.rank(ascending=False, method="first")
    january_scores = monthly[monthly["T"] == T0 - 1]
    first_day, next_year = mi_to_day(T0), mi_to_day(T0 + 12)
    n_events = recalls[(recalls.day_init >= first_day) & (recalls.day_init < next_year)].res_event_number.nunique()
    year_recalls = bench.recall_boxes[
        (bench.recall_boxes.day_init >= first_day) & (bench.recall_boxes.day_init < next_year)
    ].copy()
    year_recalls["init_mi"] = year_recalls.day_init.map(day_to_mi)
    reached = year_recalls.merge(monthly, left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])
    january = january_scores.merge(year_recalls[BOX].drop_duplicates().assign(y=True), on=BOX, how="left")
    january["y"] = january.y.fillna(False).astype(bool)
    slots = dict(zip(SIDES, slot_split(january_scores, MAIN_LIST_SIZE)))
    return Cohort(reached, january, n_events, slots)


def print_volume_error(recalls: pd.DataFrame, smoothed: PerMonthAndSide, months: dict[int, range]) -> None:
    """Section 1: the count that sets the size against the devices recalled in the next 12 months."""
    print(
        f"== 1. Volume: delay-corrected count of the last 12 months (mean of the last {SMOOTH} list months) "
        "against the devices recalled in the next 12 months"
    )
    for side in SIDES:
        line = []
        for year in YEARS:
            predicted = np.mean([smoothed[month, side] for month in months[year]])
            observed = np.mean([actual(recalls, month, side) for month in months[year]])
            line.append(f"{year}: {predicted:.0f} vs {observed:.0f} ({100 * (predicted / observed - 1):+.1f}%)")
        print(f"{SIDE_NAME[side]:>10}: " + ", ".join(line))


def print_lists(
    label: str,
    tuned_on: tuple[int, ...],
    cohorts: dict[int, Cohort],
    smoothed: PerMonthAndSide,
    months: dict[int, range],
) -> None:
    """Section 2 for one tuning of k: the monthly sizes and what the lists catch; writes the sizes as CSV."""
    k = {
        side: np.mean([cohorts[year].slots[side] for year in tuned_on])
        / np.mean([smoothed[month, side] for year in tuned_on for month in months[year]])
        for side in SIDES
    }
    print(f"\n== 2. Lists, {label}: k history {k[True]:.3f}, k no history {k[False]:.3f}")
    rows = []
    for year in YEARS:
        cohort = cohorts[year]
        reached, january = cohort.reached, cohort.january
        size = {(month, side): round(k[side] * smoothed[month, side]) for month in months[year] for side in SIDES}
        total = [size[month, True] + size[month, False] for month in months[year]]
        average = {side: round(np.mean([size[month, side] for month in months[year]])) for side in SIDES}
        on_dynamic = reached.rs <= np.array(
            [size[month, side] for month, side in zip(reached.list_mi, reached.has_hist)]
        )
        on_same_size = reached.rs <= np.where(reached.has_hist, average[True], average[False])
        on_constant = reached.rs <= np.where(reached.has_hist, cohort.slots[True], cohort.slots[False])
        january_listed = (
            january.rs <= np.where(january.has_hist, size[year * 12, True], size[year * 12, False])
        ).to_numpy()
        n_reachable = reached.res_event_number.nunique()
        n_dynamic, share_hist, share_nohist = caught(reached, on_dynamic)
        n_same_size, n_constant = caught(reached, on_same_size)[0], caught(reached, on_constant)[0]
        print(
            f"{year}: size average {np.mean(total):,.0f} (min {min(total):,}, max {max(total):,}; "
            f"history {average[True]:,}, no history {average[False]:,})\n"
            f"      dynamic list: {percent(n_dynamic / cohort.n_events)} of all recalls, "
            f"{percent(n_dynamic / n_reachable)} of reachable "
            f"(history {percent(share_hist)}, no history {percent(share_nohist)}); "
            f"January list recalled within 12 months {percent(january.y[january_listed].mean())}\n"
            f"      constant list of the same average size: {percent(n_same_size / n_reachable)} of reachable; "
            f"constant 2,000: {percent(n_constant / cohort.n_events)} of all, "
            f"{percent(n_constant / n_reachable)} of reachable"
        )
        rows += [
            {
                "tuned_on": "+".join(map(str, tuned_on)),
                "cohort": year,
                "list_mi": month,
                "history": size[month, True],
                "no_history": size[month, False],
            }
            for month in months[year]
        ]
    pd.DataFrame(rows).to_csv(BENCH_DIR / f"size_rule_k{'_'.join(map(str, tuned_on))}.csv", index=False)


def main() -> None:
    """Compute the size rule on the stored scores of S, print the report and write the sizes."""
    bench = Bench()
    recalls_by_box = recall_table(bench)
    recalls = pd.read_parquet(PRED / "recalls.parquet")
    scores = bench.scores(MODEL_S)
    months = {year: range(year * 12, year * 12 + 12) for year in YEARS}
    # the count as known in each list month, and its mean over the last SMOOTH list months
    monthly_count = {
        (month, side): volume(recalls_by_box, month, side)
        for year in YEARS
        for month in range(year * 12 - SMOOTH + 1, year * 12 + 12)
        for side in SIDES
    }
    smoothed: PerMonthAndSide = {
        (month, side): np.mean([monthly_count[month - back, side] for back in range(SMOOTH)])
        for year in YEARS
        for month in months[year]
        for side in SIDES
    }
    cohorts = {year: load_cohort(bench, scores, recalls, year) for year in YEARS}

    print_volume_error(recalls_by_box, smoothed, months)
    for label, tuned_on in TUNINGS:
        print_lists(label, tuned_on, cohorts, smoothed, months)


if __name__ == "__main__":
    main()
