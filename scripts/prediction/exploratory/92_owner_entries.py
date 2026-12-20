"""One entry per owner x product code on the list (baselines section 68, variant 152; adopted as the list entry and
the headline on 2026-12-14, section 78). In the output "by boxes" names the list per site x product code, the design
before that.

The list by boxes ranks site x product code. About 135 of 2,000 slots go to a further site of an owner that is
already listed with the same product code. Here the same scores of S are used, but a box is skipped when its owner x
product code is already on the list (history side first), and the slot goes to the next box of the side. The rule R1
(most own recalls in 36 months) is built the same way for comparison. Nothing is trained.

Measure for all lists: a recall is caught when a box of its owner x product code is on the list in the month of
initiation; share of the January list's pairs recalled within 12 months. Which boxes are one entry comes from
`owners.entries(year)`: same registration number on the reports before the list year, or same owner and like names.

Needs `bench/size_rule_k2017_2018_2019.csv` (89). Log: `bench/owner_entries.log`.

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/92_owner_entries.py [confirm]
"""

import sys
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BOX, MAIN_LIST_SIZE, MODEL_S, Bench, slot_split  # noqa: E402
from pred_rules import BENCH_DIR, PRED, MonthIndex, day_to_mi, mi_to_day  # noqa: E402

type Slots = tuple[int, int]  # (history slots, no-history slots) of one monthly list
type CaughtByYear = dict[int, np.ndarray]  # year -> one 0/1 value per recall event of the year: caught or not

ENTRY = ["owner", "product_code"]  # a list entry; the column `owner` holds the entry id of `owners.entries`
DEVELOPMENT_YEARS = (2017, 2018)
SEALED_YEAR = 2019  # shown only with the argument `confirm`
LIST_KINDS = ("dynamic", "constant")
MODELS = ("S", "R1")
LIST_NAMES = ("S by boxes", "S one entry", "R1 by boxes", "R1 one entry")
BOOTSTRAP_REPS = 4000
SELF_PREFIX = "self:"  # entry id of a box that is not in the entry table


def with_entry(frame: pd.DataFrame, entry_of_box: pd.DataFrame) -> pd.DataFrame:
    """Add the entry id of each box as column `owner`; a box without one is its own entry."""
    frame = frame.merge(entry_of_box, on=BOX, how="left")
    frame["owner"] = frame.owner.fillna(SELF_PREFIX + frame.firm_key)
    return frame


def one_entry_rows(by_probability: pd.DataFrame, slots: Slots) -> list:
    """Index of the rows of a list with one row per entry: history side first, then the no-history side.

    A box is skipped when its entry is already on the list, and the slot goes to the next box of the side.
    """
    listed_entries, rows = set(), []
    for has_history, n_slots in zip((True, False), slots):
        side = by_probability.has_hist.to_numpy() == has_history
        n_taken = 0
        for row, entry in zip(by_probability.index[side], map(tuple, by_probability.loc[side, ENTRY].to_numpy())):
            if n_taken >= n_slots:
                break
            if entry in listed_entries:
                continue
            listed_entries.add(entry)
            rows.append(row)
            n_taken += 1
    return rows


def month_lists(month_rows: pd.DataFrame, slots: Slots) -> dict[str, pd.DataFrame]:
    """The four lists of one month: S and the rule R1, each by boxes and with one row per entry."""
    n_hist, n_nohist = slots
    by_probability = month_rows.sort_values("p", ascending=False)
    by_rule = month_rows.sort_values(["hist36", "months_since_recall", "vol12"], ascending=[False, True, False])
    return {
        "S by boxes": pd.concat(
            [
                by_probability[by_probability.has_hist].head(n_hist),
                by_probability[~by_probability.has_hist].head(n_nohist),
            ]
        ),
        "S one entry": month_rows.loc[one_entry_rows(by_probability, slots)],
        "R1 by boxes": by_rule.head(n_hist + n_nohist),
        "R1 one entry": by_rule.drop_duplicates(ENTRY).head(n_hist + n_nohist),
    }


def evaluate_year(
    year: int,
    monthly: pd.DataFrame,
    year_recalls: pd.DataFrame,
    event_ids: list[str],
    dynamic_sizes: pd.DataFrame,
    caught_by_list: dict[tuple[str, str], CaughtByYear],
) -> None:
    """Print the coverage and hit rate of the four lists of a year, dynamic and constant, and store what they caught.

    Args:
        year: the list year.
        monthly: scored boxes of the year's twelve lists with their entry: BOX, owner, list_mi, p, has_hist, hist36,
            months_since_recall, vol12, T.
        year_recalls: recall events initiated in the year per box, with owner and init_mi.
        event_ids: every recall event initiated in the year, sorted.
        dynamic_sizes: the slots of the dynamic list per cohort and list month (89_size_rule.py).
        caught_by_list: (list kind, list name) -> year -> caught or not per event; filled here.
    """
    T0: MonthIndex = year * 12
    january = monthly[monthly["T"] == T0 - 1]
    year_sizes = dynamic_sizes[dynamic_sizes.cohort == year].set_index("list_mi")
    slots_of_month: dict[str, dict[MonthIndex, Slots]] = {
        "constant": {month: slot_split(january, MAIN_LIST_SIZE) for month in range(T0, T0 + 12)},
        "dynamic": {
            month: (int(year_sizes.history[month]), int(year_sizes.no_history[month])) for month in range(T0, T0 + 12)
        },
    }
    recalled_entries = set(map(tuple, year_recalls[ENTRY].to_numpy()))  # owner x code recalled in the year
    for kind in LIST_KINDS:
        monthly_lists: dict[str, list[pd.DataFrame]] = {name: [] for name in LIST_NAMES}
        for month, month_rows in monthly.groupby("list_mi"):
            slots = slots_of_month[kind][cast(MonthIndex, month)]  # groupby keys are untyped
            for name, listed in month_lists(month_rows, slots).items():
                monthly_lists[name].append(listed)
        for name, parts in monthly_lists.items():
            listed_entries = pd.concat(parts)[[*ENTRY, "list_mi"]].drop_duplicates()
            caught = set(
                year_recalls.merge(
                    listed_entries, left_on=[*ENTRY, "init_mi"], right_on=[*ENTRY, "list_mi"]
                ).res_event_number
            )
            january_entries = listed_entries[listed_entries.list_mi == T0]
            hit_rate = np.mean([entry in recalled_entries for entry in map(tuple, january_entries[ENTRY].to_numpy())])
            print(
                f"{year} {kind:8s} {name:13s}: January pairs {len(january_entries):5d}; "
                f"caught {len(caught)} of {len(event_ids)} = {len(caught) / len(event_ids):.1%}; "
                f"pairs recalled within 12 months {hit_rate:.1%}"
            )
            caught_by_list.setdefault((kind, name), {})[year] = np.array(
                [event in caught for event in event_ids], float
            )


def paired_difference(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """Difference of the caught shares a - b in points, with its 90% interval (paired Poisson bootstrap)."""
    weights = rng.poisson(1, (BOOTSTRAP_REPS, len(a)))
    low, high = np.percentile((weights @ a - weights @ b) / weights.sum(1), [5, 95])
    return 100 * (a.mean() - b.mean()), 100 * low, 100 * high


def print_pooled(caught_by_list: dict[tuple[str, str], CaughtByYear], years: tuple[int, ...]) -> None:
    """Print the pooled differences: one entry against by boxes, and S against R1."""
    rng = np.random.default_rng(0)
    for group in (DEVELOPMENT_YEARS, (SEALED_YEAR,)):
        if not all(year in years for year in group):
            continue

        def pooled(kind: str, name: str, group: tuple[int, ...] = group) -> np.ndarray:
            return np.concatenate([caught_by_list[kind, name][year] for year in group])

        for kind in LIST_KINDS:
            for model in MODELS:
                difference, low, high = paired_difference(
                    pooled(kind, model + " one entry"), pooled(kind, model + " by boxes"), rng
                )
                print(
                    f"POOLED {group} {kind} {model}: one entry - by boxes {difference:+.2f} points of all recalls "
                    f"({low:+.2f} .. {high:+.2f})"
                )
            difference, low, high = paired_difference(pooled(kind, "S one entry"), pooled(kind, "R1 one entry"), rng)
            print(f"POOLED {group} {kind}: S - R1, both one entry {difference:+.2f} ({low:+.2f} .. {high:+.2f})")


def main() -> None:
    """Build the lists of every year from the stored scores of S and print their comparison."""
    years = (*DEVELOPMENT_YEARS, SEALED_YEAR) if "confirm" in sys.argv else DEVELOPMENT_YEARS
    bench = Bench()
    scores = bench.scores(MODEL_S)
    # owners.entries(year): one id per list entry
    entry_of_box = {
        year: pd.read_parquet(BENCH_DIR / f"box_entries_{year}.parquet")[[*BOX, "entry"]].rename(
            columns={"entry": "owner"}
        )
        for year in years
    }
    recalls = pd.read_parquet(PRED / "recalls.parquet")
    dynamic_sizes = pd.read_csv(BENCH_DIR / "size_rule_k2017_2018_2019.csv")
    history = bench.rows[[*BOX, "T", "hist36", "months_since_recall"]]

    caught_by_list: dict[tuple[str, str], CaughtByYear] = {}
    for year in years:
        T0 = year * 12
        first_day, next_year = mi_to_day(T0), mi_to_day(T0 + 12)
        recall_boxes = with_entry(bench.recall_boxes, entry_of_box[year])
        monthly = scores[(scores.cohort == year) & (scores["T"] >= T0 - 1)].merge(history, on=[*BOX, "T"], how="left")
        monthly = with_entry(monthly, entry_of_box[year])
        monthly["list_mi"] = monthly["T"] + 1
        year_recalls = recall_boxes[(recall_boxes.day_init >= first_day) & (recall_boxes.day_init < next_year)].copy()
        year_recalls["init_mi"] = year_recalls.day_init.map(day_to_mi)
        event_ids = sorted(
            set(recalls[(recalls.day_init >= first_day) & (recalls.day_init < next_year)].res_event_number)
        )
        evaluate_year(year, monthly, year_recalls, event_ids, dynamic_sizes, caught_by_list)
    print_pooled(caught_by_list, years)


if __name__ == "__main__":
    main()
