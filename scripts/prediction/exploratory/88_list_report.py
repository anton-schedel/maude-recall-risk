"""All reported numbers of the constant recall list of 2,000 (model S, baselines sections 43, 45-47, 49 and 51), in
one place. The dynamic list, the main design, is reported by `89_size_rule.py` (baselines sections 52 to 55).

These numbers count boxes (site x product code) and MAUDE devices only: the second reading since 2026-12-14. The
headline counts one entry per owner x product code and is reported by `94_entry_list.py` (sections 78 and 79).

Reads the stored scores of S (bench.py writes them) and prints, per cohort 2017 / 2018 / 2019:
  1. headline: recalls of the year, reachable share, share on the list, coverage by side, hit rates by list position
  2. list size: coverage for 1,000 to 4,000 devices
  3. slot split: coverage by the number of history slots, and one list by probability without sides
  4. how long before the recall a caught device was already listed (cohorts with a full year of lists before them)
  Cohort 2019 is printed too: it was opened for the adopted design S (baselines sections 43 and 47).
  5. serious recalls: Class I events on the list
  6. list size curve: coverage, hit rate and the yield of the last 250 slots for 250 to 4,000 devices (section 51)
With the argument "ceiling" it also fits the same-year model (labels of the list year itself, cross-fitted by device):
the upper bound of what the features hold when the time gap is removed.

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/88_list_report.py [ceiling]
"""

import hashlib
import sys
from collections.abc import Sized
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import (  # noqa: E402
    BOX,
    DEV,
    FIRST_K,
    HORIZON_DAYS,
    MAIN_LIST_SIZE,
    MODEL_S,
    PARAMS_S,
    SEEDS,
    YEARS,
    Bench,
    CohortParts,
    make_model,
    slot_split,
)
from pred_rules import BENCH_DIR, PRED, day_to_mi, mi_to_day  # noqa: E402
from wl_features import known_label  # noqa: E402

LIST_SIZES = (1000, 2000, 3000, 4000)  # section 2
HISTORY_SLOT_CHOICES = (900, 1200, 1400, 1500, 1800)  # section 3, next to the split of the rule
LISTS_BACK = (1, 3, 6, 12)  # section 4: the last k monthly lists
CURVE_SIZES = range(250, 4001, 250)  # section 6
CURVE_PRINTED_UP_TO = 3000  # the curve is printed up to this size, and for the largest size
SEALED_YEAR = 2019
CEILING_NAME = "CEIL_sameyear"
LABELS_KNOWN_AFTER_YEARS = 3  # the same-year model takes the labels as known three years after the list year


def percent(share: float) -> str:
    """A share as text with one decimal, such as 12.3%."""
    return f"{100 * share:.1f}%"


def year_events(bench: Bench, recalls: pd.DataFrame, year: int) -> tuple[set[str], pd.DataFrame]:
    """Recall events initiated in the year: (ids of all of them, the event x box rows with the initiation month)."""
    T0 = year * 12
    ids = set(recalls[(recalls.day_init >= mi_to_day(T0)) & (recalls.day_init < mi_to_day(T0 + 12))].res_event_number)
    event_boxes = bench.recall_boxes[bench.recall_boxes.res_event_number.isin(ids)].copy()
    event_boxes["init_mi"] = event_boxes.day_init.map(day_to_mi)
    return ids, event_boxes


def monthly_lists(scores: pd.DataFrame, year: int) -> pd.DataFrame:
    """Scores of one cohort with the rank inside the side (rs) and over both sides (rg) for every monthly list."""
    monthly = scores[(scores.cohort == year) & (scores["T"] >= year * 12 - 1)].copy()
    monthly["list_mi"] = monthly["T"] + 1
    monthly["rs"] = monthly.groupby(["T", "has_hist"]).p.rank(ascending=False, method="first")
    monthly["rg"] = monthly.groupby("T").p.rank(ascending=False, method="first")
    return monthly


def january_of(monthly: pd.DataFrame, year: int) -> pd.DataFrame:
    """The rows of the January list of a cohort."""
    return monthly[monthly["T"] == year * 12 - 1]


def reached_events(event_boxes: pd.DataFrame, monthly: pd.DataFrame) -> pd.DataFrame:
    """Event x box rows whose box has a row on the list of the month of initiation."""
    return event_boxes.merge(monthly, left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])


def coverage_by_side(reached: pd.DataFrame, on_list: pd.Series) -> tuple[float, float, float]:
    """(all, history, no history): share of the events with a listed box.

    An event belongs to the history side if any of its boxes is a history box (as `hh` in Bench.parts), whichever of
    its boxes is the listed one.
    """
    events = reached.assign(on=on_list).groupby("res_event_number").agg(on=("on", "any"), hh=("has_hist", "any"))
    return events.on.mean(), events.on[events.hh].mean(), events.on[~events.hh].mean()


def print_headline(bench: Bench, recalls: pd.DataFrame, parts: CohortParts) -> None:
    """Section 1: share of the recalls on the list and hit rates by list position."""
    print("== 1. Headline (list of 2,000, re-ranked monthly, slots split by expectation)")
    for year in YEARS:
        ids, _ = year_events(bench, recalls, year)
        events, january = parts[year]
        n_hist, n_nohist = slot_split(january, MAIN_LIST_SIZE)
        print(
            f"{year}: recalls {len(ids)}, reachable {len(events)} ({percent(len(events) / len(ids))}); "
            f"on the list {percent(events.c2000.sum() / len(ids))} of all, "
            f"{percent(events.c2000.mean())} of reachable (history {percent(events.c2000[events.hh].mean())}, "
            f"no history {percent(events.c2000[~events.hh].mean())}); "
            f"list of 1,000: {percent(events.c1000.mean())} of reachable; "
            f"slots history / no history {n_hist} / {n_nohist}"
        )
        by_probability = ", ".join(
            f"{K}: {percent(january.y[january[f'q{K}']].mean())} "
            f"({int((january[f'q{K}'] & ~january.has_hist).sum())} no-history)"
            for K in FIRST_K
        )
        interleaved = ", ".join(f"{K}: {percent(january.y[january[f'k{K}']].mean())}" for K in FIRST_K)
        print(
            "      recalled within 12 months, first K in probability order: "
            + by_probability
            + " | interleaved order: "
            + interleaved
        )


def print_size_and_split(bench: Bench, recalls: pd.DataFrame, scores: pd.DataFrame) -> None:
    """Sections 2 and 3: coverage by list size and by the number of history slots."""
    print("\n== 2. List size and 3. slot split (share of the reachable events on the list in the month of initiation)")
    for year in YEARS:
        monthly = monthly_lists(scores, year)
        january = january_of(monthly, year)
        _, event_boxes = year_events(bench, recalls, year)
        reached = reached_events(event_boxes, monthly)
        sizes = []
        for size in LIST_SIZES:
            n_hist, n_nohist = slot_split(january, size)
            on_list = reached.rs <= np.where(reached.has_hist, n_hist, n_nohist)
            sizes.append(f"{size}: {percent(coverage_by_side(reached, on_list)[0])}")
        print(f"{year}: list size  " + ", ".join(sizes))
        rule = slot_split(january, MAIN_LIST_SIZE)[0]
        for n_hist in sorted({*HISTORY_SLOT_CHOICES, rule}):
            on_list = reached.rs <= np.where(reached.has_hist, n_hist, MAIN_LIST_SIZE - n_hist)
            share_all, share_hist, share_nohist = coverage_by_side(reached, on_list)
            print(
                f"      history slots {n_hist:5d}{' (rule)' if n_hist == rule else '       '}: "
                f"all {percent(share_all)}, history {percent(share_hist)}, no history {percent(share_nohist)}"
            )
        share_all, share_hist, share_nohist = coverage_by_side(reached, reached.rg <= MAIN_LIST_SIZE)
        n_nohist_listed = int(((january.rg <= MAIN_LIST_SIZE) & ~january.has_hist).sum())
        print(
            f"      one list by probability: all {percent(share_all)}, history {percent(share_hist)}, "
            f"no history {percent(share_nohist)}; "
            f"no-history devices on it in January {n_nohist_listed}"
        )


def print_listed_before(bench: Bench, recalls: pd.DataFrame, scores: pd.DataFrame) -> None:
    """Section 4: how long before the recall a caught device was already on the list."""
    print("\n== 4. Listed before the recall (lists of the year before and of the year itself)")
    for year in YEARS[1:]:
        yearly_lists: list[pd.DataFrame] = []
        for list_year in (year - 1, year):  # every list is made by the model of its own year
            monthly = monthly_lists(scores, list_year)
            n_hist, n_nohist = slot_split(january_of(monthly, list_year), MAIN_LIST_SIZE)
            yearly_lists.append(monthly[monthly.rs <= np.where(monthly.has_hist, n_hist, n_nohist)][[*BOX, "list_mi"]])
        lists = pd.concat(yearly_lists)
        _, event_boxes = year_events(bench, recalls, year)
        reached = reached_events(event_boxes, monthly_lists(scores, year)[[*BOX, "list_mi"]])
        n_reachable = reached.res_event_number.nunique()
        listings = reached[["res_event_number", *BOX, "init_mi"]].merge(lists, on=BOX)  # every list a box was on
        line = []
        for k in LISTS_BACK:
            in_last_k = listings[(listings.list_mi <= listings.init_mi) & (listings.list_mi > listings.init_mi - k)]
            line.append(f"last {k}: {percent(in_last_k.res_event_number.nunique() / n_reachable)}")
        last_year = listings[
            (listings.list_mi <= listings.init_mi) & (listings.list_mi > listings.init_mi - 12)
        ].assign(back=lambda frame: frame.init_mi - frame.list_mi)
        caught_at_init = set(last_year[last_year.back == 0].res_event_number)  # caught in the month of initiation
        caught = last_year[last_year.res_event_number.isin(caught_at_init)]

        def share_of_caught(events: Sized, n_caught: int = len(caught_at_init)) -> str:
            return percent(len(events) / n_caught)

        n_lists = caught.groupby("res_event_number").back.nunique()
        distinct = (
            lists[(lists.list_mi >= year * 12) & (lists.list_mi < year * 12 + 12)][BOX].drop_duplicates().shape[0]
        )
        print(
            f"{year}: on one of the last k lists: "
            + ", ".join(line)
            + f"; distinct devices listed over the year {distinct:,}"
        )
        print(
            f"      of the {len(caught_at_init)} events caught in the month of initiation: "
            f"device also listed 6 months earlier {share_of_caught(set(caught[caught.back == 6].res_event_number))}, "
            f"11 months earlier {share_of_caught(set(caught[caught.back == 11].res_event_number))}, "
            f"on all 12 lists {share_of_caught(n_lists[n_lists == 12].index)}"
        )


def print_class_one(bench: Bench, recalls: pd.DataFrame, parts: CohortParts) -> None:
    """Section 5: the Class I events on the list."""
    print("\n== 5. Serious recalls (Class I)")
    class_one = set(recalls[recalls.cls == "Class I"].res_event_number)
    for years in (DEV, (SEALED_YEAR,)):
        events = pd.concat([parts[year][0] for year in years])
        ids = set().union(*[year_events(bench, recalls, year)[0] for year in years]) & class_one
        reachable = events[events.index.isin(ids)]
        print(
            f"{'+'.join(map(str, years))}: Class I events {len(ids)}, reachable {len(reachable)}; "
            f"on the list of 2,000: {int(reachable.c2000.sum())} = "
            f"{percent(reachable.c2000.sum() / len(ids))} of all, {percent(reachable.c2000.mean())} of reachable; "
            f"list of 1,000: {percent(reachable.c1000.sum() / len(ids))} of all"
        )


def print_size_curve(bench: Bench, recalls: pd.DataFrame, scores: pd.DataFrame) -> None:
    """Section 6: coverage, hit rate and the yield of the last 250 slots by list size."""
    print("\n== 6. List size curve (slots split by the expectation rule; block = the 250 slots added last)")
    for year in YEARS:
        monthly = monthly_lists(scores, year)
        january_scores = january_of(monthly, year)
        ids, event_boxes = year_events(bench, recalls, year)
        reached = reached_events(event_boxes, monthly)
        january = january_scores.merge(event_boxes[BOX].drop_duplicates().assign(y=True), on=BOX, how="left")
        january["y"] = january.y.fillna(False).astype(bool)
        print(
            f"{year}: January devices {len(january):,}, recalled within 12 months {percent(january.y.mean())}\n"
            "      size: of all / of reachable (no history) | list recalled within 12 months | "
            "block, devices outside the list"
        )
        on_smaller_list = np.zeros(len(january), bool)
        for size in CURVE_SIZES:
            n_hist, n_nohist = slot_split(january_scores, size)
            share_all, _, share_nohist = coverage_by_side(
                reached, reached.rs <= np.where(reached.has_hist, n_hist, n_nohist)
            )
            on_list = (january.rs <= np.where(january.has_hist, n_hist, n_nohist)).to_numpy()
            if size <= CURVE_PRINTED_UP_TO or size == CURVE_SIZES[-1]:
                print(
                    f"      {size:5d}: {percent(share_all * reached.res_event_number.nunique() / len(ids))} / "
                    f"{percent(share_all)} ({percent(share_nohist)}) | {percent(january.y[on_list].mean())} | "
                    f"{percent(january.y[on_list & ~on_smaller_list].mean())}, {percent(january.y[~on_list].mean())}"
                )
            on_smaller_list = on_list


def print_ceiling(bench: Bench, scores: pd.DataFrame) -> None:
    """The same-year model: trained on the list year itself, each device scored by the half that never saw it."""
    print(
        "\n== Ceiling: model trained on the list year itself "
        "(true labels, each device scored by the half that never saw it)"
    )
    rows, columns = bench.rows, bench.feature_columns
    # a device is in the same half in every month
    half = np.array(
        [
            int(hashlib.md5(f"{firm_key}|{product_code}".encode()).hexdigest(), 16) % 2
            for firm_key, product_code in zip(rows.firm_key, rows.product_code)
        ]
    )
    cohort_scores = []
    for year in DEV:
        T0 = year * 12
        is_scored = ((rows["T"] >= T0 - 1) & (rows["T"] <= T0 + 10)).to_numpy()
        is_train = ((rows["T"] >= T0 - 12) & (rows["T"] <= T0 + 10)).to_numpy()
        scored, train = rows[is_scored], rows[is_train]
        labels = np.asarray(
            known_label(train, bench.recall_boxes, (year + LABELS_KNOWN_AFTER_YEARS) * 12, HORIZON_DAYS)
        )
        probability = np.zeros(len(scored))
        for has_history in (True, False):
            for scored_half in (0, 1):
                in_train = (train.has_hist.to_numpy() == has_history) & (half[is_train] != scored_half)
                in_scored = (scored.has_hist.to_numpy() == has_history) & (half[is_scored] == scored_half)
                for seed in SEEDS:
                    model = make_model(seed, PARAMS_S).fit(train.loc[in_train, columns], labels[in_train])
                    probability[in_scored] += np.asarray(model.predict_proba(scored.loc[in_scored, columns]))[
                        :, 1
                    ] / len(SEEDS)
        cohort_scores.append(scored[[*BOX, "T", "has_hist", "vol12"]].assign(p=probability, cohort=year))
    pd.concat([*cohort_scores, scores[scores.cohort == SEALED_YEAR]]).to_parquet(
        BENCH_DIR / f"scores_{CEILING_NAME}.parquet", index=False
    )
    comparison = bench.compare(CEILING_NAME, ref=MODEL_S)
    print(comparison[comparison.metric.str.contains("coverage|first")].to_string(index=False))


def main() -> None:
    """Print the report of the constant list; with `ceiling` also fit and compare the same-year model."""
    pd.set_option("display.width", 250)
    with_ceiling = "ceiling" in sys.argv[1:]
    bench = Bench(feats=with_ceiling)
    recalls = pd.read_parquet(PRED / "recalls.parquet")
    scores = bench.scores(MODEL_S)
    parts = bench.parts(MODEL_S)
    print_headline(bench, recalls, parts)
    print_size_and_split(bench, recalls, scores)
    print_listed_before(bench, recalls, scores)
    print_class_one(bench, recalls, parts)
    print_size_curve(bench, recalls, scores)
    if with_ceiling:
        print_ceiling(bench, scores)


if __name__ == "__main__":
    main()
