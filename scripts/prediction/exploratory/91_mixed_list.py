"""The list with devices outside MAUDE in it (decision of 2026-12-09, baselines sections 62 and 63).

Built on the list by boxes (site x product code), the second reading since 2026-12-14; `94_entry_list.py` applies the
same rule to the adopted list with one entry per owner x product code.

Devices outside MAUDE are owner x product code pairs of FDA's registration and listing data without a MAUDE report on
1 January, ranked by the model of `86_outside_listing.py`. How many of them get a slot is decided every January by the
probabilities: the riskiest outside device replaces the listed MAUDE device with the lowest probability as long as
its own probability is higher (no number is tuned). The slots are kept for the year; the other slots are the main
list (model S, two sides, re-ranked monthly), shortened on the side that gave the slots. A fixed 100 outside devices
(the first version, section 63) is printed for comparison.

Reported for the constant list of 2,000 and for the dynamic list (`89_size_rule.py`, factors of the final years), each
with and without the outside slots: share of all recalls of the year on the list in the month of initiation, and share
of the January list recalled within 12 months. A recall on an outside device counts when the main list does not hold
it already.

Needs the outputs of 86 (`bench/outside_listing_<year>.parquet`) and 89 (`bench/size_rule_k2017_2018_2019.csv`).

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/91_mixed_list.py
"""

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import reglist  # noqa: E402
from bench import BOX, MAIN_LIST_SIZE, MODEL_S, YEARS, Bench, slot_split  # noqa: E402
from pred_rules import BENCH_DIR, PRED, MonthIndex, day_to_mi, mi_to_day  # noqa: E402

type Slots = tuple[int, int]  # (history slots, no-history slots) of one monthly list
type OutsideSlots = tuple[int, int]  # (outside devices on the list, of them taken from the history side)

FIXED = 100  # the fixed number of the first version, for comparison
OUTSIDE_DEVICE = ["owner", "product_code"]
LIST_KINDS = ("constant", "dynamic")
BOOTSTRAP_REPS = 4000


class Year(NamedTuple):
    """The lists, recalls and outside devices of one cohort year."""

    first_month: MonthIndex  # January
    reached: pd.DataFrame  # recall event x box with a row on the list of the month of initiation; rs = rank on its side
    january: pd.DataFrame  # the January list with y (recalled within the year)
    event_ids: list[str]  # every recall event initiated in the year
    outside_rank: pd.Series  # recall event -> rank of its best-ranked outside device
    outside_recalled: np.ndarray  # per outside device in rank order: recalled within the year
    outside_probability: np.ndarray  # per outside device in rank order
    slots: dict[str, dict[MonthIndex, Slots]]  # list kind -> list month -> slots of the MAUDE-only list


def percent(share: float) -> str:
    """A share as text with one decimal, such as 12.3%."""
    return f"{100 * share:.1f}%"


def recalls_by_owner_and_code(recalls: pd.DataFrame) -> pd.DataFrame:
    """One row per recall, registered owner and product code the recall names: res_event_number, owner, product_code,
    day_init. Recalls without a registered owner are left out."""
    owned = recalls[recalls.owner.notna()].assign(product_code=recalls.codes.astype(str).str.split(";"))
    owned = owned.explode("product_code")
    return owned[owned.product_code.str.len() == 3][["res_event_number", *OUTSIDE_DEVICE, "day_init"]].drop_duplicates()


def load_year(
    year: int,
    bench: Bench,
    scores: pd.DataFrame,
    recalls: pd.DataFrame,
    owner_recalls: pd.DataFrame,
    dynamic_sizes: pd.DataFrame,
) -> Year:
    """Put the monthly lists of a year together with its recalls and the ranking of the outside devices."""
    T0 = year * 12
    first_day, next_year = mi_to_day(T0), mi_to_day(T0 + 12)
    monthly = scores[(scores.cohort == year) & (scores["T"] >= T0 - 1)].copy()
    monthly["list_mi"] = monthly["T"] + 1
    monthly["rs"] = monthly.groupby(["T", "has_hist"]).p.rank(ascending=False, method="first")
    january_scores = monthly[monthly["T"] == T0 - 1]
    year_recalls = bench.recall_boxes[
        (bench.recall_boxes.day_init >= first_day) & (bench.recall_boxes.day_init < next_year)
    ].copy()
    year_recalls["init_mi"] = year_recalls.day_init.map(day_to_mi)
    reached = year_recalls.merge(monthly, left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])
    january = january_scores.merge(year_recalls[BOX].drop_duplicates().assign(y=True), on=BOX, how="left")
    january["y"] = january.y.fillna(False).astype(bool)
    event_ids = sorted(set(recalls[(recalls.day_init >= first_day) & (recalls.day_init < next_year)].res_event_number))

    outside = (
        pd.read_parquet(BENCH_DIR / f"outside_listing_{year}.parquet")
        .sort_values("p", ascending=False)
        .reset_index(drop=True)
    )
    ranks = np.arange(len(outside)) + 1
    recalled_outside = owner_recalls[
        (owner_recalls.day_init >= first_day) & (owner_recalls.day_init < next_year)
    ].merge(outside[OUTSIDE_DEVICE].assign(rank=ranks), on=OUTSIDE_DEVICE)
    outside_rank = recalled_outside.groupby("res_event_number")[
        "rank"
    ].min()  # best-ranked outside device of each recall
    year_sizes = dynamic_sizes[dynamic_sizes.cohort == year].set_index("list_mi")
    slots = {
        "constant": {month: slot_split(january_scores, MAIN_LIST_SIZE) for month in range(T0, T0 + 12)},
        "dynamic": {
            month: (int(year_sizes.history[month]), int(year_sizes.no_history[month])) for month in range(T0, T0 + 12)
        },
    }
    return Year(
        first_month=T0,
        reached=reached,
        january=january,
        event_ids=event_ids,
        outside_rank=outside_rank,
        outside_recalled=np.isin(ranks, recalled_outside["rank"].to_numpy()),
        outside_probability=outside.p.to_numpy(),
        slots=slots,
    )


def outside_by_probability(data: Year, kind: str) -> OutsideSlots:
    """Outside devices that beat the listed device they replace: the riskiest outside device against the listed
    device with the lowest probability, the next against the next, as long as the outside probability is higher."""
    january = data.january
    n_hist, n_nohist = data.slots[kind][data.first_month]
    listed = january[january.rs <= np.where(january.has_hist, n_hist, n_nohist)].sort_values("p")
    n_outside = int((data.outside_probability[: len(listed)] > listed.p.to_numpy()).cumprod().sum())
    return n_outside, int(listed.has_hist.to_numpy()[:n_outside].sum())


def outside_fixed(data: Year, kind: str) -> OutsideSlots:
    """A fixed number of outside devices, taken from the two sides in proportion to their slots."""
    n_hist, n_nohist = data.slots[kind][data.first_month]
    return FIXED, round(FIXED * n_hist / (n_hist + n_nohist))


def print_year(year: int, data: Year, caught_by_list: dict[tuple[str, str], list[np.ndarray]]) -> None:
    """Print what the three variants of each list kind catch in a year, and store it per recall event."""
    reached, january, event_ids = data.reached, data.january, data.event_ids
    print(f"\n== {year}: recalls {len(event_ids)}")
    for kind in LIST_KINDS:
        variants = (
            ("MAUDE only", (0, 0)),
            (f"fixed {FIXED} outside", outside_fixed(data, kind)),
            ("outside by probability", outside_by_probability(data, kind)),
        )
        for name, (n_outside, from_hist) in variants:
            # the main list is shortened on the side that gave the slots
            slots = {
                month: (n_hist - from_hist, n_nohist - (n_outside - from_hist))
                for month, (n_hist, n_nohist) in data.slots[kind].items()
            }
            side_slots = np.array(
                [
                    slots[month][0] if has_hist else slots[month][1]
                    for month, has_hist in zip(reached.list_mi, reached.has_hist)
                ]
            )
            caught = set(reached[reached.rs <= side_slots].res_event_number) | set(
                data.outside_rank[data.outside_rank <= n_outside].index
            )
            n_hist_january, n_nohist_january = slots[data.first_month]
            on_list = january.rs <= np.where(january.has_hist, n_hist_january, n_nohist_january)
            hit_rate = (january.y[on_list].sum() + data.outside_recalled[:n_outside].sum()) / (
                on_list.sum() + n_outside
            )
            average_length = np.mean([sum(month_slots) for month_slots in slots.values()]) + n_outside
            print(
                f"   {kind:8s} list, {name:22s}: {n_outside:3d} outside ({from_hist} from the history side), "
                f"average length {average_length:,.0f}; "
                f"{percent(len(caught) / len(event_ids))} of all recalls; "
                f"January list recalled within 12 months {percent(hit_rate)}"
            )
            caught_by_list.setdefault((kind, name.split()[0]), []).append(
                np.array([event in caught for event in event_ids])
            )


def print_pooled(caught_by_list: dict[tuple[str, str], list[np.ndarray]]) -> None:
    """Print the pooled gain of the outside slots over the MAUDE-only list (paired Poisson bootstrap)."""
    rng = np.random.default_rng(0)
    print("\n== all three years: share of all recalls, against the MAUDE-only list (paired bootstrap, 90% interval)")
    for kind in LIST_KINDS:
        maude_only = np.concatenate(caught_by_list[kind, "MAUDE"]).astype(float)
        weights = rng.poisson(1, (BOOTSTRAP_REPS, len(maude_only)))
        for name in ("fixed", "outside"):
            mixed = np.concatenate(caught_by_list[kind, name]).astype(float)
            low, high = np.percentile((weights @ mixed - weights @ maude_only) / weights.sum(1), [5, 95])
            label = "fixed number" if name == "fixed" else "by probability"
            print(
                f"   {kind:8s}, {label:14s}: "
                f"{100 * (mixed.mean() - maude_only.mean()):+.2f} points ({100 * low:+.2f} .. {100 * high:+.2f})"
            )


def main() -> None:
    """Print the mixed lists of every cohort year and their pooled comparison."""
    bench = Bench(feats=False)
    scores = bench.scores(MODEL_S)
    recalls = pd.read_parquet(PRED / "recalls.parquet")
    recalls["owner"] = reglist.recall_owner(recalls)
    owner_recalls = recalls_by_owner_and_code(recalls)
    dynamic_sizes = pd.read_csv(BENCH_DIR / "size_rule_k2017_2018_2019.csv")
    caught_by_list: dict[tuple[str, str], list[np.ndarray]] = {}
    for year in YEARS:
        data = load_year(year, bench, scores, recalls, owner_recalls, dynamic_sizes)
        print_year(year, data, caught_by_list)
    print_pooled(caught_by_list)


if __name__ == "__main__":
    main()
