"""The adopted list: one entry per owner x product code, with the slots for devices outside MAUDE (baselines sections
78 and 79). Every headline number of the design, for the dynamic list (main design) and the constant list of 2,000.

Nothing is trained: the stored scores of S (`bench.py`), the size rule (`89_size_rule.py`, factors of the final
years), the outside ranking (`86_outside_listing.py`) and the entries (`owners.entries(year)`) are put together.
  - Each side of a monthly list is filled in probability order with one box per entry, history side first; a box whose
    entry is already on the list is skipped.
  - Outside slots, set on the January list and kept for the year: the riskiest outside device replaces the listed
    entry with the lowest probability as long as its own probability is higher. An outside unit is dropped when a box
    with its owner (`owners.py`, per box) and product code is in MAUDE on the list date: it is ranked by S already.
  - A recall is caught when a box of its entry is on the list in the month of initiation, or when it is on a listed
    outside device.
Printed per cohort: (c) the adopted list (entries, measure per entry) with reachable share, sides, hit rates by list
position and Class I; (a) the list by boxes with the measure per site x product code and (b) the same list with the
measure per entry, so that the counting effect (b - a) and the freed-slot effect (c - b) stand apart; the rule R1
(most own recalls in 36 months) with one entry per pair and the same length; the list size curve of the constant
design; where the list works.

Log: `bench/entry_list.log`; one row per recall and kind (reachable, side, on which
list) is stored as `bench/entry_list_events.parquet` (read by `95_knowable.py`), the MAUDE part of the adopted list
of every month as `bench/entry_list_months.parquet`.

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/94_entry_list.py [dev]     (dev: 2017 and 2018 only)
"""

import sys
from pathlib import Path
from typing import Literal, NamedTuple, cast

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import reglist  # noqa: E402
from bench import BOX, DEV, MAIN_LIST_SIZE, MODEL_S, YEARS, Bench, slot_split  # noqa: E402
from pred_rules import BENCH_DIR, FEAT_CACHE_DIR, PRED, ROOT, MonthIndex, day_to_mi, mi_to_day  # noqa: E402

type Slots = tuple[int, int]  # (history slots, no-history slots) of one monthly list
type MonthlySlots = dict[MonthIndex, Slots]
type Unit = Literal["box", "entry"]  # what fills one slot of the list
type Measure = Literal["site", "entry"]  # what has to be on the list for a recall to count as caught
type Rule = Literal["S", "R1"]
type Results = dict[tuple[str, str], dict[int, "Caught"]]  # (list name, list kind) -> year -> what the list caught

PRODUCT_CODE_CLASSIFICATION = ROOT / "data" / "linking" / "product_code_classification.csv"
KINDS = ("dynamic", "constant")
OUTSIDE_UNIT = ["owner", "product_code"]  # the unit of the devices outside MAUDE
# sort order of rule R1: most own recalls in 36 months, then the most recent recall, then the report volume
R1_ORDER = (["hist36", "months_since_recall", "vol12"], [False, True, False])
FIRST_K = (100, 250, 500)
CURVE_SIZES = (500, 1000, 1500, 2000, 2500, 3000)
SEALED_YEAR = 2019
BOOTSTRAP_REPS = 4000
# names of the list variants in the results
ADOPTED = "c entries + outside"
ENTRIES_MAUDE = "entries, MAUDE only"
BOXES_PER_SITE = "a boxes, per site"
BOXES_PER_ENTRY = "b boxes, per entry"
R1_ENTRIES = "R1 entries"
# list variant -> its column in entry_list_events.parquet
EVENT_COLUMNS = {
    ADOPTED: "on_adopted",
    ENTRIES_MAUDE: "on_entries_maude",
    R1_ENTRIES: "on_r1",
    BOXES_PER_SITE: "on_boxes_site",
}
DEVICE_CLASS_NAME = {"1": "device class I", "2": "device class II", "3": "device class III"}
BREAKDOWNS = ("cls", "device class", "implant", "life", "specialty")
TOP_SPECIALTIES = 10


class Outside(NamedTuple):
    """The ranking of the devices outside MAUDE for one list year."""

    units: pd.DataFrame  # owner, product_code, p, ... in probability order
    best_rank: pd.Series  # recall event of the year -> rank of its best-ranked outside unit
    recalled: np.ndarray  # per unit in rank order: recalled in the year


class ListParts(NamedTuple):
    """One variant of the list of a year."""

    monthly: pd.DataFrame  # the rows of the twelve monthly lists (MAUDE part)
    n_outside: int  # outside slots
    outside_from_hist: int  # of them given by the history side
    caught_outside: set[str]  # recall events on a listed outside device
    january: pd.DataFrame  # the January list in probability order: BOX, entry, has_hist, p, outside, y


class Caught(NamedTuple):
    """What one list variant caught in one year, one value per recall event of the year."""

    event_ids: list[str]
    caught: np.ndarray  # 1.0 if the event is on the list in the month of initiation
    class_one: np.ndarray  # the event is a Class I recall
    reachable: np.ndarray  # a box (or entry) of the event has a row in the month of initiation
    history: np.ndarray  # reachable on the history side


class YearData:
    """The scores, recalls and outside devices of one list year, and the lists built from them."""

    def __init__(
        self,
        year: int,
        bench: Bench,
        scores: pd.DataFrame,
        history: pd.DataFrame,
        first_month: pd.DataFrame,
        box_owner: pd.DataFrame,
        recalls: pd.DataFrame,
        owner_recalls: pd.DataFrame,
        dynamic_sizes: pd.DataFrame,
    ) -> None:
        """Read the entries and the outside ranking of the year and join the scores with the recalls."""
        self.year = year
        self.T0: MonthIndex = year * 12
        first_day, next_year = mi_to_day(self.T0), mi_to_day(self.T0 + 12)
        self._entry_of_box = pd.read_parquet(BENCH_DIR / f"box_entries_{year}.parquet")[[*BOX, "entry"]]

        monthly = scores[(scores.cohort == year) & (scores["T"] >= self.T0 - 1)].merge(
            history, on=[*BOX, "T"], how="left"
        )
        self.monthly = self._with_entry(monthly)  # the scored boxes of the twelve lists
        self.monthly["list_mi"] = self.monthly["T"] + 1
        self.january = self.monthly[self.monthly["T"] == self.T0 - 1]
        year_recalls = bench.recall_boxes[
            (bench.recall_boxes.day_init >= first_day) & (bench.recall_boxes.day_init < next_year)
        ].copy()
        self.recall_boxes = self._with_entry(year_recalls)  # recall event x box of the year
        self.recall_boxes["init_mi"] = self.recall_boxes.day_init.map(day_to_mi)
        self.event_ids = sorted(
            set(recalls[(recalls.day_init >= first_day) & (recalls.day_init < next_year)].res_event_number)
        )
        self.recalled_entries = set(self.recall_boxes.entry)
        self.recalled_boxes = set(map(tuple, self.recall_boxes[BOX].to_numpy()))
        # reachable events, per entry and per site x product code; True = history side
        self.reach_entry = self._reachable(["entry"])
        self.reach_site = self._reachable(BOX)

        outside = (
            pd.read_parquet(BENCH_DIR / f"outside_listing_{year}.parquet")
            .sort_values("p", ascending=False)
            .reset_index(drop=True)
        )
        # an outside unit is dropped when a box with its owner and product code is in MAUDE on the list date
        in_maude_boxes = first_month[first_month.first_T <= self.T0 - 1].merge(box_owner, on=BOX)
        in_maude = set(map(tuple, in_maude_boxes[OUTSIDE_UNIT].to_numpy()))
        self.outside_kept = np.array([unit not in in_maude for unit in zip(outside.owner, outside.product_code)])
        year_owner_recalls = owner_recalls[(owner_recalls.day_init >= first_day) & (owner_recalls.day_init < next_year)]
        self.n_outside_units = len(outside)
        self.outside: dict[Unit, Outside] = {
            "box": self._outside(outside, year_owner_recalls),
            "entry": self._outside(outside[self.outside_kept].reset_index(drop=True), year_owner_recalls),
        }

        year_sizes = dynamic_sizes[dynamic_sizes.cohort == year].set_index("list_mi")
        list_months = range(self.T0, self.T0 + 12)
        self.slots: dict[str, MonthlySlots] = {
            "constant": {month: slot_split(self.january, MAIN_LIST_SIZE) for month in list_months},
            "dynamic": {
                month: (int(year_sizes.history[month]), int(year_sizes.no_history[month])) for month in list_months
            },
        }

    def _with_entry(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Add the list entry of each box; a box without a name table is its own entry."""
        frame = frame.merge(self._entry_of_box, on=BOX, how="left")
        frame["entry"] = frame.entry.fillna(frame.product_code + ":" + frame.firm_key)
        return frame

    def _reachable(self, unit: list[str]) -> pd.Series:
        """Recall event -> on the history side, for the events with a row of `unit` in the month of initiation."""
        rows = self.recall_boxes.merge(
            self.monthly[[*unit, "list_mi", "has_hist"]], left_on=[*unit, "init_mi"], right_on=[*unit, "list_mi"]
        )
        return rows.groupby("res_event_number").has_hist.any()

    @staticmethod
    def _outside(units: pd.DataFrame, year_owner_recalls: pd.DataFrame) -> Outside:
        """The outside units with the recalls of the year that fall on them."""
        ranks = np.arange(len(units)) + 1
        on_units = year_owner_recalls.merge(units[OUTSIDE_UNIT].assign(rank=ranks), on=OUTSIDE_UNIT)
        return Outside(
            units, on_units.groupby("res_event_number")["rank"].min(), np.isin(ranks, on_units["rank"].to_numpy())
        )

    def constant_slots(self, size: int) -> MonthlySlots:
        """The slots of a constant list of `size` for every month of the year."""
        return {month: slot_split(self.january, size) for month in range(self.T0, self.T0 + 12)}

    def build(self, slots: MonthlySlots, by: Unit, outside: bool, rule: Rule = "S") -> ListParts:
        """The monthly lists of the year, the outside slots, and the January list in probability order with y."""
        n_outside = from_hist = 0
        units, best_rank, recalled = self.outside[by]
        if outside:
            january_slots = slots[self.T0]
            n_outside, from_hist = outside_slots(fill(self.january, january_slots[0], january_slots[1], by), units)
        month_lists: list[pd.DataFrame] = []
        for list_month, month_rows in self.monthly.groupby("list_mi"):
            n_hist, n_nohist = slots[cast(MonthIndex, list_month)]
            if rule == "S":
                # the main list is shortened on the side that gave the outside slots
                month_lists.append(fill(month_rows, n_hist - from_hist, n_nohist - (n_outside - from_hist), by))
            else:
                month_lists.append(fill_r1(month_rows, n_hist + n_nohist, by))
        monthly = pd.concat(month_lists)
        january = monthly[monthly.list_mi == self.T0][[*BOX, "entry", "has_hist", "p"]].assign(outside=False)
        if by == "entry":
            january["y"] = january.entry.isin(self.recalled_entries)
        else:
            january["y"] = [box in self.recalled_boxes for box in zip(january.firm_key, january.product_code)]
        if n_outside:
            outside_rows = pd.DataFrame(
                {"p": units.p.to_numpy()[:n_outside], "has_hist": False, "outside": True, "y": recalled[:n_outside]}
            )
            january = pd.concat([january, outside_rows])
        if rule == "S":
            january = january.sort_values("p", ascending=False, kind="stable")
        caught_outside = set(best_rank[best_rank <= n_outside].index)
        return ListParts(monthly, n_outside, from_hist, caught_outside, january.reset_index(drop=True))

    def caught(self, monthly: pd.DataFrame, measure: Measure) -> set[str]:
        """Recall events with a box (measure "site") or an entry (measure "entry") on the list in the month of
        initiation."""
        unit = ["entry"] if measure == "entry" else BOX
        listed = monthly[[*unit, "list_mi"]].drop_duplicates()
        return set(
            self.recall_boxes.merge(listed, left_on=[*unit, "init_mi"], right_on=[*unit, "list_mi"]).res_event_number
        )

    def result(self, caught: set[str], reach: pd.Series, class_one: set[str]) -> Caught:
        """What a list caught, as one value per recall event of the year."""
        ids = self.event_ids
        return Caught(
            ids,
            np.array([event in caught for event in ids], float),
            np.array([event in class_one for event in ids]),
            np.array([event in reach.index for event in ids]),
            np.array([bool(reach.get(event, False)) for event in ids]),
        )


def percent(share: float) -> str:
    """A share as text with one decimal, such as 12.3%."""
    return f"{100 * share:.1f}%"


def fill(month_rows: pd.DataFrame, n_hist: int, n_nohist: int, by: Unit) -> pd.DataFrame:
    """The rows of one monthly list of S.

    by="box": the first boxes of each side; by="entry": one box per entry, history side first, a box whose entry is
    already listed is skipped.
    """
    month_rows = month_rows.sort_values("p", ascending=False, kind="stable")
    hist, nohist = month_rows[month_rows.has_hist], month_rows[~month_rows.has_hist]
    if by == "box":
        return pd.concat([hist.head(n_hist), nohist.head(n_nohist)])
    hist = hist.drop_duplicates("entry").head(n_hist)
    nohist = nohist[~nohist.entry.isin(set(hist.entry))].drop_duplicates("entry").head(n_nohist)
    return pd.concat([hist, nohist])


def fill_r1(month_rows: pd.DataFrame, size: int, by: Unit) -> pd.DataFrame:
    """The rule R1: most own recalls in the last 36 months, then the most recent recall, then the report volume."""
    month_rows = month_rows.sort_values(R1_ORDER[0], ascending=R1_ORDER[1], kind="stable")
    return (month_rows.drop_duplicates("entry") if by == "entry" else month_rows).head(size)


def outside_slots(listed: pd.DataFrame, units: pd.DataFrame) -> tuple[int, int]:
    """(outside slots, of them given by the history side): outside devices that beat the listed entry they replace.

    The riskiest outside device is set against the listed entry with the lowest probability, the next against the
    next, as long as the outside probability is higher.
    """
    weakest_first = listed.sort_values("p", kind="stable")
    beats = units.p.to_numpy()[: len(weakest_first)] > weakest_first.p.to_numpy()[: len(units)]
    n_outside = int(beats.cumprod().sum())
    return n_outside, int(weakest_first.has_hist.to_numpy()[:n_outside].sum())


def paired_difference(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> str:
    """Difference of the caught shares a - b in points with its 90% interval (paired Poisson bootstrap), as text."""
    weights = rng.poisson(1, (BOOTSTRAP_REPS, len(a)))
    low, high = np.percentile((weights @ a - weights @ b) / weights.sum(1), [5, 95])
    return f"{100 * (a.mean() - b.mean()):+.2f} ({100 * low:+.2f} .. {100 * high:+.2f})"


def first_k(january: pd.DataFrame) -> str:
    """Hit rate of the first K rows of a January list, for every K."""
    return ", ".join(f"{K}: {percent(january.y.head(K).mean())}" for K in FIRST_K)


def print_kind(
    data: YearData,
    kind: str,
    class_one: set[str],
    results: Results,
    adopted_months: list[pd.DataFrame],
    adopted_events: list[pd.DataFrame],
) -> None:
    """Print the lists of one kind (dynamic or constant) for a year and store what they caught."""
    year, ids = data.year, data.event_ids
    reach_entry, reach_site = data.reach_entry, data.reach_site
    slots = data.slots[kind]
    average_length = np.mean([sum(month_slots) for month_slots in slots.values()])
    hist_events, nohist_events = set(reach_entry[reach_entry].index), set(reach_entry[~reach_entry].index)

    def keep(name: str, caught: set[str], reach: pd.Series) -> None:
        results.setdefault((name, kind), {})[year] = data.result(caught, reach, class_one)

    # (c) the adopted list: entries, outside slots, measure per entry
    adopted = data.build(slots, "entry", True)
    caught_main = data.caught(adopted.monthly, "entry")
    adopted_months.append(adopted.monthly[[*BOX, "entry", "list_mi", "has_hist", "p"]].assign(cohort=year, kind=kind))
    caught_adopted = caught_main | adopted.caught_outside
    keep(ADOPTED, caught_adopted, reach_entry)
    january = adopted.january
    print(f" {kind} list, average length {average_length:,.0f}")
    print(
        f"   (c) ADOPTED, entries + {adopted.n_outside} outside slots "
        f"({adopted.outside_from_hist} from the history side): "
        f"{percent(len(caught_adopted) / len(ids))} of all recalls ({len(caught_adopted)}); "
        f"{percent(len(caught_main) / len(reach_entry))} of reachable "
        f"(history {percent(len(caught_main & hist_events) / len(hist_events))}, "
        f"no history {percent(len(caught_main & nohist_events) / len(nohist_events))}); "
        f"only through an outside device {len(adopted.caught_outside - caught_main)}"
    )
    first_k_adopted = ", ".join(
        f"{K}: {percent(january.y.head(K).mean())} "
        f"({int((~january.has_hist.head(K).astype(bool) & ~january.outside.head(K)).sum())} no-history, "
        f"{int(january.outside.head(K).sum())} outside)"
        for K in FIRST_K
    )
    outside_alone = (
        f"; outside devices alone {percent(january.y[january.outside].mean())} "
        f"(their probabilities expect {percent(january.p[january.outside].mean())})"
        if adopted.n_outside
        else ""
    )
    print(
        f"       January list: {len(january):,} entries, recalled within 12 months {percent(january.y.mean())}; first "
        + first_k_adopted
        + outside_alone
    )
    if kind == "dynamic":
        adopted_events.append(
            pd.DataFrame(
                {
                    "res_event_number": ids,
                    "on": [event in caught_adopted for event in ids],
                    "reach": [event in reach_entry.index for event in ids],
                }
            )
        )

    # the same without outside slots (section 77)
    maude_only = data.build(slots, "entry", False)
    caught_maude_only = data.caught(maude_only.monthly, "entry")
    keep(ENTRIES_MAUDE, caught_maude_only, reach_entry)
    print(
        f"       entries, MAUDE only: {percent(len(caught_maude_only) / len(ids))} of all ({len(caught_maude_only)}), "
        f"January list recalled {percent(maude_only.january.y.mean())}; first "
        + first_k(maude_only.january)
        + f"; expected by the probabilities {percent(maude_only.january.p.mean())}"
    )

    # (a), (b): the list by boxes with the outside slots of section 63
    by_boxes = data.build(slots, "box", True)
    caught_per_site = data.caught(by_boxes.monthly, "site") | by_boxes.caught_outside
    caught_per_entry = data.caught(by_boxes.monthly, "entry") | by_boxes.caught_outside
    keep(BOXES_PER_SITE, caught_per_site, reach_site)
    keep(BOXES_PER_ENTRY, caught_per_entry, reach_entry)
    boxes_maude_only = data.build(slots, "box", False).monthly
    january_boxes = by_boxes.january
    print(
        f"   (a) list by boxes + {by_boxes.n_outside} outside, measure per site x product code: "
        f"{percent(len(caught_per_site) / len(ids))} of all ({len(caught_per_site)}), "
        f"January list recalled {percent(january_boxes.y.mean())}; first "
        + ", ".join(f"{K}: {percent(january_boxes.y[~january_boxes.outside].head(K).mean())}" for K in FIRST_K)
        + f" (MAUDE boxes); MAUDE only {percent(len(data.caught(boxes_maude_only, 'site')) / len(ids))}"
    )
    print(
        f"   (b) the same list, measure per entry: {percent(len(caught_per_entry) / len(ids))} of all "
        f"({len(caught_per_entry)}); distinct entries on its January list "
        f"{january_boxes.entry.nunique() + by_boxes.n_outside:,} of {len(january_boxes):,}; "
        f"MAUDE only {percent(len(data.caught(boxes_maude_only, 'entry')) / len(ids))}"
    )

    # the rule R1 with one entry per pair, same length
    rule_list = data.build(slots, "entry", False, rule="R1")
    caught_rule = data.caught(rule_list.monthly, "entry")
    keep(R1_ENTRIES, caught_rule, reach_entry)
    print(
        f"   R1 with one entry per pair, same length: {percent(len(caught_rule) / len(ids))} of all "
        f"({len(caught_rule)}); no-history recalls {percent(len(caught_rule & nohist_events) / len(nohist_events))} "
        f"(adopted list {percent(len(caught_main & nohist_events) / len(nohist_events))}); first "
        + first_k(rule_list.january)
        + f"; whole list {percent(rule_list.january.y.mean())}"
    )


def print_size_curve(data: YearData) -> None:
    """The list size curve of the constant design, entries, MAUDE only."""
    print(
        " list size curve, constant design, entries, MAUDE only: "
        "size: of all / of reachable | January list recalled within 12 months"
    )
    line = []
    for size in CURVE_SIZES:
        parts = data.build(data.constant_slots(size), "entry", False)
        caught = data.caught(parts.monthly, "entry")
        line.append(
            f"{size}: {percent(len(caught) / len(data.event_ids))} / {percent(len(caught) / len(data.reach_entry))} | "
            f"{percent(parts.january.y.mean())}"
        )
    print("   " + "; ".join(line))


def print_pooled(results: Results, cohorts: tuple[int, ...]) -> None:
    """The pooled shares of all recalls and their paired differences, per group of years and list kind."""
    rng = np.random.default_rng(0)
    groups = [group for group in (DEV, (SEALED_YEAR,), YEARS) if all(year in cohorts for year in group)]
    for years in groups:
        print(f"\n== pooled {' + '.join(map(str, years))}: share of all recalls (paired bootstrap, 90% interval)")
        for kind in KINDS:
            caught = {
                name: np.concatenate([results[name, kind][year].caught for year in years])
                for name, result_kind in results
                if result_kind == kind
            }
            class_one = np.concatenate([results[ADOPTED, kind][year].class_one for year in years])
            adopted, maude_only, rule = caught[ADOPTED], caught[ENTRIES_MAUDE], caught[R1_ENTRIES]
            per_site, per_entry = caught[BOXES_PER_SITE], caught[BOXES_PER_ENTRY]
            # the differences are drawn in this order, which fixes the random numbers each of them gets
            freed_slots = paired_difference(adopted, per_entry, rng)
            print(
                f" {kind}: (a) per site {percent(per_site.mean())} -> (b) per entry {percent(per_entry.mean())} "
                f"-> (c) adopted {percent(adopted.mean())}; "
                f"counting effect (b - a) {100 * (per_entry.mean() - per_site.mean()):+.2f}, "
                f"freed slots (c - b) {freed_slots}"
            )
            outside_gain = paired_difference(adopted, maude_only, rng)
            adopted_minus_rule = paired_difference(adopted, rule, rng)
            maude_minus_rule = paired_difference(maude_only, rule, rng)
            print(
                f"      outside slots on the entry list: {outside_gain}; adopted - R1: {adopted_minus_rule}; "
                f"MAUDE-only entries - R1: {maude_minus_rule}"
            )
            no_history = np.concatenate(
                [
                    results[ENTRIES_MAUDE, kind][year].reachable & ~results[ENTRIES_MAUDE, kind][year].history
                    for year in years
                ]
            )
            no_history_difference = paired_difference(maude_only[no_history], rule[no_history], rng)
            print(
                f"      reachable no-history recalls {int(no_history.sum())}: "
                f"entries of S, MAUDE only {percent(maude_only[no_history].mean())}, "
                f"R1 {percent(rule[no_history].mean())}, S - R1 {no_history_difference}"
            )
            print(
                f"      Class I recalls {int(class_one.sum())}: "
                f"on the adopted list {percent(adopted[class_one].mean())}, "
                f"on (a) {percent(per_site[class_one].mean())}, R1 {percent(rule[class_one].mean())}"
            )


def write_events(results: Results, cohorts: tuple[int, ...]) -> None:
    """Write one row per recall and list kind: reachable per entry, side, and on which list."""
    tables = []
    for kind in KINDS:
        for year in cohorts:
            adopted = results[ADOPTED, kind][year]
            tables.append(
                pd.DataFrame(
                    {
                        "cohort": year,
                        "kind": kind,
                        "res_event_number": adopted.event_ids,
                        "reach": adopted.reachable,
                        "history": adopted.history,
                        **{
                            column: results[name, kind][year].caught.astype(bool)
                            for name, column in EVENT_COLUMNS.items()
                        },
                    }
                )
            )
    pd.concat(tables).to_parquet(BENCH_DIR / "entry_list_events.parquet", index=False)


def print_where_it_works(recalls: pd.DataFrame, adopted_events: list[pd.DataFrame], cohorts: tuple[int, ...]) -> None:
    """Recalls on the adopted dynamic list of the first two cohorts, by recall class and device group."""
    print(
        f"\n== where the adopted dynamic list works ({' + '.join(map(str, cohorts[:2]))}; "
        "recalls on the list, by the product codes a recall names)"
    )
    per_event = pd.concat(adopted_events[:2]).set_index("res_event_number")
    recall_codes = recalls[recalls.res_event_number.isin(per_event.index)][["res_event_number", "cls", "codes"]]
    recall_codes = (
        recall_codes.assign(product_code=recall_codes.codes.fillna("").str.split(";"))
        .explode("product_code")
        .merge(per_event, left_on="res_event_number", right_index=True)
    )
    classification = pd.read_csv(PRODUCT_CODE_CLASSIFICATION, dtype=str).drop_duplicates("product_code")
    code_flags = (
        pd.read_parquet(FEAT_CACHE_DIR / "code.parquet", columns=["product_code", "T", "k_implant", "k_life"])
        .sort_values("T")
        .drop_duplicates("product_code", keep="last")
    )
    recall_codes = recall_codes.merge(
        classification[["product_code", "device_class", "medical_specialty"]], on="product_code", how="left"
    ).merge(code_flags[["product_code", "k_implant", "k_life"]], on="product_code", how="left")
    recall_codes["device class"] = recall_codes.device_class.map(DEVICE_CLASS_NAME).fillna("unclassified")
    recall_codes["implant"] = np.where(recall_codes.k_implant.fillna(0) > 0, "implant", "not implant")
    recall_codes["life"] = np.where(recall_codes.k_life.fillna(0) > 0, "life-sustaining", "not life-sustaining")
    recall_codes["specialty"] = recall_codes.medical_specialty.fillna("?")
    print(
        f"all recalls {len(per_event)}: reachable {percent(per_event.reach.mean())}, "
        f"on the list {percent(per_event.on.mean())}"
    )
    top_specialties = recall_codes.groupby("specialty").res_event_number.nunique().nlargest(TOP_SPECIALTIES).index
    for breakdown in BREAKDOWNS:
        rows = []
        for group, group_recalls in recall_codes.groupby(breakdown):
            if breakdown == "specialty" and group not in top_specialties:
                continue
            events = group_recalls.groupby("res_event_number").agg(reach=("reach", "any"), on=("on", "any"))
            rows.append(
                {
                    breakdown: group,
                    "recalls": len(events),
                    "reachable %": 100 * events.reach.mean(),
                    "on the list, of all %": 100 * events.on.mean(),
                }
            )
        print("\n" + pd.DataFrame(rows).sort_values("recalls", ascending=False).round(1).to_string(index=False))


def main() -> None:
    """Build the lists of every cohort, print the report and write the two tables."""
    pd.set_option("display.width", 250)
    cohorts = DEV if "dev" in sys.argv[1:] else YEARS
    bench = Bench()
    scores = bench.scores(MODEL_S)
    history = bench.rows[[*BOX, "T", "hist36", "months_since_recall"]]
    # groupby(as_index=False) gives a table, which the type checker does not know
    first_months = cast(pd.DataFrame, bench.rows.groupby(BOX, as_index=False)["T"].min())
    first_month = first_months.rename(columns={"T": "first_T"})
    box_owner = pd.read_parquet(BENCH_DIR / "box_owner.parquet")[[*BOX, "owner"]]
    recalls = pd.read_parquet(PRED / "recalls.parquet")
    recalls["owner"] = reglist.recall_owner(recalls)
    # one row per recall, registered owner and product code the recall names
    owner_recalls = (
        recalls[recalls.owner.notna()]
        .assign(product_code=recalls.codes.astype(str).str.split(";"))
        .explode("product_code")
    )
    owner_recalls = owner_recalls[owner_recalls.product_code.str.len() == 3][
        ["res_event_number", *OUTSIDE_UNIT, "day_init"]
    ].drop_duplicates()
    class_one = set(recalls[recalls.cls == "Class I"].res_event_number)
    dynamic_sizes = pd.read_csv(BENCH_DIR / "size_rule_k2017_2018_2019.csv")

    results: Results = {}
    adopted_months: list[pd.DataFrame] = []  # the MAUDE part of the adopted list, every month
    adopted_events: list[pd.DataFrame] = []  # per year: every recall with on (adopted dynamic list) and reach
    for year in cohorts:
        data = YearData(year, bench, scores, history, first_month, box_owner, recalls, owner_recalls, dynamic_sizes)
        print(
            f"\n== {year}: recalls {len(data.event_ids)}; "
            f"reachable per entry {percent(len(data.reach_entry) / len(data.event_ids))}, "
            f"per site x product code {percent(len(data.reach_site) / len(data.event_ids))}; "
            f"outside units {data.n_outside_units:,}, "
            f"of them in MAUDE under the owner per box and dropped {int((~data.outside_kept).sum()):,}"
        )
        for kind in KINDS:
            print_kind(data, kind, class_one, results, adopted_months, adopted_events)
        print_size_curve(data)

    print_pooled(results, cohorts)
    write_events(results, cohorts)
    pd.concat(adopted_months).to_parquet(BENCH_DIR / "entry_list_months.parquet", index=False)
    print_where_it_works(recalls, adopted_events, cohorts)


if __name__ == "__main__":
    main()
