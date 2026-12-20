"""Devices outside MAUDE: can any of the recalls the main list cannot reach be predicted? (baselines section 48)

A second, separate list. Unit: owner x product code from FDA's registration and listing data (`reglist.py`) that has
no MAUDE row on the list date (January 1). Outcome: a recall event initiated in the 12 months after the list date that
the main list cannot reach (no box of the event has a MAUDE row in the month of initiation). Rankings: a model with
the settings of S on the recall record of the owner, the unit and the product code, the clearances of the unit and the
owner, and the owner's MAUDE record on its other devices (added in section 61); two plain rules; random.

Result: a second list of 2,000 adds about 5 to 6 of 100 recalls (hit rate 2.2-3.1%), a list of 500 about 3.
Cohorts 2017 and 2018; 2019 only with the argument "confirm".
Limits: 2026 snapshot of the listing; the recall is tied to its owner through FEI or exact name.

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/86_outside_listing.py [confirm]
"""

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import reglist  # noqa: E402
from bench import MODEL_S, PARAMS_S, Bench, make_model  # noqa: E402
from pred_rules import BENCH_DIR, FEAT_CACHE_DIR, PRED, Day, mi_to_day, ymd_to_day  # noqa: E402
from wl_features import BOX  # noqa: E402

UNIT = ["owner", "product_code"]  # the unit of the second list
DEVELOPMENT_YEARS = (2017, 2018)
ALL_YEARS = (2017, 2018, 2019)  # 2019 only with the argument `confirm`
FIRST_TRAINING_YEAR = 2014
SEEDS = (0, 1, 2)
HORIZON_DAYS = 365
DAYS_PER_MONTH = 30.4
NEVER = 999  # value of a "months since" feature when the thing never happened
OWNER_RECALL_WINDOWS = (12, 36, 60)  # months, columns o_n12, o_n36, o_n60
LIST_SIZES = (250, 500, 1000, 2000, 5000)
RANDOM_DRAWS = 20
SELF_OWNER_PREFIX = "self:"
CLEARANCES = PRED / "exploratory" / "clearances.parquet"


class Inputs(NamedTuple):
    """The tables every list year is built from."""

    recalls: pd.DataFrame  # recalls.parquet with the registered owner of each recall
    unit_recalls: pd.DataFrame  # res_event_number, owner, product_code, day_init, day_public
    listings: pd.DataFrame  # owner, product_code, cday (first listing day), n_sites, contract
    first_maude_month: pd.Series  # (owner, product_code) -> first month with a MAUDE row
    code_features: pd.DataFrame  # feature family "code": one row per product code and month T
    clearances: pd.DataFrame  # owner, product_code, day of each clearance (section 61)
    owner_boxes: pd.DataFrame  # the owner's boxes in MAUDE per month: owner, T, vol12, death12, injury12, hist36
    reachable: dict[int, set[str]]  # year -> recall events the main list can reach


def load_inputs(bench: Bench) -> Inputs:
    """Read the listing, the recalls with their owner, and the owners' record in MAUDE."""
    recalls = pd.read_parquet(PRED / "recalls.parquet")
    recalls["owner"] = reglist.recall_owner(recalls)
    unit_recalls = (
        recalls[recalls.owner.notna()]
        .assign(product_code=recalls.codes.astype(str).str.split(";"))
        .explode("product_code")
    )
    unit_recalls = unit_recalls[unit_recalls.product_code.str.len() == 3][
        ["res_event_number", *UNIT, "day_init", "day_public"]
    ].drop_duplicates(["res_event_number", *UNIT])

    listings = reglist.products()
    listings["cday"] = listings.created.map(
        {
            created: (ymd_to_day(created.replace("-", "")) if created else np.nan)
            for created in listings.created.unique()
        }
    )
    listings = (
        listings.groupby(UNIT)
        .agg(
            cday=("cday", "min"),
            n_sites=("fei", "nunique"),
            contract=("etype", lambda types: int(types.str.contains("Contract|Another Party").any())),
        )
        .reset_index()
    )
    key_owner = reglist.key_owner()
    key_owner = key_owner[~key_owner.g.str.startswith(SELF_OWNER_PREFIX)]
    # owner x code: first month in MAUDE
    first_maude_month = (
        bench.rows.groupby(BOX)["T"]
        .min()
        .reset_index()
        .merge(key_owner, on="firm_key")
        .groupby(["g", "product_code"])["T"]
        .min()
    )
    parts = bench.parts(MODEL_S)
    # section 61: clearances linked to owners through the site keys, and the owner's devices in MAUDE
    clearances = (
        pd.read_parquet(CLEARANCES)[["firm_key", "product_code", "day"]]
        .merge(key_owner, on="firm_key")
        .rename(columns={"g": "owner"})
    )
    owner_boxes = (
        bench.rows[["firm_key", "product_code", "T", "vol12", "death12", "injury12", "hist36"]]
        .merge(key_owner, on="firm_key")
        .rename(columns={"g": "owner"})
    )
    return Inputs(
        recalls=recalls,
        unit_recalls=unit_recalls,
        listings=listings,
        first_maude_month=first_maude_month,
        code_features=pd.read_parquet(FEAT_CACHE_DIR / "code.parquet"),
        clearances=clearances,
        owner_boxes=owner_boxes,
        reachable={year: set(parts[year][0].index) for year in ALL_YEARS},
    )


def units(inputs: Inputs, year: int) -> tuple[pd.DataFrame, Day]:
    """The units of the list of 1 January of `year` with their features, and that list day.

    A unit is a listed owner x product code without a MAUDE row before the list date. Features: age of the listing,
    the recall record of the unit (u_), of the owner (o_) and of the product code (family code), clearances of the unit
    (c_) and the owner (oc_), and the owner's MAUDE record on its other devices (om_).
    """
    T0, list_day = year * 12, mi_to_day(year * 12)
    in_maude = set(inputs.first_maude_month[inputs.first_maude_month <= T0 - 1].index)
    table = inputs.listings[inputs.listings.cday < list_day].copy()
    table = table[[unit not in in_maude for unit in zip(table.owner, table.product_code)]].reset_index(drop=True)
    table["l_age"] = (list_day - table.cday) / DAYS_PER_MONTH

    # recalls public before the list date, with their age in months
    known = inputs.unit_recalls[inputs.unit_recalls.day_public < list_day].assign(
        age=lambda frame: (list_day - frame.day_public) / DAYS_PER_MONTH
    )
    unit_record = known.groupby(UNIT).agg(u_n_ever=("age", "size"), u_m_since=("age", "min")).reset_index()
    table = table.merge(unit_record, on=UNIT, how="left")
    owner_record = (
        known.groupby("owner")
        .agg(
            o_n_ever=("res_event_number", "nunique"),
            o_m_since=("age", "min"),
            o_codes_recalled=("product_code", "nunique"),
        )
        .reset_index()
    )
    for window in OWNER_RECALL_WINDOWS:
        in_window = known[known.age <= window].groupby("owner").res_event_number.nunique().rename(f"o_n{window}")
        owner_record = owner_record.merge(in_window.reset_index(), on="owner", how="left")
    table = table.merge(owner_record, on="owner", how="left")
    table["o_listed"] = table.groupby("owner").product_code.transform("size")
    maude_boxes = (
        pd.Series([owner for owner, _ in in_maude])
        .value_counts()
        .rename("o_maude_boxes")
        .rename_axis("owner")
        .reset_index()
    )
    table = table.merge(maude_boxes, on="owner", how="left")
    code = inputs.code_features
    code_month = min(max(T0 - 1, code["T"].min()), code["T"].max())
    table = table.merge(code[code["T"] == code_month].drop(columns="T"), on="product_code", how="left")
    for column in table.columns:
        if column not in UNIT:
            table[column] = table[column].fillna(NEVER if "m_since" in column else 0)
    table["o_recall_share"] = table.o_n36 / (table.o_listed + 1)

    cleared = inputs.clearances[inputs.clearances.day < list_day].assign(
        age=lambda frame: (list_day - frame.day) / DAYS_PER_MONTH
    )
    table = table.merge(cleared.groupby(UNIT).agg(c_m_since=("age", "min")).reset_index(), on=UNIT, how="left")
    table = table.merge(
        cleared[cleared.age <= 60].groupby(UNIT).size().rename("c_n60").reset_index(), on=UNIT, how="left"
    )
    table = table.merge(
        cleared[cleared.age <= 24].groupby("owner").size().rename("oc_n24").reset_index(), on="owner", how="left"
    )
    owner_boxes = inputs.owner_boxes[inputs.owner_boxes["T"] == T0 - 1].assign(
        harm=lambda frame: frame.death12 + frame.injury12, hist=lambda frame: (frame.hist36 > 0).astype(int)
    )
    owner_maude = (
        owner_boxes.groupby("owner")
        .agg(om_vol12=("vol12", "sum"), om_harm12=("harm", "sum"), om_boxes_hist=("hist", "sum"))
        .reset_index()
    )
    table = table.merge(owner_maude, on="owner", how="left")
    table["c_m_since"] = table.c_m_since.fillna(NEVER)
    for column in ("c_n60", "oc_n24", "om_vol12", "om_harm12", "om_boxes_hist"):
        table[column] = table[column].fillna(0)
    return table.drop(columns=["cday"]), list_day


def label(inputs: Inputs, table: pd.DataFrame, list_day: Day, known_by: Day | None = None) -> np.ndarray:
    """1 for a unit with a recall initiated within 12 months of the list day, else 0.

    With `known_by`, only recalls public before that day count (the label as it was known then).
    """
    recalled = inputs.unit_recalls[
        (inputs.unit_recalls.day_init >= list_day) & (inputs.unit_recalls.day_init < list_day + HORIZON_DAYS)
    ]
    if known_by is not None:
        recalled = recalled[recalled.day_public < known_by]
    return table[UNIT].merge(recalled[UNIT].drop_duplicates().assign(y=1), on=UNIT, how="left").y.fillna(0).to_numpy()


def print_rankings(
    table: pd.DataFrame, probability: np.ndarray, unit_events: pd.DataFrame, n_unreachable: int, n_events: int
) -> None:
    """Print what the model, two rules and a random list of each size catch of the unreachable recalls."""
    rng = np.random.default_rng(0)
    recalled = table.y_new.to_numpy()
    rankings: dict[str, np.ndarray | None] = {
        "model": probability,
        "rule: owner recalls 36 m, then code recall rate": table.o_n36.to_numpy()
        + 1e-3 * table.k_code_recall_per_firm.rank(pct=True).to_numpy(),
        "rule: unit recalled before, most recent first": -table.u_m_since.to_numpy(),
        "random (mean of 20)": None,
    }
    for name, score in rankings.items():
        cells = []
        for size in LIST_SIZES:
            if score is None:
                draws = [rng.permutation(len(table))[:size] for _ in range(RANDOM_DRAWS)]
                n_caught = np.mean(
                    [unit_events[unit_events._u.isin(draw)].res_event_number.nunique() for draw in draws]
                )
                hit_rate = np.mean([recalled[draw].mean() for draw in draws])
            else:
                top = np.argsort(-score)[:size]
                n_caught = unit_events[unit_events._u.isin(top)].res_event_number.nunique()
                hit_rate = recalled[top].mean()
            cells.append(
                f"{size}: {n_caught:.0f} = {n_caught / n_unreachable:.1%} of unreachable, "
                f"+{100 * n_caught / n_events:.1f}/100, hit {hit_rate:.2%}"
            )
        print(f"   {name:48s} " + " | ".join(cells))


def run_year(inputs: Inputs, year: int, print_gain: bool) -> None:
    """Train on the earlier list years, rank the units of `year`, print the report and write the ranking."""
    table, list_day = units(inputs, year)
    features = [column for column in table.columns if column not in UNIT]
    training_years: list[pd.DataFrame] = []
    for training_year in range(FIRST_TRAINING_YEAR, year):
        training_table, training_day = units(inputs, training_year)
        training_years.append(training_table.assign(y=label(inputs, training_table, training_day, known_by=list_day)))
    training = pd.concat(training_years)
    probability = np.mean(
        [
            np.asarray(make_model(seed, PARAMS_S).fit(training[features], training.y).predict_proba(table[features]))[
                :, 1
            ]
            for seed in SEEDS
        ],
        axis=0,
    )

    recalls, unit_recalls = inputs.recalls, inputs.unit_recalls
    events = set(
        recalls[(recalls.day_init >= list_day) & (recalls.day_init < list_day + HORIZON_DAYS)].res_event_number
    )
    unreachable = events - inputs.reachable[year]
    unit_events = unit_recalls[
        (unit_recalls.day_init >= list_day)
        & (unit_recalls.day_init < list_day + HORIZON_DAYS)
        & unit_recalls.res_event_number.isin(unreachable)
    ].merge(table[UNIT].assign(_u=np.arange(len(table))), on=UNIT)
    table["y_new"] = np.isin(np.arange(len(table)), unit_events._u.to_numpy())
    owner_known = recalls[recalls.res_event_number.isin(unreachable)].owner.notna().mean()
    print(
        f"\n== January {year}: listed units outside MAUDE {len(table):,} of {table.owner.nunique():,} owners; "
        f"training rows {len(training):,} (positive {training.y.mean():.3%})"
    )
    print(
        f"   recalls of the year {len(events)}, unreachable {len(unreachable)}; "
        f"owner known for {owner_known:.1%} of them; on a listed unit {unit_events.res_event_number.nunique()} "
        f"({unit_events.res_event_number.nunique() / len(unreachable):.1%}); "
        f"base rate of the units {table.y_new.mean():.3%}"
    )
    print_rankings(table, probability, unit_events, len(unreachable), len(events))
    if print_gain:
        model = make_model(0, PARAMS_S).fit(training[features], training.y)
        gain = pd.Series(model.booster_.feature_importance("gain"), index=features)
        print("   model gain share:", (gain / gain.sum()).sort_values(ascending=False).head(8).round(3).to_dict())
    table.assign(p=probability, cohort=year).to_parquet(BENCH_DIR / f"outside_listing_{year}.parquet", index=False)


def main() -> None:
    """Rank the units outside MAUDE for every list year."""
    years = ALL_YEARS if len(sys.argv) > 1 and sys.argv[1] == "confirm" else DEVELOPMENT_YEARS
    inputs = load_inputs(Bench())
    for year in years:
        run_year(inputs, year, print_gain=year == years[0])


if __name__ == "__main__":
    main()
