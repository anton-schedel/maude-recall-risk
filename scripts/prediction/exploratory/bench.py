"""The recall list and its evaluation bench (baselines sections 43, 45 and 47).

Design of the list
  - Model unit: device box = company key x product code, one row per month T (loader `wl_features.py`). The list
    ENTRY is owner x product code since 2026-12-14 (`owners.py`, `94_entry_list.py`, baselines section 78): the
    coverage and hit rates of this module count boxes and are the second reading.
  - Two side models, trained every January on device-months whose 12-month label is known on that day:
    "history" (a recall of the box public in the last 36 months) and "no history".
  - Every month both sides are re-ranked. The 2,000 slots are split between the sides by the number of recalled devices
    each side model expects on the January list (sum of its probabilities).
  - This module builds and scores the CONSTANT list of 2,000. The main design is the dynamic list, whose length
    follows the recall volume (`89_size_rule.py`, baselines sections 52 to 55); the constant list runs alongside.
  - The list is shown in ONE order, by the probability of a recall within 12 months (adopted 2026-12-03).
  - Model: LightGBM, mean of 3 seeds. `PARAMS_S` is the adopted setting, `PARAMS_OLD` the earlier one (kept as the
    comparison "reference").

Evaluation
  - Coverage: share of the recall events of a cohort year whose box is on the list of the month the recall is initiated
    ("reachable" events: the box has a row in that month).
  - Hit rate: share of the first K devices of the January list that are recalled within 12 months, in probability order
    ("first K") and, for comparison with older notes, filled proportionally from the two sides ("top K").
  - A variant is compared with a reference on the same events and devices (paired Poisson bootstrap, 90% interval).
  - Cohorts 2017 and 2018 are for development. Cohort 2019 is sealed: `compare` shows it only with `confirm=True`.
    The rule for opening it is in baselines section 43.

Usage
  .venv/bin/python -W ignore scripts/prediction/exploratory/bench.py            # fit S and the old reference, compare
  from bench import Bench, PARAMS_S; B = Bench(); B.run("my_variant", params=PARAMS_S, extra=frame, keys=[...])
"""

import ctypes
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

# LightGBM needs OpenMP; torch ships one, so no system install is needed. It must be loaded before lightgbm is imported.
ctypes.CDLL(
    str(
        next(
            (Path(__file__).resolve().parents[3] / ".venv" / "lib").glob(
                "python3*/site-packages/torch/lib/libomp.dylib"
            )
        )
    ),
    mode=ctypes.RTLD_GLOBAL,
)
import lightgbm as lgb  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pred_rules import BENCH_DIR, PRED, MonthIndex, day_to_mi, mi_to_day  # noqa: E402
from wl_features import BOX, TRAIN_START, known_label, load  # noqa: E402

type Params = dict[str, Any]  # LightGBM settings
# label(training rows, recall links, T0) -> 0/1 per row; weight(training rows, labels, T0) -> weight per row
type LabelFunction = Callable[[pd.DataFrame, pd.DataFrame, MonthIndex], Any]
type WeightFunction = Callable[[pd.DataFrame, Any, MonthIndex], Any]
type CohortParts = dict[int, tuple[pd.DataFrame, pd.DataFrame]]  # cohort year -> (events, january), see Bench.parts


HORIZON_DAYS = 365
SEEDS = (0, 1, 2)
YEARS = (2017, 2018, 2019)  # cohort = lists of that calendar year
DEV = (2017, 2018)  # development cohorts; 2019 is sealed
MAIN_LIST_SIZE = 2000  # the constant list
LIST_SIZES = (2000, 1000)  # coverage is reported for these list sizes
FIRST_K = (100, 250, 500, 2000)  # hit rates are reported for these positions of the list of 2,000
SIDE_HIT_RATE_K = (250, 500)  # positions for which the hit rate is also reported per side

PARAMS_OLD: Params = {
    "n_estimators": 600,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.6,
    "reg_lambda": 1.0,
    "verbose": -1,
}
PARAMS_S: Params = {**PARAMS_OLD, "num_leaves": 7, "min_child_samples": 300, "n_estimators": 300}
MODEL_S, REFERENCE = "S", "reference"  # names of the two stored score files


class Bench:
    """The feature table, the recall links and the stored scores of the list, with its training and evaluation."""

    def __init__(self, feats: bool = True) -> None:
        """feats=False skips loading the feature table (enough for `parts` and `compare` on stored scores)."""
        BENCH_DIR.mkdir(parents=True, exist_ok=True)
        if feats:
            # rows: one row per box and month T; families: feature family -> its columns
            self.rows, base_columns, self.families = load()
            self.feature_columns = base_columns + [column for columns in self.families.values() for column in columns]
            self.rows["has_hist"] = self.rows.hist36 > 0
        recalls = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
        # recall_boxes: one row per recall event and box, with the day of initiation and the public day
        self.recall_boxes = (
            pd.read_parquet(PRED / "recall_boxes.parquet")
            .merge(recalls, on="res_event_number")
            .drop_duplicates(["res_event_number", *BOX])
        )

    def run(
        self,
        name: str,
        params: Params | None = None,
        extra: pd.DataFrame | list[tuple[pd.DataFrame, list[str]]] | None = None,
        keys: list[str] | None = None,
        drop: Sequence[str] = (),
        fill: float | dict[str, float] = 0,
        seeds: Sequence[int] = SEEDS,
        label: LabelFunction | None = None,
        weight: WeightFunction | None = None,
        force: bool = False,
    ) -> Path:
        """Fit the two side models for every cohort and store the monthly scores as scores_<name>.parquet.

        Args:
            name: name of the variant.
            params: LightGBM settings (default PARAMS_OLD).
            extra: frame with new feature columns, merged on `keys` (subset of firm_key, product_code, T); or a list
                of (frame, keys) pairs. Missing values become `fill` (a number or a dict per column).
            keys: the merge columns of a single `extra` frame.
            drop: feature columns to leave out.
            fill: value for missing `extra` features.
            seeds: one model per seed, their probabilities are averaged.
            label: label(training rows, recall links, T0) -> 0/1 array, instead of the 12-month label known at T0.
            weight: weight(training rows, labels, T0) -> row weights.
            force: fit again even if the score file exists.

        Returns:
            Path of the score file.
        """
        path = BENCH_DIR / f"scores_{name}.parquet"
        if path.exists() and not force:
            return path
        params = PARAMS_OLD if params is None else params
        rows, columns = self.rows, [column for column in self.feature_columns if column not in drop]
        extra_frames = [] if extra is None else (extra if isinstance(extra, list) else [(extra, cast(list[str], keys))])
        for frame, on in extra_frames:
            new_columns = [column for column in frame.columns if column not in on]
            rows = rows.merge(frame, on=on, how="left")
            for column in new_columns:
                rows[column] = rows[column].fillna(fill[column] if isinstance(fill, dict) else fill)
            columns = columns + new_columns

        cohort_scores: list[pd.DataFrame] = []
        for year in YEARS:
            T0 = year * 12  # month index of January of the cohort year
            train = rows[(rows["T"] >= TRAIN_START) & (rows["T"] + 13 <= T0)]  # rows whose 12-month window has closed
            if label is None:
                labels = known_label(train, self.recall_boxes, T0, HORIZON_DAYS)
            else:
                labels = label(train, self.recall_boxes, T0)
            weights = None if weight is None else weight(train, labels, T0)
            scored = rows[(rows["T"] >= T0 - 1) & (rows["T"] <= T0 + 10)]  # row T is the list of the first day of T + 1
            probability = np.zeros(len(scored))
            for has_history in (True, False):
                in_train = train.has_hist.to_numpy() == has_history
                in_scored = scored.has_hist.to_numpy() == has_history
                for seed in seeds:
                    model = make_model(seed, params).fit(
                        train.loc[in_train, columns],
                        labels[in_train],
                        sample_weight=None if weights is None else weights[in_train],
                    )
                    probability[in_scored] += np.asarray(model.predict_proba(scored.loc[in_scored, columns]))[
                        :, 1
                    ] / len(seeds)
            cohort_scores.append(scored[[*BOX, "T", "has_hist", "vol12"]].assign(p=probability, cohort=year))
            print(f"  [{name}] {year} scored ({len(columns)} features)", flush=True)
        pd.concat(cohort_scores).to_parquet(path, index=False)
        return path

    def scores(self, name: str) -> pd.DataFrame:
        """The stored monthly scores of a variant: firm_key, product_code, T, has_hist, vol12, p, cohort."""
        return pd.read_parquet(BENCH_DIR / f"scores_{name}.parquet")

    def parts(self, name: str) -> CohortParts:
        """Per cohort: (events, january).

        events   one row per reachable recall event of the year: hh (a history box), c<size> (on the list of that size
                 in the month of initiation)
        january  one row per device of the January list: y (recalled within 12 months), k<K> (among the top K when the
                 list of 2,000 is filled proportionally from the sides), q<K> (among the first K in probability order)

        A score file may carry a column `s` (ranking score) next to `p`; then `s` ranks and `p` sets the slot split.
        """
        parts: CohortParts = {}
        for cohort_year, cohort in self.scores(name).groupby("cohort"):
            year = cast(int, cohort_year)  # groupby does not tell the type checker what its keys are
            T0 = year * 12
            monthly = cohort[cohort["T"] >= T0 - 1].assign(list_mi=cohort["T"] + 1)
            if "s" not in monthly.columns:
                monthly["s"] = monthly.p
            monthly["r"] = monthly.groupby(["T", "has_hist"]).s.rank(
                ascending=False, method="first"
            )  # rank on its side
            january = monthly[monthly["T"] == T0 - 1]
            year_recalls = self.recall_boxes[
                (self.recall_boxes.day_init >= mi_to_day(T0)) & (self.recall_boxes.day_init < mi_to_day(T0 + 12))
            ].copy()
            year_recalls["init_mi"] = year_recalls.day_init.map(day_to_mi)
            parts[year] = (_events_table(year_recalls, monthly, january), _january_table(year_recalls, january))
        return parts

    def compare(self, name: str, ref: str = REFERENCE, confirm: bool = False, reps: int = 1000) -> pd.DataFrame:
        """Table of metrics for `name` and `ref` with the paired difference and its 90% bootstrap interval."""
        variant, reference = self.parts(name), self.parts(ref)
        rng = np.random.default_rng(0)
        groups: dict[str, tuple[int, ...]] = {"dev 2017+2018": DEV}
        if confirm:
            groups.update({"2019": (2019,), "all three": YEARS})
        rows = []
        for group, years in groups.items():
            events_a = pd.concat([variant[year][0] for year in years])
            events_b = pd.concat([reference[year][0] for year in years])
            january_a = pd.concat([variant[year][1] for year in years])
            january_b = pd.concat([reference[year][1] for year in years])
            assert (events_a.index == events_b.index).all()
            assert (january_a[BOX].to_numpy() == january_b[BOX].to_numpy()).all()
            # Poisson bootstrap: one weight per replicate and event, and one per replicate and device
            event_weights = rng.poisson(1, (reps, len(events_a)))
            device_weights = rng.poisson(1, (reps, len(january_a)))

            def add(metric: str, difference: tuple[float, float, np.ndarray], group: str = group) -> None:
                rows.append(_comparison_row(group, metric, name, ref, *difference))

            every_event = np.ones(len(events_a), bool)
            with_history = events_a.hh.to_numpy()
            for size in LIST_SIZES:
                for side_name, side in (("all", every_event), ("hist", with_history), ("nohist", ~with_history)):
                    add(
                        f"coverage N={size} {side_name}",
                        _coverage_difference(events_a, events_b, f"c{size}", side, event_weights),
                    )
            every_device = np.ones(len(january_a), bool)
            device_history = january_a.has_hist.to_numpy()
            for K in FIRST_K:
                add(
                    f"hit rate top {K}",
                    _hit_rate_difference(january_a, january_b, f"k{K}", every_device, device_weights),
                )
            for K in FIRST_K:
                add(
                    f"hit rate first {K} by probability",
                    _hit_rate_difference(january_a, january_b, f"q{K}", every_device, device_weights),
                )
            for K in SIDE_HIT_RATE_K:
                add(
                    f"hit rate top {K} hist",
                    _hit_rate_difference(january_a, january_b, f"k{K}", device_history, device_weights),
                )
                add(
                    f"hit rate top {K} nohist",
                    _hit_rate_difference(january_a, january_b, f"k{K}", ~device_history, device_weights),
                )
        table = pd.DataFrame(rows)
        table.to_csv(BENCH_DIR / f"compare_{name}{'_confirm' if confirm else ''}.csv", index=False)
        return table


def make_model(seed: int, params: Params) -> lgb.LGBMClassifier:
    """A LightGBM classifier with the given settings and seed."""
    return lgb.LGBMClassifier(**{**params, "random_state": seed})


def slot_split(january: pd.DataFrame, size: int) -> tuple[int, int]:
    """(history slots, no-history slots) of a list of `size`: shares follow the recalls each side model expects."""
    expected_hist = january.p[january.has_hist].sum()
    expected_nohist = january.p[~january.has_hist].sum()
    n_nohist = round(size * expected_nohist / (expected_hist + expected_nohist))
    n_hist = min(size - n_nohist, int(january.has_hist.sum()))
    return n_hist, n_nohist


def _events_table(year_recalls: pd.DataFrame, monthly: pd.DataFrame, january: pd.DataFrame) -> pd.DataFrame:
    """One row per reachable recall event of the year: hh, c<size> (see Bench.parts)."""
    # an event is reachable if one of its boxes has a row on the list of the month of initiation
    reached = year_recalls.merge(
        monthly[[*BOX, "list_mi", "has_hist", "r"]], left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"]
    )
    events = reached.groupby("res_event_number").agg(hh=("has_hist", "any")).sort_index()
    for size in LIST_SIZES:
        n_hist, n_nohist = slot_split(january, size)
        reached["on"] = reached.r <= np.where(reached.has_hist, n_hist, n_nohist)
        events[f"c{size}"] = reached.groupby("res_event_number").on.any().sort_index().to_numpy()
    return events


def _january_table(year_recalls: pd.DataFrame, january: pd.DataFrame) -> pd.DataFrame:
    """One row per device of the January list: y, k<K>, q<K> (see Bench.parts)."""
    recalled = year_recalls[BOX].drop_duplicates().assign(y=True)
    devices = january.merge(recalled, on=BOX, how="left").sort_values(BOX).reset_index(drop=True)
    devices["y"] = devices.y.fillna(False).astype(bool)
    n_hist, n_nohist = slot_split(january, MAIN_LIST_SIZE)
    on_list = devices.r <= np.where(devices.has_hist, n_hist, n_nohist)
    devices["rq"] = devices.p.where(on_list).rank(ascending=False, method="first")  # position in probability order
    for K in FIRST_K:
        k_hist = round(K * n_hist / MAIN_LIST_SIZE)
        devices[f"k{K}"] = devices.r <= np.where(devices.has_hist, k_hist, K - k_hist)
        devices[f"q{K}"] = devices.rq <= K
    columns = [*BOX, "has_hist", "p", "y", *[f"k{K}" for K in FIRST_K], *[f"q{K}" for K in FIRST_K]]
    return devices[columns]


def _coverage_difference(
    events_a: pd.DataFrame, events_b: pd.DataFrame, column: str, side: np.ndarray, weights: np.ndarray
) -> tuple[float, float, np.ndarray]:
    """Coverage of the events of `side` in a and in b, and the bootstrap replicates of the difference a - b."""
    covered_a, covered_b = events_a[column].to_numpy() & side, events_b[column].to_numpy() & side
    return (
        covered_a.sum() / side.sum(),
        covered_b.sum() / side.sum(),
        (weights @ covered_a - weights @ covered_b) / (weights @ side),
    )


def _hit_rate_difference(
    january_a: pd.DataFrame, january_b: pd.DataFrame, column: str, side: np.ndarray, weights: np.ndarray
) -> tuple[float, float, np.ndarray]:
    """Hit rate among the listed devices of `side` in a and in b, and the bootstrap replicates of the difference."""
    listed_a, listed_b = january_a[column].to_numpy() & side, january_b[column].to_numpy() & side
    hits_a, hits_b = january_a.y.to_numpy() & listed_a, january_b.y.to_numpy() & listed_b
    return (
        hits_a.sum() / listed_a.sum(),
        hits_b.sum() / listed_b.sum(),
        (weights @ hits_a) / np.maximum(weights @ listed_a, 1) - (weights @ hits_b) / np.maximum(weights @ listed_b, 1),
    )


def _comparison_row(
    cohorts: str, metric: str, name: str, ref: str, value: float, ref_value: float, replicates: np.ndarray
) -> dict[str, object]:
    """One row of the comparison table: both values in percent, the difference and its 90% interval."""
    low, high = np.percentile(replicates, [5, 95])
    return {
        "cohorts": cohorts,
        "metric": metric,
        ref: round(100 * ref_value, 1),
        name: round(100 * value, 1),
        "diff_pp": round(100 * (value - ref_value), 2),
        "ci90": f"{100 * low:+.2f} .. {100 * high:+.2f}",
        "sig": "+" if low > 0 else ("-" if high < 0 else ""),
    }


def main() -> None:
    """Fit the reference and model S, and print their comparison (with `confirm`: including the sealed cohort)."""
    pd.set_option("display.width", 250)
    bench = Bench()
    bench.run(REFERENCE)
    bench.run(MODEL_S, params=PARAMS_S)
    print(bench.compare(MODEL_S, confirm="confirm" in sys.argv[1:]).to_string(index=False))


if __name__ == "__main__":
    main()
