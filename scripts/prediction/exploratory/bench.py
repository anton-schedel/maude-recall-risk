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
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
# LightGBM needs OpenMP; torch ships one, so no system install is needed
ctypes.CDLL(glob.glob(ROOT + "/.venv/lib/python3*/site-packages/torch/lib/libomp.dylib")[0], mode=ctypes.RTLD_GLOBAL)
import lightgbm as lgb  # noqa: E402

sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402
from wl_features import BOX, TRAIN_START, known_label, load  # noqa: E402

OUT = ROOT + "/data/prediction/exploratory/bench/"
HORIZON_DAYS = 365
SEEDS = (0, 1, 2)
YEARS = (2017, 2018, 2019)       # cohort = lists of that calendar year
DEV = (2017, 2018)               # development cohorts; 2019 is sealed
LIST_SIZES = (2000, 1000)        # coverage is reported for these list sizes
FIRST_K = (100, 250, 500, 2000)  # hit rates are reported for these positions of the list of 2,000

PARAMS_OLD = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1)
PARAMS_S = {**PARAMS_OLD, "num_leaves": 7, "min_child_samples": 300, "n_estimators": 300}
S, REFERENCE = "S", "reference"  # names of the two stored score files


def make_model(seed, params):
    return lgb.LGBMClassifier(**{**params, "random_state": seed})


def slot_split(january, size):
    """(history slots, no-history slots) of a list of `size`: shares follow the recalls each side model expects."""
    exp_hist, exp_nohist = january.p[january.has_hist].sum(), january.p[~january.has_hist].sum()
    n_nohist = round(size * exp_nohist / (exp_hist + exp_nohist))
    n_hist = min(size - n_nohist, int(january.has_hist.sum()))
    return n_hist, n_nohist


class Bench:
    def __init__(self, feats=True):
        """feats=False skips loading the feature table (enough for `parts` and `compare` on stored scores)."""
        os.makedirs(OUT, exist_ok=True)
        if feats:
            self.D, base, self.FAM = load(fam=True)
            self.COLS = base + [c for cols in self.FAM.values() for c in cols]
            self.D["has_hist"] = self.D.hist36 > 0
        rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
        self.rb = (pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
                   .drop_duplicates(["res_event_number", *BOX]))

    def run(self, name, params=None, extra=None, keys=None, drop=(), fill=0, seeds=SEEDS, label=None, weight=None,
            force=False):
        """Fit the two side models for every cohort and store the monthly scores as scores_<name>.parquet.

        params  LightGBM settings (default PARAMS_OLD)
        extra   frame with new feature columns, merged on `keys` (subset of firm_key, product_code, T); or a list of
                (frame, keys) pairs. Missing values become `fill` (a number or a dict per column).
        drop    feature columns to leave out
        label   label(training rows, recall links, T0) -> 0/1 array, instead of the 12-month label known at T0
        weight  weight(training rows, labels, T0) -> row weights
        """
        path = OUT + f"scores_{name}.parquet"
        if os.path.exists(path) and not force:
            return path
        params = PARAMS_OLD if params is None else params
        D, cols = self.D, [c for c in self.COLS if c not in drop]
        for frame, on in ([] if extra is None else (extra if isinstance(extra, list) else [(extra, keys)])):
            new = [c for c in frame.columns if c not in on]
            D = D.merge(frame, on=on, how="left")
            for c in new:
                D[c] = D[c].fillna(fill[c] if isinstance(fill, dict) else fill)
            cols = cols + new
        out = []
        for year in YEARS:
            T0 = year * 12                                          # month index of January of the cohort year
            train = D[(D["T"] >= TRAIN_START) & (D["T"] + 13 <= T0)]  # rows whose 12-month window has closed
            y = known_label(train, self.rb, T0, HORIZON_DAYS) if label is None else label(train, self.rb, T0)
            w = None if weight is None else weight(train, y, T0)
            score = D[(D["T"] >= T0 - 1) & (D["T"] <= T0 + 10)]      # row T is the list of the first day of T + 1
            p = np.zeros(len(score))
            for side in (True, False):
                m_train, m_score = train.has_hist.values == side, score.has_hist.values == side
                for seed in seeds:
                    model = make_model(seed, params).fit(train.loc[m_train, cols], y[m_train],
                                                         sample_weight=None if w is None else w[m_train])
                    p[m_score] += model.predict_proba(score.loc[m_score, cols])[:, 1] / len(seeds)
            out.append(score[[*BOX, "T", "has_hist", "vol12"]].assign(p=p, cohort=year))
            print(f"  [{name}] {year} scored ({len(cols)} features)", flush=True)
        pd.concat(out).to_parquet(path, index=False)
        return path

    def scores(self, name):
        return pd.read_parquet(OUT + f"scores_{name}.parquet")

    def parts(self, name):
        """Per cohort: (events, january).

        events   one row per reachable recall event of the year: hh (a history box), c<size> (on the list of that size
                 in the month of initiation)
        january  one row per device of the January list: y (recalled within 12 months), k<K> (among the top K when the
                 list of 2,000 is filled proportionally from the sides), q<K> (among the first K in probability order)

        A score file may carry a column `s` (ranking score) next to `p`; then `s` ranks and `p` sets the slot split.
        """
        res = {}
        for year, X in self.scores(name).groupby("cohort"):
            T0 = year * 12
            X = X[X["T"] >= T0 - 1].assign(list_mi=X["T"] + 1)
            if "s" not in X.columns:
                X["s"] = X.p
            X["r"] = X.groupby(["T", "has_hist"]).s.rank(ascending=False, method="first")
            january = X[X["T"] == T0 - 1]
            ev = self.rb[(self.rb.day_init >= mi_to_day(T0)) & (self.rb.day_init < mi_to_day(T0 + 12))].copy()
            ev["init_mi"] = ev.day_init.map(day_to_mi)
            e = ev.merge(X[[*BOX, "list_mi", "has_hist", "r"]], left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])
            events = e.groupby("res_event_number").agg(hh=("has_hist", "any")).sort_index()
            for size in LIST_SIZES:
                n_hist, n_nohist = slot_split(january, size)
                e["on"] = e.r <= np.where(e.has_hist, n_hist, n_nohist)
                events[f"c{size}"] = e.groupby("res_event_number").on.any().sort_index().values
            hit = ev[BOX].drop_duplicates().assign(y=True)
            J = january.merge(hit, on=BOX, how="left").sort_values(BOX).reset_index(drop=True)
            J["y"] = J.y.fillna(False).astype(bool)
            n_hist, n_nohist = slot_split(january, 2000)
            on_list = J.r <= np.where(J.has_hist, n_hist, n_nohist)
            J["rq"] = J.p.where(on_list).rank(ascending=False, method="first")   # position in probability order
            for K in FIRST_K:
                k_hist = round(K * n_hist / 2000)
                J[f"k{K}"] = J.r <= np.where(J.has_hist, k_hist, K - k_hist)
                J[f"q{K}"] = J.rq <= K
            res[year] = (events, J[[*BOX, "has_hist", "p", "y", *[f"k{K}" for K in FIRST_K], *[f"q{K}" for K in FIRST_K]]])
        return res

    def compare(self, name, ref=REFERENCE, confirm=False, reps=1000):
        """Table of metrics for `name` and `ref` with the paired difference and its 90% bootstrap interval."""
        a, b = self.parts(name), self.parts(ref)
        rng = np.random.default_rng(0)
        groups = {"dev 2017+2018": DEV}
        if confirm:
            groups.update({"2019": (2019,), "all three": YEARS})
        rows = []
        for group, years in groups.items():
            Ea, Eb = pd.concat([a[y][0] for y in years]), pd.concat([b[y][0] for y in years])
            Ja, Jb = pd.concat([a[y][1] for y in years]), pd.concat([b[y][1] for y in years])
            assert (Ea.index == Eb.index).all() and (Ja[BOX].values == Jb[BOX].values).all()
            w_ev, w_dev = rng.poisson(1, (reps, len(Ea))), rng.poisson(1, (reps, len(Ja)))

            def add(metric, da, db, boot):
                lo, hi = np.percentile(boot, [5, 95])
                rows.append({"cohorts": group, "metric": metric, ref: round(100 * db, 1), name: round(100 * da, 1),
                             "diff_pp": round(100 * (da - db), 2), "ci90": f"{100 * lo:+.2f} .. {100 * hi:+.2f}",
                             "sig": "+" if lo > 0 else ("-" if hi < 0 else "")})

            def coverage(size, side_name, side):
                ca, cb = Ea[f"c{size}"].values & side, Eb[f"c{size}"].values & side
                add(f"coverage N={size} {side_name}", ca.sum() / side.sum(), cb.sum() / side.sum(),
                    (w_ev @ ca - w_ev @ cb) / (w_ev @ side))

            def hit_rate(metric, col, side=None):
                side = np.ones(len(Ja), bool) if side is None else side
                la, lb = Ja[col].values & side, Jb[col].values & side
                ha, hb = Ja.y.values & la, Jb.y.values & lb
                add(metric, ha.sum() / la.sum(), hb.sum() / lb.sum(),
                    (w_dev @ ha) / np.maximum(w_dev @ la, 1) - (w_dev @ hb) / np.maximum(w_dev @ lb, 1))

            for size in LIST_SIZES:
                for side_name, side in (("all", np.ones(len(Ea), bool)), ("hist", Ea.hh.values), ("nohist", ~Ea.hh.values)):
                    coverage(size, side_name, side)
            for K in FIRST_K:
                hit_rate(f"hit rate top {K}", f"k{K}")
            for K in FIRST_K:
                hit_rate(f"hit rate first {K} by probability", f"q{K}")
            for K in (250, 500):
                hit_rate(f"hit rate top {K} hist", f"k{K}", Ja.has_hist.values)
                hit_rate(f"hit rate top {K} nohist", f"k{K}", ~Ja.has_hist.values)
        table = pd.DataFrame(rows)
        table.to_csv(OUT + f"compare_{name}{'_confirm' if confirm else ''}.csv", index=False)
        return table


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    B = Bench()
    B.run(REFERENCE)
    B.run(S, params=PARAMS_S)
    print(B.compare(S, confirm="confirm" in sys.argv[1:]).to_string(index=False))
