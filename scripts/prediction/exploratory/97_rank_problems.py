"""Premise check for ranking the problems of a listed device (baselines section 90). Development years only.

The batch lists of 96_explain.py name about thirty problems per device; the problem of the later recall is among them
for about half of the recalls. This script tests whether properties known on the list date tell it apart from the
others: a ranking learned on the units of 2017 picks three statements per unit of 2018. No model is called.

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/97_rank_problems.py
       (redirect the print to bench/rank_problems.log)
"""

import importlib.util
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import lgb  # noqa: E402  (bench loads the library LightGBM needs)
from pred_rules import BENCH_DIR, PRED, MonthIndex, mi_to_day  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------------------------------------------------

type Ranking = dict[str, list[int]]  # unit_id -> its candidate rows, the most likely first, like statements skipped
type Vectors = sparse.csr_matrix  # one unit-length row per text

# ---------------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------------

EXPLAIN_SCRIPT = Path(__file__).resolve().parent / "96_explain.py"
CANDIDATES = BENCH_DIR / "rank_candidates.parquet"
TRAIN_YEAR, TEST_YEAR = 2017, 2018
REPORT_HEADER = re.compile(r"^(R\d+) \| received (\d{4})-(\d{2}) \| (.*)$", re.MULTILINE)
CONFIRMED = re.compile(
    r"CONFIRMED|ROOT CAUSE|WAS DUPLICATED|WAS REPLICATED|WAS VERIFIED|MANUFACTURING (?:DEFECT|ISSUE)|CAPA\b", re.I
)
NOT_CONFIRMED = re.compile(
    r"(?:NOT|UNABLE TO|COULD NOT BE|CANNOT BE|NOT BE)\s+(?:BE\s+)?(?:CONFIRM|DUPLICAT|VERIF)", re.I
)
RECENT_MONTHS = 3
LIKE = 0.4  # cosine from which statements of two batches count as the same problem in the properties
SKIP_LIMITS = (0.3, 0.5, 0.7, 1.01)  # a statement this like a chosen one is skipped (1.01: none is)
FOLDS = 5
TOP = 3
DEPTHS = (3, 5, 10, 20)
SEED = 0

REPORT_FEATURES = ["n_cited", "share_cited", "n_like", "share_like", "batches_like", "position", "n_read", "n_listed"]
TIME_FEATURES = ["recent_share", "recent_lift", "newest_age"]
SEVERITY_FEATURES = ["harm_share", "narrative_share", "confirmed_share"]
RECALL_FEATURES = ["like_own_recall", "like_code_recall", "like_code_recall_mean"]
WORD_FEATURE = "wording"
WRITER_FEATURES = ["like_R", "like_W"]
BASE_FEATURES = [*REPORT_FEATURES, *TIME_FEATURES, *SEVERITY_FEATURES, *RECALL_FEATURES, WORD_FEATURE]
FEATURE_SETS = {"without writer's choice": BASE_FEATURES, "with writer's choice": [*BASE_FEATURES, *WRITER_FEATURES]}
LEARNERS = ("logistic", "trees")


# ---------------------------------------------------------------------------------------------------------------------
# Candidates and their properties
# ---------------------------------------------------------------------------------------------------------------------


def load_explain() -> ModuleType:
    """The script 96_explain.py as a module (its name cannot be imported directly)."""
    spec = importlib.util.spec_from_file_location("explain", EXPLAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["explain"] = module
    spec.loader.exec_module(module)
    return module


def report_facts(batches: pd.DataFrame) -> dict[str, dict[str, tuple[MonthIndex, bool, bool, bool]]]:
    """Per unit and report label: month received, harm (death or injury), has a narrative, narrative confirms it."""
    facts: dict[str, dict[str, tuple[MonthIndex, bool, bool, bool]]] = {}
    for unit_id, block in zip(batches.unit_id, batches.reports):
        headers = list(REPORT_HEADER.finditer(block))
        ends = [header.start() for header in headers[1:]] + [len(block)]
        for header, end in zip(headers, ends):
            label, year, month, event_type = header.groups()
            narrative = block[header.end() : end].partition("MANUFACTURER: ")[2]
            confirmed = bool(CONFIRMED.search(narrative)) and not NOT_CONFIRMED.search(narrative)
            harm = event_type.strip().lower() in {"death", "injury"}
            facts.setdefault(unit_id, {})[label] = (
                int(year) * 12 + int(month) - 1,
                harm,
                bool(narrative),
                confirmed,
            )
    return facts


def earlier_reasons(recalls: pd.DataFrame, keys: set[str], day: int) -> np.ndarray:
    """Rows of the recalls (column key in `keys`) that were public before `day`."""
    return recalls.row[recalls.key.isin(keys) & (recalls.day_public < day)].unique()


def unit_features(
    problems: list[tuple[int, int, dict[str, Any]]],
    facts: dict[str, tuple[MonthIndex, bool, bool, bool]],
    list_mi: MonthIndex,
    likeness: np.ndarray,
) -> list[dict[str, float]]:
    """The properties of the statements of one unit that come from its reports.

    Args:
        problems: (batch, position in the list, problem) per statement.
        facts: see report_facts.
        list_mi: the list month.
        likeness: cosine between the statements, one row and column per statement.
    """
    months = np.array([fact[0] for fact in facts.values()])
    recent_all = float((months >= list_mi - RECENT_MONTHS).mean())
    batch_of = np.array([batch for batch, _, _ in problems])
    cited = [{label for label in problem["reports"] if label in facts} for _, _, problem in problems]
    rows = []
    for index, (_, position, _) in enumerate(problems):
        like = np.flatnonzero(likeness[index] >= LIKE)
        reports = set(cited[index]).union(*(cited[other] for other in like))
        known = [facts[label] for label in reports]
        share = [float(np.mean([fact[part] for fact in known])) if known else 0.0 for part in (1, 2, 3)]
        recent = float(np.mean([fact[0] >= list_mi - RECENT_MONTHS for fact in known])) if known else 0.0
        rows.append(
            {
                "n_cited": np.log1p(len(cited[index])),
                "share_cited": len(cited[index]) / len(facts),
                "n_like": np.log1p(len(reports)),
                "share_like": len(reports) / len(facts),
                "batches_like": len(set(batch_of[like]) | {batch_of[index]}) / len(set(batch_of)),
                "position": position,
                "n_read": np.log1p(len(facts)),
                "n_listed": np.log1p(len(problems)),
                "recent_share": recent,
                "recent_lift": recent - recent_all,
                "newest_age": np.log1p(max(0, list_mi - max(fact[0] for fact in known))) if known else np.log1p(36),
                "harm_share": share[0],
                "narrative_share": share[1],
                "confirmed_share": share[2],
            }
        )
    return rows


def build_candidates(explain: ModuleType) -> tuple[pd.DataFrame, Vectors]:
    """One row per unit and statement of its batch lists with all properties except the word model.

    Returns:
        The table (unit_id, cohort, owner, statement, same (matches a recall of the unit), the features) and the word
        vectors of the statements in the same order.
    """
    inputs = pd.read_parquet(explain.INPUTS)
    batches = pd.read_parquet(explain.BATCHES)
    texts = explain.load_texts()
    facts = report_facts(batches)
    recalls = pd.read_parquet(PRED / "recalls.parquet")[["res_event_number", "day_public", "firm", "reason"]]
    recalls["row"] = np.arange(len(recalls))
    reasons = [explain.mask(str(reason), str(firm)) for reason, firm in zip(recalls.reason, recalls.firm)]
    recall_codes = pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", "product_code"]]
    by_code = recalls.merge(recall_codes.drop_duplicates(), on="res_event_number").rename(
        columns={"product_code": "key"}
    )
    by_event = recalls.rename(columns={"res_event_number": "key"})

    # the words and their weights come from what was public before the test year
    known_reasons = [reason for reason, day in zip(reasons, recalls.day_public) if day < mi_to_day(TRAIN_YEAR * 12)]
    train_statements = [
        problem["problem"]
        for unit_id in inputs.unit_id[inputs.cohort == TRAIN_YEAR]
        for problems in explain.batch_problems(texts, unit_id)
        for problem in problems
    ]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english")
    vectorizer.fit([*known_reasons, *train_statements])
    reason_vectors = sparse.csr_matrix(vectorizer.transform(reasons))

    rows: list[dict[str, Any]] = []
    for unit in explain.unit_rows(inputs):
        unit_id, list_mi = unit["unit_id"], int(unit["list_mi"])
        problems = [
            (batch, position, problem)
            for batch, listed in enumerate(explain.batch_problems(texts, unit_id), start=1)
            for position, problem in enumerate(listed, start=1)
        ]
        if not problems:
            continue
        vectors = sparse.csr_matrix(vectorizer.transform([problem["problem"] for _, _, problem in problems]))
        features = unit_features(problems, facts[unit_id], list_mi, (vectors @ vectors.T).toarray())
        own = earlier_reasons(by_event, set(json.loads(unit["recall_events"])), mi_to_day(list_mi))
        of_code = earlier_reasons(by_code, {unit["product_code"]}, mi_to_day(list_mi))
        like_own = (vectors @ reason_vectors[own].T).toarray() if len(own) else np.zeros((len(problems), 1))
        like_code = (vectors @ reason_vectors[of_code].T).toarray() if len(of_code) else np.zeros((len(problems), 1))
        like_writer = {}
        for variant in ("R", "W"):
            chosen = [problem["problem"] for problem in texts.get((variant, unit_id), [])]
            like_writer[variant] = (
                (vectors @ vectorizer.transform(chosen).T).toarray().max(1) if chosen else np.zeros(len(problems))
            )
        for index, ((_, _, problem), feature) in enumerate(zip(problems, features)):
            rows.append(
                {
                    "unit_id": unit_id,
                    "cohort": int(unit["cohort"]),
                    "owner": unit["entry"].split(":", 1)[1],
                    "statement": problem["problem"],
                    **feature,
                    "like_own_recall": float(like_own[index].max()),
                    "like_code_recall": float(like_code[index].max()),
                    "like_code_recall_mean": float(like_code[index].mean()),
                    "like_R": float(like_writer["R"][index]),
                    "like_W": float(like_writer["W"][index]),
                }
            )
    candidates = pd.DataFrame(rows)
    return candidates, sparse.csr_matrix(vectorizer.transform(candidates.statement))


# ---------------------------------------------------------------------------------------------------------------------
# Learning and choosing
# ---------------------------------------------------------------------------------------------------------------------


def word_scores(train: Vectors, same: np.ndarray, test: Vectors) -> np.ndarray:
    """Score of the word model (logistic regression on the words of the statement)."""
    model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(train, same)
    return model.decision_function(test)


def cross_word_scores(vectors: Vectors, same: np.ndarray, owners: np.ndarray) -> np.ndarray:
    """Word scores of the training rows, each from a model that has not seen the owner."""
    scores = np.zeros(len(same))
    for train, test in GroupKFold(FOLDS).split(vectors, same, owners):
        scores[test] = word_scores(vectors[train], same[train], vectors[test])
    return scores


def learned_scores(learner: str, train: pd.DataFrame, same: np.ndarray, test: pd.DataFrame) -> np.ndarray:
    """Score of the test rows from one learner; every unit has the same weight in training."""
    if learner == "logistic":
        regression = LogisticRegression(C=0.1, max_iter=2000)  # pyright: ignore[reportArgumentType]
        model = make_pipeline(StandardScaler(), regression)
        return model.fit(train, same).decision_function(test)
    trees = lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.03,
        num_leaves=7,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=4,
        verbose=-1,
    )
    return np.asarray(trees.fit(train, same).predict_proba(test))[:, 1]


def fold_scores(
    candidates: pd.DataFrame, vectors: Vectors, train: np.ndarray, test: np.ndarray, learner: str, features: list[str]
) -> np.ndarray:
    """Train on the rows `train` (word model out of fold inside them) and score the rows `test`."""
    same = candidates.same.to_numpy()[train]
    train_table = candidates.iloc[train].copy()
    test_table = candidates.iloc[test].copy()
    train_table[WORD_FEATURE] = cross_word_scores(vectors[train], same, train_table.owner.to_numpy())
    test_table[WORD_FEATURE] = word_scores(vectors[train], same, vectors[test])
    return learned_scores(learner, train_table[features], same, test_table[features])


def ranked(candidates: pd.DataFrame, vectors: Vectors, rows: np.ndarray, scores: np.ndarray, limit: float) -> Ranking:
    """Per unit its statements by score, without statements that are like a better one (cosine >= limit)."""
    ranking: Ranking = {}
    table = pd.DataFrame({"row": rows, "score": scores, "unit_id": candidates.unit_id.to_numpy()[rows]})
    table = table.sort_values("score", ascending=False, kind="stable")
    for unit_id, of_unit in table.groupby("unit_id", sort=False):
        order = of_unit.row.to_numpy()
        likeness = (vectors[order] @ vectors[order].T).toarray()
        kept: list[int] = []
        for index in range(len(order)):
            if not kept or likeness[index, kept].max() < limit:
                kept.append(index)
        ranking[str(unit_id)] = [int(order[index]) for index in kept]
    return ranking


def matched(ranking: Ranking, candidates: pd.DataFrame, pairs: pd.DataFrame, same_as: set, top: int) -> np.ndarray:
    """Per row of `pairs` (res_event_number, unit_id) whether one of the first `top` statements names the recall."""
    statements = candidates.statement.to_numpy()
    return np.array(
        [
            any((event, unit_id, statements[row]) in same_as for row in ranking.get(unit_id, [])[:top])
            for event, unit_id in zip(pairs.res_event_number, pairs.unit_id)
        ]
    )


def per_recall(pairs: pd.DataFrame, reached: np.ndarray, events: Sequence[str]) -> np.ndarray:
    """Per recall 1 if one of its listed entries reached it, in the order of `events`."""
    hit = set(pairs.res_event_number.to_numpy()[reached])
    return np.array([int(event in hit) for event in events])


def auc_inside_units(candidates: pd.DataFrame, scores: np.ndarray) -> float:
    """Mean area under the curve over the units that hold matching and other statements."""
    values = []
    for _, index in candidates.reset_index(drop=True).groupby("unit_id").groups.items():
        same = candidates.same.to_numpy()[index]
        if 0 < same.sum() < len(same):
            values.append(roc_auc_score(same, scores[index]))
    return float(np.mean(values))


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main() -> None:
    """Pick the ranking inside 2017, test it on 2018 and print both."""
    explain = load_explain()
    candidates, vectors = build_candidates(explain)
    units = pd.read_parquet(explain.UNITS)
    inputs = pd.read_parquet(explain.INPUTS)
    table = pd.read_parquet(explain.EVENTS).set_index("res_event_number")
    judged = explain.judged_statements()
    same_rows = judged[judged.label == "SAME_PROBLEM"]
    found = same_rows[same_rows.source == explain.FOUND]
    same_as = set(zip(found.res_event_number, found.unit_id, found.statement))
    by_chance = same_rows[same_rows.source == explain.FOUND_BY_CHANCE]
    donors = explain.chance_donors(inputs, explain.load_texts())
    chance_same = {
        (event, donors[unit_id], statement)
        for event, unit_id, statement in zip(by_chance.res_event_number, by_chance.unit_id, by_chance.statement)
    }
    unit_same = {(unit_id, statement) for _, unit_id, statement in same_as}
    candidates["same"] = [
        int((unit_id, text) in unit_same) for unit_id, text in zip(candidates.unit_id, candidates.statement)
    ]
    cohort = candidates.cohort.to_numpy()
    train, test = np.flatnonzero(cohort == TRAIN_YEAR), np.flatnonzero(cohort == TEST_YEAR)
    pairs = {year: units[units.cohort == year].reset_index(drop=True) for year in (TRAIN_YEAR, TEST_YEAR)}
    events = {year: list(pairs[year].res_event_number.unique()) for year in pairs}
    for year, rows in ((TRAIN_YEAR, train), (TEST_YEAR, test)):
        print(
            f"{year}: recalls {len(events[year])}, units {candidates.unit_id.iloc[rows].nunique()}, statements "
            f"{len(rows):,}, matching {candidates.same.iloc[rows].mean():.1%}; R {table.R[events[year]].mean():.1%}, "
            f"W {table.W[events[year]].mean():.1%}, found {table.found[events[year]].mean():.1%}"
        )

    print("\nPicked inside 2017 (5 folds by owner): recalls matched by three statements")
    owners = candidates.owner.to_numpy()[train]
    results: dict[tuple[str, str, float], float] = {}
    for name, features in FEATURE_SETS.items():
        for learner in LEARNERS:
            scores = np.zeros(len(train))
            for fold_train, fold_test in GroupKFold(FOLDS).split(train, groups=owners):
                scores[fold_test] = fold_scores(
                    candidates, vectors, train[fold_train], train[fold_test], learner, features
                )
            for limit in SKIP_LIMITS:
                ranking = ranked(candidates, vectors, train, scores, limit)
                reached = matched(ranking, candidates, pairs[TRAIN_YEAR], same_as, TOP)
                results[(name, learner, limit)] = per_recall(pairs[TRAIN_YEAR], reached, events[TRAIN_YEAR]).mean()
            shares = "  ".join(f"{limit}: {results[(name, learner, limit)]:.1%}" for limit in SKIP_LIMITS)
            auc = auc_inside_units(candidates.iloc[train], scores)
            print(f"  {name:24s} {learner:9s} area {auc:.3f} | skip limit {shares}")

    print(f"\nTest on {TEST_YEAR}")
    rng = np.random.default_rng(SEED)
    best = max(results, key=lambda key: results[key])
    best_plain = max((key for key in results if key[0] == "without writer's choice"), key=lambda key: results[key])
    order = events[TEST_YEAR]
    baselines = {source: table[source][order].to_numpy() for source in ("R", "W")}
    donor_pairs = pairs[TEST_YEAR].assign(unit_id=pairs[TEST_YEAR].unit_id.map(donors))
    for title, (name, learner, limit) in (("PICKED", best), ("without writer's choice", best_plain)):
        scores = fold_scores(candidates, vectors, train, test, learner, FEATURE_SETS[name])
        ranking = ranked(candidates, vectors, test, scores, limit)
        shares = {
            top: per_recall(pairs[TEST_YEAR], matched(ranking, candidates, pairs[TEST_YEAR], same_as, top), order)
            for top in DEPTHS
        }
        area = auc_inside_units(candidates.iloc[test], scores)
        print(f"{title}: {name}, {learner}, skip limit {limit}; area {area:.3f}")
        print("  first " + "  ".join(f"{top}: {share.mean():.1%}" for top, share in shares.items()))
        for source, reached in baselines.items():
            difference, low, high = explain.paired_difference(shares[TOP], reached, rng)
            print(f"  minus {source}: {difference:+.1f} ({low:+.1f} .. {high:+.1f})")
        all_scores = fold_scores(candidates, vectors, train, np.arange(len(candidates)), learner, FEATURE_SETS[name])
        donor_ranking = ranked(candidates, vectors, np.arange(len(candidates)), all_scores, limit)
        chance = matched(donor_ranking, candidates, donor_pairs, chance_same, TOP)
        print(f"  the same ranking on another device: {per_recall(donor_pairs, chance, order).mean():.1%}")

    draws = []
    for _ in range(20):
        ranking = ranked(candidates, vectors, test, rng.random(len(test)), best[2])
        draws.append(
            per_recall(pairs[TEST_YEAR], matched(ranking, candidates, pairs[TEST_YEAR], same_as, TOP), order).mean()
        )
    print(f"three at random: {np.mean(draws):.1%}")

    print("\nSingle properties, area under the curve inside a unit (0.5 = no separation)")
    candidates[WORD_FEATURE] = 0.0
    same = candidates.same.to_numpy()
    candidates.loc[train, WORD_FEATURE] = cross_word_scores(vectors[train], same[train], owners)
    candidates.loc[test, WORD_FEATURE] = word_scores(vectors[train], same[train], vectors[test])
    for feature in FEATURE_SETS["with writer's choice"]:
        if feature in ("n_read", "n_listed"):
            continue
        areas = [
            auc_inside_units(candidates.iloc[rows], candidates[feature].to_numpy()[rows]) for rows in (train, test)
        ]
        print(f"  {feature:24s} {TRAIN_YEAR} {areas[0]:.3f}  {TEST_YEAR} {areas[1]:.3f}")
    candidates.to_parquet(CANDIDATES, index=False)


if __name__ == "__main__":
    main()
