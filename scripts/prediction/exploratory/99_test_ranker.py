"""Test of the tuned reranker and embeddings of 98 on the recalls of 2018 (baselines section 91).

Candidates, learners and picking are those of 97_rank_problems.py. The variant, the learner and the skip limit are
picked by cross-validation inside 2017; one ranking is then tested on 2018 against the text R. No model is called.

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/99_test_ranker.py
       (redirect the print to bench/test_ranker.log)
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pred_rules import PRED, mi_to_day  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------------

RANK_SCRIPT = Path(__file__).resolve().parent / "97_rank_problems.py"
TUNED = PRED / "exploratory" / "tuned"
RERANKER = ["report_mean", "report_max", "report_mean_rank", "report_max_rank", "statement_score"]
LIKENESS = ["like_own", "like_code", "like_code_mean"]  # to earlier recalls, by the embeddings
WORD_LIMITS = (0.3, 0.5)
VECTOR_LIMITS = (0.6, 0.7, 0.8, 0.9)
RERANKER_ALONE = "reranker alone"
MIN_MATCHED_STATEMENTS = 0.999  # share of the statements that must have a score


# ---------------------------------------------------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------------------------------------------------


class Choice(NamedTuple):
    """One way to rank the statements of a unit and to skip like ones."""

    variant: str
    learner: str
    skip_by: str  # words or tuned
    limit: float


# ---------------------------------------------------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------------------------------------------------


def load_rank() -> ModuleType:
    """The script 97_rank_problems.py as a module (its name cannot be imported directly)."""
    spec = importlib.util.spec_from_file_location("rank_problems", RANK_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["rank_problems"] = module
    spec.loader.exec_module(module)
    return module


def add_reranker(candidates: pd.DataFrame, explain: ModuleType) -> None:
    """Add the columns RERANKER: scores of the cited reports and of the statement (mean of the seeds)."""
    texts = explain.load_texts()
    reports = pd.read_parquet(TUNED / "report_scores.parquet")
    statements = pd.read_parquet(TUNED / "statement_scores.parquet")
    seeds = [column for column in reports.columns if column.startswith("score_")]
    of_report = dict(zip(zip(reports.unit_id, reports.label), reports[seeds].mean(axis=1)))
    of_statement = dict(zip(zip(statements.unit_id, statements.statement), statements[seeds].mean(axis=1)))
    unit_mean = reports.assign(score=reports[seeds].mean(axis=1)).groupby("unit_id").score.mean().to_dict()
    means, highest = [], []
    for unit_id in candidates.unit_id.unique():
        for problems in explain.batch_problems(texts, unit_id):
            for problem in problems:
                scores = [of_report[(unit_id, label)] for label in problem["reports"] if (unit_id, label) in of_report]
                scores = scores or [unit_mean.get(unit_id, 0.0)]
                means.append(float(np.mean(scores)))
                highest.append(float(np.max(scores)))
    candidates["report_mean"], candidates["report_max"] = means, highest
    own_scores = pd.Series(list(zip(candidates.unit_id, candidates.statement))).map(of_statement)
    if own_scores.notna().mean() < MIN_MATCHED_STATEMENTS:
        sys.exit(f"only {own_scores.notna().mean():.1%} of the statements have a score")
    candidates["statement_score"] = own_scores.fillna(own_scores.median()).to_numpy()
    for column in ("report_mean", "report_max"):
        candidates[f"{column}_rank"] = candidates.groupby("unit_id")[column].rank(pct=True)


def statement_vectors(candidates: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The vectors of the candidates in their order, of the recall reasons, and the event numbers of the reasons."""
    stored = np.load(TUNED / f"vectors_{name}.npz")
    scored = pd.read_parquet(TUNED / "statement_scores.parquet", columns=["unit_id", "statement"])
    row_of = {key: row for row, key in enumerate(zip(scored.unit_id, scored.statement))}
    rows = [row_of[key] for key in zip(candidates.unit_id, candidates.statement)]
    return stored["statements"][rows], stored["reasons"], stored["events"]


def add_likeness(candidates: pd.DataFrame, explain: ModuleType, name: str) -> np.ndarray:
    """Add the columns LIKENESS with the suffix `_<name>` and return the vectors of the candidates."""
    vectors, reasons, events = statement_vectors(candidates, name)
    recalls = pd.read_parquet(PRED / "recalls.parquet")[["res_event_number", "day_public"]]
    if not np.array_equal(recalls.res_event_number.to_numpy().astype(str), events):
        sys.exit("the vectors belong to another recalls file")
    recalls["row"] = np.arange(len(recalls))
    codes = pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", "product_code"]].drop_duplicates()
    of_code = {code: rows for code, rows in recalls.merge(codes, on="res_event_number").groupby("product_code")}
    row_of = dict(zip(recalls.res_event_number, recalls.row))
    values = np.zeros((len(candidates), len(LIKENESS)))
    rows_of_unit = candidates.reset_index(drop=True).groupby("unit_id").indices
    for unit in explain.unit_rows(pd.read_parquet(explain.INPUTS)):
        rows = rows_of_unit.get(unit["unit_id"])
        if rows is None:
            continue
        own = [row_of[event] for event in explain.json.loads(unit["recall_events"])]
        same_code = of_code.get(unit["product_code"])
        if own:
            values[rows, 0] = (vectors[rows] @ reasons[own].T).max(1)
        if same_code is not None:
            public = same_code.row[same_code.day_public < mi_to_day(int(unit["list_mi"]))].to_numpy()
            if len(public):
                likeness = vectors[rows] @ reasons[public].T
                values[rows, 1], values[rows, 2] = likeness.max(1), likeness.mean(1)
    for position, column in enumerate(LIKENESS):
        candidates[f"{column}_{name}"] = values[:, position]
    return vectors


def main() -> None:
    """Pick the ranking inside 2017, test it on 2018 and print both."""
    rank = load_rank()
    explain = rank.load_explain()
    candidates, words = rank.build_candidates(explain)
    add_reranker(candidates, explain)
    skip_vectors = {"words": words, "tuned": sparse.csr_matrix(add_likeness(candidates, explain, "tuned"))}
    add_likeness(candidates, explain, "plain")

    units = pd.read_parquet(explain.UNITS)
    table = pd.read_parquet(explain.EVENTS).set_index("res_event_number")
    judged = explain.judged_statements()
    judged = judged[judged.label == "SAME_PROBLEM"]
    found = judged[judged.source == explain.FOUND]
    by_chance = judged[judged.source == explain.FOUND_BY_CHANCE]
    donors = explain.chance_donors(pd.read_parquet(explain.INPUTS), explain.load_texts())
    same_as = set(zip(found.res_event_number, found.unit_id, found.statement))
    chance_same = set(zip(by_chance.res_event_number, by_chance.unit_id.map(donors), by_chance.statement))
    unit_same = {(unit_id, statement) for _, unit_id, statement in same_as}
    candidates["same"] = [int(key in unit_same) for key in zip(candidates.unit_id, candidates.statement)]

    base = rank.BASE_FEATURES
    tuned, plain = ([f"{column}_{name}" for column in LIKENESS] for name in ("tuned", "plain"))
    variants = {
        "section 90": base,
        "+ plain embeddings": [*base, *plain],
        "+ tuned embeddings": [*base, *tuned],
        "+ reranker": [*base, *RERANKER],
        "+ reranker, embeddings": [*base, *RERANKER, *tuned],
        "+ all, writer's choice": [*base, *RERANKER, *tuned, *rank.WRITER_FEATURES],
    }
    cohort = candidates.cohort.to_numpy()
    train, test = np.flatnonzero(cohort == rank.TRAIN_YEAR), np.flatnonzero(cohort == rank.TEST_YEAR)
    pairs = {year: units[units.cohort == year].reset_index(drop=True) for year in (rank.TRAIN_YEAR, rank.TEST_YEAR)}
    events = {year: list(pairs[year].res_event_number.unique()) for year in pairs}

    def reached(rows: np.ndarray, scores: np.ndarray, choice: Choice, year: int, top: int) -> np.ndarray:
        """Per recall of the year 1 if one of the first `top` statements names it."""
        ranking = rank.ranked(candidates, skip_vectors[choice.skip_by], rows, scores, choice.limit)
        return rank.per_recall(pairs[year], rank.matched(ranking, candidates, pairs[year], same_as, top), events[year])

    print("Single scores, area under the curve inside a unit (0.5 = no separation)")
    for column in [*RERANKER, *tuned, *plain]:
        areas = [
            rank.auc_inside_units(candidates.iloc[rows], candidates[column].to_numpy()[rows]) for rows in (train, test)
        ]
        print(f"  {column:24s} {rank.TRAIN_YEAR} {areas[0]:.3f}  {rank.TEST_YEAR} {areas[1]:.3f}")

    print(f"\nPicked inside {rank.TRAIN_YEAR} (5 folds by owner): recalls matched by three statements")
    folds = list(GroupKFold(rank.FOLDS).split(train, groups=candidates.owner.to_numpy()[train]))
    skips = [("words", limit) for limit in WORD_LIMITS] + [("tuned", limit) for limit in VECTOR_LIMITS]
    results: dict[Choice, float] = {}
    for variant, learner in [(RERANKER_ALONE, "none"), *((v, x) for v in variants for x in rank.LEARNERS)]:
        scores = np.zeros(len(train))
        if variant == RERANKER_ALONE:
            scores = candidates.report_mean.to_numpy()[train]
        else:
            for fit, held in folds:
                scores[held] = rank.fold_scores(candidates, words, train[fit], train[held], learner, variants[variant])
        choices = [Choice(variant, learner, *skip) for skip in skips]
        for choice in choices:
            results[choice] = float(reached(train, scores, choice, rank.TRAIN_YEAR, rank.TOP).mean())
        area = rank.auc_inside_units(candidates.iloc[train], scores)
        shares = "  ".join(f"{choice.skip_by} {choice.limit}: {results[choice]:.1%}" for choice in choices)
        print(f"  {variant:24s} {learner:9s} area {area:.3f} | {shares}", flush=True)

    picked = max(results, key=lambda choice: results[choice])
    print(f"\nPICKED {picked}, {results[picked]:.1%} inside {rank.TRAIN_YEAR}\nTest on {rank.TEST_YEAR}")
    everything = np.arange(len(candidates))
    if picked.variant == RERANKER_ALONE:
        all_scores = candidates.report_mean.to_numpy()
    else:
        features = variants[picked.variant]
        all_scores = rank.fold_scores(candidates, words, train, everything, picked.learner, features)
    old = rank.fold_scores(candidates, words, train, test, "trees", variants["section 90"])
    year, rng = rank.TEST_YEAR, np.random.default_rng(rank.SEED)
    chosen = {top: reached(test, all_scores[test], picked, year, top) for top in rank.DEPTHS}
    print("  first " + "  ".join(f"{top}: {share.mean():.1%}" for top, share in chosen.items()))
    print(f"  area {rank.auc_inside_units(candidates.iloc[test], all_scores[test]):.3f}")
    others = {
        "R": table.R[events[year]].to_numpy(),
        "W": table.W[events[year]].to_numpy(),
        "section 90": reached(test, old, Choice("section 90", "trees", "words", 0.3), year, rank.TOP),
    }
    for name, other in others.items():
        difference, low, high = explain.paired_difference(chosen[rank.TOP], other, rng)
        passed = f"  BAR {'PASSED' if low > 0 else 'FAILED'}" if name == "R" else ""
        print(f"  minus {name} ({other.mean():.1%}): {difference:+.1f} ({low:+.1f} .. {high:+.1f}){passed}")
    donor_pairs = pairs[year].assign(unit_id=pairs[year].unit_id.map(donors))
    donor_ranking = rank.ranked(candidates, skip_vectors[picked.skip_by], everything, all_scores, picked.limit)
    by_donor = rank.matched(donor_ranking, candidates, donor_pairs, chance_same, rank.TOP)
    print(f"  the same ranking on another device: {rank.per_recall(donor_pairs, by_donor, events[year]).mean():.1%}")


if __name__ == "__main__":
    main()
