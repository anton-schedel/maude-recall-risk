"""Cross-validated test of the reason model (baselines section 92) on the recalls of 2017 and 2018.

Every candidate reason of a listed device gets properties known on the list date; a ranking learned on the devices of
other owners puts the reasons in order. The share of recalls whose reason is among the first 1 to 10 is compared with
simple rules at the same number of reasons. Development numbers, not a final test.

Usage: python -W ignore scripts/prediction/exploratory/101_test_reason.py                     -> bench/test_reason.log
       python -W ignore scripts/prediction/exploratory/101_test_reason.py training 2016 2015  (more training years)
"""

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import lgb  # noqa: E402  (bench loads the library LightGBM needs)
from pred_rules import BENCH_DIR, PRED, day_to_mi, mi_to_day  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
SCORED_DEV = PRED / "exploratory" / "tuned"  # scores and vectors of 98_tune_ranker.py for 2017 and 2018
TRAINING_YEARS = (2016, 2015, 2014)  # training examples only, scored by models that saw earlier recalls only
CLEARANCES = PRED / "exploratory" / "clearances.parquet"
TEXT_SOURCES = ("B", "R", "W", "H")
RECALL_SOURCES = ("own recall", "recall of the product code")
LIKE = (0.5, 0.7)  # cosine of the tuned embeddings from which a report counts as describing the reason
WINDOWS = (3, 6, 12)  # months before the list month
NEAREST = 10  # reports most like a reason, for the mean reranker score
DEPTHS = (1, 2, 3, 4, 5, 7, 10)
MAIN_DEPTH = 3
SKIP_LIMIT = 0.7  # a reason this like a chosen one is skipped (picked in section 91)
FOLDS = 5
SEEDS = (0, 1, 2)
GROUPS: dict[str, list[str]] = {
    "source": [f"is {source}" for source in (*TEXT_SOURCES, *RECALL_SOURCES)] + ["rank"],
    "device": ["n_read", "n_own", "months_since_own", "n_candidates"],
    "cited": ["n_cited", "share_cited", "newest_cited"],
    "wording": ["wording"],
    "recalls": ["age", "like_own", "n_like_own", "like_code", "n_like_code", "like_code_mean", "n_like_code_36m"],
    "counts": ["best", "mean_nearest", "nearest_share"] + [f"share_{limit}" for limit in LIKE],
    "timing": [f"recent_{window}" for window in WINDOWS] + ["growth", "newest_like"],
    "harm": ["harm_like"],
    "reranker": ["score", "score_nearest"],
    "votes": ["like_R", "like_W", "like_H", "n_like_candidates"],
    "clearances": ["months_since_clearance", "clearances_24m"],
}


# ---------------------------------------------------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------------------------------------------------


class Units(NamedTuple):
    """The units of one or two list years with their candidates."""

    units: pd.DataFrame  # res_event_number, unit_id, cohort, history
    candidates: pd.DataFrame  # one row per candidate with its properties, owner and same (it names a recall)
    vectors: np.ndarray  # of the candidates
    same_as: set[tuple[str, str, str]]  # (res_event_number, unit_id, statement) with the same problem


# ---------------------------------------------------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------------------------------------------------


def load_script(name: str, file: str) -> ModuleType:
    """A numbered script as a module (its name cannot be imported directly)."""
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def rows_per_unit(candidates: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per unit the positions of its candidates."""
    return {str(unit_id): np.asarray(rows) for unit_id, rows in candidates.groupby("unit_id").indices.items()}


def statements_per_unit(candidates: pd.DataFrame) -> dict[str, list[str]]:
    """Per unit the statements of its candidates."""
    return {str(unit_id): list(of_unit) for unit_id, of_unit in candidates.groupby("unit_id").statement}


def text_candidates(explain: ModuleType, inputs: pd.DataFrame) -> pd.DataFrame:
    """The statements of the texts: unit_id, source, rank, statement, cited (report numbers of MAUDE)."""
    texts = explain.load_texts()
    batches = pd.read_parquet(explain.BATCHES)
    keys: dict[str, dict[str, str]] = {}
    for unit_id, labels in zip(batches.unit_id, batches.report_keys):
        keys.setdefault(unit_id, {}).update(json.loads(labels))
    short_keys = {unit_id: json.loads(labels) for unit_id, labels in zip(inputs.unit_id, inputs.report_keys)}
    rows = []
    for unit_id in inputs.unit_id:
        listed = [("B", problems) for problems in explain.batch_problems(texts, unit_id)]
        listed += [(source, texts.get((source, unit_id), [])) for source in ("R", "W", "H")]
        for source, problems in listed:
            key_of = short_keys[unit_id] if source in {"R", "H"} else keys.get(unit_id, {})
            for rank, problem in enumerate(problems, start=1):
                cited = [key_of[label] for label in problem["reports"] if label in key_of]
                rows.append((unit_id, source, rank, problem["problem"], cited))
    return pd.DataFrame(rows, columns=["unit_id", "source", "rank", "statement", "cited"])


def load_candidates(explain: ModuleType, reason: ModuleType, inputs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All candidates, and the pairs (res_event_number, unit_id, statement) in which the judge sees the same problem."""
    texts = text_candidates(explain, inputs)
    recalls = pd.read_parquet(reason.RECALL_CANDIDATES).rename(columns={"kind": "source"})
    candidates = pd.concat([texts, recalls], ignore_index=True)
    candidates = candidates.drop_duplicates(["unit_id", "source", "statement"], ignore_index=True)
    labels = {**dict(explain.read_jsonl(explain.judged_path())), **dict(explain.read_jsonl(reason.JUDGED))}
    units = pd.read_parquet(explain.UNITS)[["res_event_number", "unit_id"]]
    pairs = units.merge(candidates[["unit_id", "statement"]].drop_duplicates(), on="unit_id")
    device_of = dict(zip(inputs.unit_id, inputs.device_name))
    pairs["label"] = [
        labels.get(explain.pair_id(event, device_of[unit_id], statement))
        for event, unit_id, statement in zip(pairs.res_event_number, pairs.unit_id, pairs.statement)
    ]
    if pairs.label.isna().any():
        print(f"{int(pairs.label.isna().sum()):,} of {len(pairs):,} pairs have no label and count as no match")
    return candidates, pairs[pairs.label == "SAME_PROBLEM"]


# ---------------------------------------------------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------------------------------------------------


def report_properties(
    likeness: np.ndarray, months: np.ndarray, harm: np.ndarray, scores: np.ndarray, list_mi: int
) -> dict:
    """Counts and timing of the reports like each candidate (likeness: candidates x reports of the unit)."""
    nearest = np.sort(np.argpartition(-likeness, min(NEAREST, likeness.shape[1]) - 1, axis=1)[:, :NEAREST], axis=1)
    like = likeness >= LIKE[0]
    count = like.sum(1)
    values: dict[str, np.ndarray] = {
        "best": likeness.max(1),
        "mean_nearest": np.take_along_axis(likeness, nearest, 1).mean(1),
        "nearest_share": np.bincount(likeness.argmax(0), minlength=len(likeness)) / likeness.shape[1],
        "score_nearest": scores[nearest].mean(1),
        "harm_like": np.where(count > 0, (like & harm).sum(1) / np.maximum(count, 1), np.nan),
        "newest_like": np.where(like, list_mi - months[None, :], 99).min(1),
    }
    for limit in LIKE:
        values[f"share_{limit}"] = (likeness >= limit).mean(1)
    for window in WINDOWS:
        recent = months >= list_mi - window
        values[f"recent_{window}"] = (like & recent).sum(1) / max(1, recent.sum())
    values["growth"] = values["recent_3"] - values["share_0.5"]
    return values


def add_properties(
    candidates: pd.DataFrame, explain: ModuleType, rank: ModuleType, inputs: pd.DataFrame, scored_by: Path
) -> np.ndarray:
    """Add every property except the wording to the candidates and return their vectors."""
    stored = pd.read_parquet(scored_by / "candidate_texts.parquet")
    row_of = {key: row for row, key in enumerate(zip(stored.device, stored.statement))}
    device_of = dict(zip(inputs.unit_id, inputs.device_name))
    rows = [row_of[(device_of[unit_id], text)] for unit_id, text in zip(candidates.unit_id, candidates.statement)]
    vectors = np.load(scored_by / "candidate_texts.npy")[rows]
    seeds = [column for column in stored.columns if column.startswith("score_")]
    candidates["score"] = stored[seeds].mean(axis=1).to_numpy()[rows]

    with np.load(scored_by / "report_vectors.npz") as loaded:
        reports = pd.DataFrame({"unit_id": loaded["unit_id"], "label": loaded["label"]})
        report_vectors = loaded["vectors"].astype(np.float32)
    scored = pd.read_parquet(scored_by / "report_scores.parquet")
    scored["mean_score"] = scored[seeds].mean(axis=1)
    reports["score"] = reports.merge(scored, on=["unit_id", "label"], how="left").mean_score.to_numpy()
    batches = pd.read_parquet(explain.BATCHES)
    facts = rank.report_facts(batches)
    month_of_key = {}
    for unit_id, labels in zip(batches.unit_id, batches.report_keys):
        month_of_key.update({key: facts[unit_id][label][0] for label, key in json.loads(labels).items()})

    recalls = pd.read_parquet(PRED / "recalls.parquet")[["res_event_number", "day_public"]]
    with np.load(scored_by / "vectors_tuned.npz") as loaded:
        reason_vectors = loaded["reasons"]
        assert np.array_equal(loaded["events"], recalls.res_event_number.to_numpy().astype(str))
    recalls["row"] = np.arange(len(recalls))
    row_of_event = dict(zip(recalls.res_event_number, recalls.row))
    codes = pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", "product_code"]].drop_duplicates()
    of_code = {code: rows for code, rows in recalls.merge(codes, on="res_event_number").groupby("product_code")}
    clearances = clearance_days(inputs)

    reports_of = reports.groupby("unit_id").indices
    rows_of = rows_per_unit(candidates)
    columns: dict[str, np.ndarray] = {}

    def put(rows: np.ndarray, values: dict[str, Any]) -> None:
        """Write the values of one unit into the columns."""
        for name, value in values.items():
            columns.setdefault(name, np.full(len(candidates), np.nan))[rows] = value

    for unit in explain.unit_rows(inputs):
        rows = rows_of.get(unit["unit_id"])
        if rows is None:
            continue
        list_mi, list_day = int(unit["list_mi"]), mi_to_day(int(unit["list_mi"]))
        own_vectors, source = vectors[rows], candidates.source.to_numpy()[rows]
        n_read = len(facts.get(unit["unit_id"], {}))
        cited = candidates.cited.to_numpy()[rows]
        n_cited = np.array([len(keys) if isinstance(keys, list) else np.nan for keys in cited])
        ages = [
            [list_mi - month_of_key[key] for key in keys if key in month_of_key] if isinstance(keys, list) else []
            for keys in cited
        ]
        own = [row_of_event[event] for event in json.loads(unit["recall_events"])]
        own_days = recalls.day_public.to_numpy()[own]
        days = clearances.get(unit["unit_id"], np.array([]))
        days = days[days < list_day]
        put(
            rows,
            {
                "n_read": np.log1p(n_read),
                "n_own": len(own),
                "months_since_own": list_mi - day_to_mi(int(own_days.max())) if own else np.nan,
                "n_candidates": len(rows),
                "n_cited": np.log1p(n_cited),
                "share_cited": n_cited / max(1, n_read),
                "newest_cited": [min(age) if age else np.nan for age in ages],
                "months_since_clearance": (list_day - days.max()) / 30.4 if len(days) else np.nan,
                "clearances_24m": int((days >= list_day - 730).sum()),
            },
        )
        among = own_vectors @ own_vectors.T
        np.fill_diagonal(among, 0)
        put(rows, {"n_like_candidates": (among >= SKIP_LIMIT).mean(1)})
        for text in ("R", "W", "H"):
            chosen = np.flatnonzero(source == text)
            put(rows, {f"like_{text}": among[:, chosen].max(1) if len(chosen) else np.nan})
        # earlier recalls, the candidate itself left out
        event_row = np.array([row_of_event.get(event, -1) for event in candidates.earlier_event.to_numpy()[rows]])
        put(
            rows,
            {
                "age": [
                    list_mi - day_to_mi(int(day)) if day > 0 else np.nan
                    for day in candidates.day_public.fillna(0).to_numpy()[rows]
                ]
            },
        )
        for name, earlier in (("own", np.array(own, dtype=int)), ("code", public_rows(of_code, unit, list_day))):
            if not len(earlier):
                continue
            likeness = own_vectors @ reason_vectors[earlier].T
            likeness[event_row[:, None] == earlier[None, :]] = np.nan
            recent = recalls.day_public.to_numpy()[earlier] >= list_day - 1095
            values = {f"like_{name}": np.nanmax(np.c_[likeness, np.zeros(len(rows))], axis=1)}
            values[f"n_like_{name}"] = np.nansum(likeness >= SKIP_LIMIT, axis=1)
            if name == "code":
                values["like_code_mean"] = np.nanmean(np.c_[likeness, np.zeros(len(rows))], axis=1)
                values["n_like_code_36m"] = np.nansum(likeness[:, recent] >= SKIP_LIMIT, axis=1)
            put(rows, values)
        shown = reports_of.get(unit["unit_id"])
        if shown is not None:
            of_unit = facts[unit["unit_id"]]
            known = [of_unit[label] for label in reports.label.to_numpy()[shown]]
            put(
                rows,
                report_properties(
                    own_vectors @ report_vectors[shown].T,
                    np.array([fact[0] for fact in known]),
                    np.array([fact[1] for fact in known]),
                    reports.score.to_numpy()[shown],
                    list_mi,
                ),
            )
    for name, values in columns.items():
        candidates[name] = values
    for source in (*TEXT_SOURCES, *RECALL_SOURCES):
        candidates[f"is {source}"] = (candidates.source == source).astype(int)
    return vectors


def public_rows(of_code: dict[Any, pd.DataFrame], unit: dict[str, Any], list_day: int) -> np.ndarray:
    """Rows of the recalls of the product code that were public before the list date."""
    recalls = of_code.get(unit["product_code"])
    return np.array([], dtype=int) if recalls is None else recalls.row[recalls.day_public < list_day].to_numpy()


def clearance_days(inputs: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per unit the decision days of the clearances and approvals of its boxes."""
    clearances = pd.read_parquet(CLEARANCES, columns=["firm_key", "product_code", "day"])
    parts = []
    for year in sorted(inputs.cohort.unique()):
        boxes = pd.read_parquet(BENCH_DIR / f"box_entries_{year}.parquet")[["firm_key", "product_code", "entry"]]
        units = inputs[inputs.cohort == year][["unit_id", "entry"]]
        parts.append(units.merge(boxes, on="entry").merge(clearances, on=["firm_key", "product_code"]))
    days = pd.concat(parts)
    return {str(unit_id): np.sort(of_unit.to_numpy()) for unit_id, of_unit in days.groupby("unit_id").day}


# ---------------------------------------------------------------------------------------------------------------------
# Learning
# ---------------------------------------------------------------------------------------------------------------------


def word_scores(texts: np.ndarray, same: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Word model: score of `others` learned from `texts`."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english")
    model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(vectorizer.fit_transform(texts), same)
    return model.decision_function(vectorizer.transform(others))


def tree_scores(train: pd.DataFrame, same: np.ndarray, test: pd.DataFrame) -> np.ndarray:
    """Mean probability of small boosted trees over the seeds."""
    scores = np.zeros(len(test))
    for seed in SEEDS:
        model = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.03,
            num_leaves=7,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            random_state=seed,
            n_jobs=8,
            verbose=-1,
        )
        scores += np.asarray(model.fit(train, same).predict_proba(test))[:, 1] / len(SEEDS)
    return scores


def order_of(candidates: pd.DataFrame, vectors: np.ndarray, scores: np.ndarray) -> dict[str, list[str]]:
    """Per unit the statements by score, without those like a better one, at most the deepest depth."""
    chosen: dict[str, list[str]] = {}
    statements = candidates.statement.to_numpy()
    for unit_id, rows in rows_per_unit(candidates).items():
        kept: list[int] = []
        for row in rows[np.argsort(-scores[rows], kind="stable")]:
            if len(kept) == max(DEPTHS):
                break
            if not kept or (vectors[kept] @ vectors[row]).max() < SKIP_LIMIT:
                kept.append(int(row))
        chosen[str(unit_id)] = [statements[row] for row in kept]
    return chosen


def hits(chosen: dict[str, list[str]], units: pd.DataFrame, same_as: set, events: list[str], depth: int) -> np.ndarray:
    """Per recall 1 if one of the first `depth` reasons of a listed entry is its reason."""
    hit = {
        event
        for event, unit_id in zip(units.res_event_number, units.unit_id)
        if any((event, unit_id, statement) in same_as for statement in chosen.get(unit_id, [])[:depth])
    }
    return np.array([int(event in hit) for event in events])


def simple_rules(candidates: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    """The rules without a model: the text R, and the last recall followed by R and then the older recalls."""
    lists = candidates.groupby(["unit_id", "source"]).statement.apply(list).to_dict()
    rules: dict[str, dict[str, list[str]]] = {"R alone": {}, "last recall + R": {}, "earlier recalls": {}}
    for unit_id in candidates.unit_id.unique():
        text, own = lists.get((unit_id, "R"), []), lists.get((unit_id, "own recall"), [])
        rules["R alone"][unit_id] = text
        rules["last recall + R"][unit_id] = own[:1] + text + own[1:]
        rules["earlier recalls"][unit_id] = own
    return rules


def curve_text(chosen: dict[str, list[str]], units: pd.DataFrame, same_as: set, events: list[str]) -> str:
    """The matched share at every depth as text."""
    return "  ".join(f"{depth}: {hits(chosen, units, same_as, events, depth).mean():5.1%}" for depth in DEPTHS)


def load_units(year: int | None) -> Units:
    """The units of a training year, or of 2017 and 2018 (year None), with candidates, properties and labels."""
    os.environ["EXPLAIN_YEARS"] = "" if year is None else str(year)  # read by the scripts when they are loaded
    tag = "" if year is None else f"_{year}"
    explain, reason = load_script(f"explain{tag}", "96_explain.py"), load_script(f"reason{tag}", "100_reason_model.py")
    rank = load_script("rank_problems", "97_rank_problems.py")
    inputs, units = pd.read_parquet(explain.INPUTS), pd.read_parquet(explain.UNITS)
    candidates, same_pairs = load_candidates(explain, reason, inputs)
    scored_by = SCORED_DEV if year is None else SCORED_DEV.with_name(f"scored{tag}")
    vectors = add_properties(candidates, explain, rank, inputs, scored_by)
    same_as = set(zip(same_pairs.res_event_number, same_pairs.unit_id, same_pairs.statement))
    unit_same = {(unit_id, statement) for _, unit_id, statement in same_as}
    candidates["same"] = [int(key in unit_same) for key in zip(candidates.unit_id, candidates.statement)]
    owner_of = dict(zip(inputs.unit_id, inputs.entry.str.split(":", n=1).str[1]))
    candidates["owner"] = candidates.unit_id.map(owner_of)
    return Units(units, candidates, vectors, same_as)


def firm_groups(parts: dict[int | None, Units]) -> list[np.ndarray]:
    """Per part the firm group of every candidate: entries of any year that share a firm key are one group."""
    parent: dict[str, str] = {}

    def root(name: str) -> str:
        """The name that stands for the group of `name`."""
        while parent.setdefault(name, name) != name:
            name = parent[name]
        return name

    groups = []
    entries_of = []
    for part in parts.values():
        entries = part.units[["unit_id", "entry", "cohort"]].drop_duplicates("unit_id")
        keys = pd.concat(
            [
                pd.read_parquet(BENCH_DIR / f"box_entries_{year}.parquet")[["entry", "firm_key"]].assign(cohort=year)
                for year in entries.cohort.unique()
            ]
        )
        for entry, firm_key in entries.merge(keys, on=["entry", "cohort"])[["entry", "firm_key"]].to_numpy():
            parent[root(firm_key)] = root(entry.split(":", 1)[1])
        entries_of.append(dict(zip(entries.unit_id, entries.entry)))
    for part, entry_of in zip(parts.values(), entries_of):
        groups.append(np.array([root(entry_of[unit_id].split(":", 1)[1]) for unit_id in part.candidates.unit_id]))
    return groups


def cross_validated(parts: dict[int | None, Units], features: list[str], sources: tuple[str, ...]) -> np.ndarray:
    """Score of every candidate of 2017 and 2018 from a model that has not seen its owner (folds by owner).

    The candidates of the training years are added to every fold except those of the firms tested in it. Candidates of
    other sources than `sources` are left out (score -1).
    """
    dev = parts[None].candidates
    groups = firm_groups(parts)
    dev_rows = dev.source.isin(sources).to_numpy()
    scores = np.full(len(dev), -1.0)
    for train, test in GroupKFold(FOLDS).split(dev, groups=dev.owner):
        train, test = train[dev_rows[train]], test[dev_rows[test]]
        tested = set(groups[0][test])
        tables = [dev.iloc[train]]
        for part, group in zip(list(parts.values())[1:], groups[1:]):
            usable = part.candidates.source.isin(sources).to_numpy() & ~np.isin(group, list(tested))
            tables.append(part.candidates[usable])
        table = pd.concat(tables, ignore_index=True)
        same, statements, owner = table.same.to_numpy(), table.statement.to_numpy(), table.owner.to_numpy()
        table["wording"] = 0.0
        for fit, held in GroupKFold(FOLDS).split(table, groups=owner):
            table.loc[held, "wording"] = word_scores(statements[fit], same[fit], statements[held])
        tested_table = dev.iloc[test].assign(wording=word_scores(statements, same, dev.statement.to_numpy()[test]))
        scores[test] = tree_scores(table[features], same, tested_table[features])
    return scores


def print_candidates(dev: Units, events: list[str]) -> None:
    """How often the reason is among the candidates, and the curves of the simple rules."""
    print(f"recalls {len(events):,}, candidates {len(dev.candidates):,}, matching {dev.candidates.same.mean():.1%}")
    everything = statements_per_unit(dev.candidates)
    print(f"among all candidates: {hits(everything, dev.units, dev.same_as, events, 10_000).mean():.1%}")
    for source in (*TEXT_SOURCES, *RECALL_SOURCES):
        of_source = statements_per_unit(dev.candidates[dev.candidates.source == source])
        print(f"  {source:28s} {hits(of_source, dev.units, dev.same_as, events, 10_000).mean():.1%}")
    print("\nMatched by number of reasons")
    for name, chosen in simple_rules(dev.candidates).items():
        print(f"  {name:28s} {curve_text(chosen, dev.units, dev.same_as, events)}")
    drawn = order_of(dev.candidates, dev.vectors, np.random.default_rng(0).random(len(dev.candidates)))
    print(f"  {'at random':28s} {curve_text(drawn, dev.units, dev.same_as, events)}", flush=True)


def print_against(chosen: dict[str, list[str]], other: dict[str, list[str]], dev: Units, events: list[str]) -> None:
    """Difference of two orders for 1 to 5 reasons with its interval."""
    explain, rng = sys.modules["explain"], np.random.default_rng(0)
    for depth in DEPTHS[:5]:
        a, b = (hits(order, dev.units, dev.same_as, events, depth) for order in (chosen, other))
        difference, low, high = explain.paired_difference(a, b, rng)
        print(f"    {depth} reasons: {difference:+.1f} ({low:+.1f} .. {high:+.1f})", flush=True)


def main() -> None:
    """Without arguments what every group of properties adds; `training <years>` what more training recalls add."""
    every = [feature for features in GROUPS.values() for feature in features]
    sources = (*TEXT_SOURCES, *RECALL_SOURCES)
    parts: dict[int | None, Units] = {None: load_units(None)}
    dev = parts[None]
    events = list(dev.units.res_event_number.unique())

    def curve(chosen: dict[str, list[str]]) -> str:
        """The matched share at every depth."""
        return curve_text(chosen, dev.units, dev.same_as, events)

    def order(used: dict[int | None, Units], features: list[str], kept: tuple[str, ...]) -> dict[str, list[str]]:
        """The cross-validated order of the reasons of the kept sources."""
        rows = np.flatnonzero(dev.candidates.source.isin(kept))
        scores = cross_validated(used, features, kept)[rows]
        return order_of(dev.candidates.iloc[rows].reset_index(drop=True), dev.vectors[rows], scores)

    alone = order(parts, every, sources)
    rule = simple_rules(dev.candidates)["last recall + R"]
    if sys.argv[1:2] == ["training"]:
        more = parts | {int(year): load_units(int(year)) for year in sys.argv[2:]}
        n_recalls = sum(part.units.res_event_number.nunique() for part in more.values())
        chosen = order(more, every, sources)
        print(f"  {'2017 + 2018 only':28s} {curve(alone)}")
        print(f"  {'+ ' + ' '.join(sys.argv[2:]):28s} {curve(chosen)}   ({n_recalls:,} recalls)")
        print("  minus 2017 + 2018 only")
        print_against(chosen, alone, dev, events)
        print("  minus last recall + R")
        print_against(chosen, rule, dev, events)
        return
    print_candidates(dev, events)
    print(f"  {'MODEL':28s} {curve(alone)}\n  minus last recall + R", flush=True)
    print_against(alone, rule, dev, events)
    print("\nWithout one group")
    for group in GROUPS:
        features = [feature for name, listed in GROUPS.items() if name != group for feature in listed]
        print(f"  {group:28s} {curve(order(parts, features, sources))}", flush=True)
    for source in RECALL_SOURCES:
        print(f"  no {source:25s} {curve(order(parts, every, tuple(x for x in sources if x != source)))}", flush=True)


if __name__ == "__main__":
    main()
