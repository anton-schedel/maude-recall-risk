#!/usr/bin/env python3
"""Gold set agreement: the human annotators, Claude Opus 5.5 and the two judges compared with each other, question by
question, at three levels of strictness (decided with the supervisor, 2026-12-14: neighbouring labels such as
UNRELATED / UNCLEAR or RELATED_PROBLEM / SAME_PROBLEM are not the same kind of disagreement as UNRELATED /
SAME_PROBLEM).

Each answer is put on an ordered scale of three levels (LEVELS below). Per pair of readers:
  exact       same original label
  one step    the two levels differ by at most one (only opposite ends count as disagreement)
  lenient     both at level >= 1 or both at level 0   (problem: connected or not; device: same line or not)
  strict      both at level 2 or both below           (problem: SAME_PROBLEM or not; the definition of a confirmed
                                                       warning)
with Cohen's kappa for the two cuts and the linear weighted kappa for the three levels. Then the problem question by
judge verdict (both / one / no judge SAME_PROBLEM) against what the humans and Opus say.

Reliability and the formal test, as fixed in the annotation protocol (methodology document, D5):
  Krippendorff's alpha (Krippendorff 2011)  between the humans and over all readers, nominal on the original labels and
                                            ordinal on the three levels; 90% interval from a bootstrap over pairs
  alt-test (Calderon, Reichart & Dror 2025) per model and per human left out: on how many pairs does the model agree
                                            with the other human at least as well as the left-out human does (rho_f
                                            against rho_h); H0: rho_f <= rho_h - epsilon, paired t-test on W_h - W_f,
                                            Benjamini-Yekutieli correction (q 0.05), winning rate omega = share of
                                            humans with H0 rejected, pass at omega >= 0.5. The paper asks for at least
                                            three annotators; with two the test is defined but only compares the model
                                            with each of them.

Input: data/gold/<set>/<set>_key.csv (judges), <set>_human_answers.csv (15), <set>_opus55.jsonl (14 with SET, MODEL).
Output: data/gold/<set>/<set>_agreement.txt, <set>_agreement_<question>.csv (long table), <set>_alt_test.csv,
        <set>_agreement_problem.png
Usage: .venv/bin/python scripts/linking/18_gold_agreement.py [g2]"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import ROOT  # noqa: E402

type AltTestRow = tuple[str, float, float, float]  # the human left out, rho_f, rho_h, p value

SET = sys.argv[1] if len(sys.argv) > 1 else "g2"
GOLD_DIR = ROOT / "data" / "gold" / SET
QUESTIONS = {"q1": "device_match", "q2": "problem_match", "q3": "known_recall", "q4": "recall_response"}
LEVELS = {
    "device_match": {
        "DIFFERENT_FIRM": 0,
        "UNCLEAR": 0,
        "SAME_FIRM_OTHER_PRODUCT": 0,
        "SAME_FAMILY": 1,
        "SAME_PRODUCT": 2,
    },
    "problem_match": {"UNRELATED": 0, "UNCLEAR": 0, "RELATED_PROBLEM": 1, "SAME_PROBLEM": 2},
}
MEASURES = ["exact", "one step", "lenient", "strict", "kappa weighted", "kappa lenient", "kappa strict"]
MODEL_READERS = ["Opus", "Qwen", "Gemma"]
JUDGE_VERDICTS = ["both judges SAME", "one judge SAME", "no judge SAME"]
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261214
ALT_TEST_EPSILONS = (0.2, 0.15, 0.1)
FALSE_DISCOVERY_RATE = 0.05  # q of the Benjamini-Yekutieli correction
HEAT_COLOURS = ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be"]
FIGURE_PANELS = [
    ("exact", "Same label"),
    ("lenient", "Same side: connected or not"),
    ("one step", "At most one step apart"),
]
WHITE_TEXT_FROM = 78  # agreement in % from which a cell is dark enough for white text


@dataclass
class GoldSet:
    """The answers of every reader to one gold set."""

    key: pd.DataFrame  # one row per pair with the two judges' answers, indexed by gid
    human_answers: pd.DataFrame  # one row per pair and annotator
    opus: pd.DataFrame  # the answers of Opus, indexed by gid
    humans: list[str]
    readers: list[str]  # the humans, then Opus and the two judges


@dataclass
class QuestionTables:
    """One graded question: what every reader answered, and how the readers agree."""

    labels: pd.DataFrame  # pairs x readers, original labels
    levels: pd.DataFrame  # pairs x readers, the labels on the three levels
    pairwise: pd.DataFrame  # one row per pair of readers with every measure


@dataclass
class Transcript:
    """The printed lines, kept so that they can also be written to the text file."""

    lines: list[str] = field(default_factory=list)

    def say(self, *parts: object) -> None:
        """Print one line and keep it."""
        line = " ".join(str(part) for part in parts)
        print(line)
        self.lines.append(line)


def load_gold_set() -> GoldSet:
    """Read the key with the judges' answers, the human answers and the answers of Opus."""
    key = pd.read_csv(GOLD_DIR / f"{SET}_key.csv", dtype=str, keep_default_na=False).set_index("gid")
    human_answers = pd.read_csv(GOLD_DIR / f"{SET}_human_answers.csv", dtype=str, keep_default_na=False)
    opus_records = map(json.loads, (GOLD_DIR / f"{SET}_opus55.jsonl").open())
    opus = pd.DataFrame([{"gid": record["gid"], **(record["answer"] or {})} for record in opus_records])
    humans = sorted(human_answers.annotator.unique())
    return GoldSet(key, human_answers, opus.set_index("gid"), humans, humans + MODEL_READERS)


def answers(gold: GoldSet, question: str) -> pd.DataFrame:
    """Return the answers to one question (q1 .. q4) as a table pairs x readers."""
    name = QUESTIONS[question]
    by_human = {
        human: gold.human_answers[gold.human_answers.annotator == human].set_index("gid")[question]
        for human in gold.humans
    }
    table = pd.DataFrame(
        {
            **by_human,
            "Opus": gold.opus[name].astype(str),
            "Qwen": gold.key[name + "_qwen"],
            "Gemma": gold.key[name + "_gemma"],
        }
    ).loc[gold.key.index]
    assert not (table == "").any().any(), f"{question}: missing answers"
    return table


def kappa(a: pd.Series, b: pd.Series) -> float:
    """Cohen's kappa of two yes/no columns; 1 if they are equal, nan if both are constant."""
    if a.equals(b):
        return 1.0
    return float(cohen_kappa_score(a, b)) if a.nunique() + b.nunique() > 2 else float("nan")


def pairwise(labels: pd.DataFrame, levels: pd.DataFrame, readers: list[str]) -> pd.DataFrame:
    """Compute every agreement measure for every pair of readers (both orders and each reader with itself)."""
    rows = []
    for a in readers:
        for b in readers:
            distance = (levels[a] - levels[b]).abs()
            rows.append(
                {
                    "reader_a": a,
                    "reader_b": b,
                    "exact": (labels[a] == labels[b]).mean(),
                    "one step": (distance <= 1).mean(),
                    "lenient": ((levels[a] >= 1) == (levels[b] >= 1)).mean(),
                    "strict": ((levels[a] == 2) == (levels[b] == 2)).mean(),
                    "opposite ends": int((distance == 2).sum()),
                    "kappa weighted": cohen_kappa_score(levels[a], levels[b], weights="linear") if a != b else 1.0,
                    "kappa lenient": kappa(levels[a] >= 1, levels[b] >= 1),
                    "kappa strict": kappa(levels[a] == 2, levels[b] == 2),
                }
            )
    return pd.DataFrame(rows)


def matrix(pairs: pd.DataFrame, measure: str, readers: list[str], percent: bool = True) -> pd.DataFrame:
    """Lay one measure out as a table reader x reader, as whole percent or rounded to two digits."""
    square = pairs.pivot(index="reader_a", columns="reader_b", values=measure).loc[readers, readers]
    return (100 * square).round().astype(int) if percent else square.round(2)


def on_three_levels(labels: pd.DataFrame, name: str) -> pd.DataFrame:
    """Put the original labels of one graded question on its three levels."""
    return labels.apply(lambda column: column.map(LEVELS[name]))


def graded_questions(gold: GoldSet, transcript: Transcript) -> dict[str, QuestionTables]:
    """Report the two questions with three levels (problem, device) and write their long tables."""
    tables = {}
    for question in ("q2", "q1"):
        name = QUESTIONS[question]
        labels = answers(gold, question)
        levels = on_three_levels(labels, name)
        pairs = pairwise(labels, levels, gold.readers)
        pairs.to_csv(GOLD_DIR / f"{SET}_agreement_{name}.csv", index=False)
        tables[name] = QuestionTables(labels, levels, pairs)
        transcript.say(f"\n===== {name}: levels {LEVELS[name]}")
        label_counts = labels.apply(lambda column: column.value_counts()).fillna(0).astype(int)
        transcript.say("labels given:\n" + label_counts.to_string())
        for measure in MEASURES:
            percent = "kappa" not in measure
            heading = f"\n{measure}" + (" (% of pairs)" if percent else "")
            transcript.say(heading + "\n" + matrix(pairs, measure, gold.readers, percent).to_string())
        opposite_ends = matrix(pairs, "opposite ends", gold.readers, False).astype(int)
        transcript.say("\nopposite ends (number of pairs)\n" + opposite_ends.to_string())
    return tables


def yes_no_questions(gold: GoldSet, transcript: Transcript) -> None:
    """Report the two questions with two levels only: an earlier recall named / a recall response, or not."""
    readers = gold.readers
    for question in ("q3", "q4"):
        name = QUESTIONS[question]
        labels = answers(gold, question)
        if question == "q3":
            yes = labels.apply(lambda column: column.str.match(r"\d"))
        else:
            yes = labels.apply(lambda column: column == "YES")
        transcript.say(f"\n===== {name}: {'an earlier recall is named' if question == 'q3' else 'YES'} or not")
        transcript.say("readers saying yes: " + ", ".join(f"{reader} {int(yes[reader].sum())}" for reader in readers))
        agreement = pd.DataFrame({a: {b: round(100 * (yes[a] == yes[b]).mean()) for b in readers} for a in readers})
        transcript.say("agreement (% of pairs)\n" + agreement.loc[readers, readers].to_string())


def human_share_labels(count: pd.Series, word: str, n_humans: int) -> pd.Series:
    """Turn the number of humans giving an answer into 'all humans ..', 'some humans ..' or 'no human ..'."""

    def label(value: int) -> str:
        if value == n_humans:
            return f"all humans {word}"
        return f"no human {word}" if value == 0 else f"some humans {word}"

    return count.map(label)


def problem_by_judge_verdict(gold: GoldSet, problem: QuestionTables, transcript: Transcript) -> None:
    """Cross the judges' verdict on the problem question with what each human and Opus answered."""
    levels, humans = problem.levels, gold.humans
    both_same = (levels.Qwen == 2) & (levels.Gemma == 2)
    one_same = (levels.Qwen == 2) | (levels.Gemma == 2)
    judges = pd.Series(
        np.select([both_same, one_same], ["both judges SAME", "one judge SAME"], "no judge SAME"),
        index=levels.index,
        name="judges",
    )

    def by_verdict(answer: pd.Series) -> str:
        return pd.crosstab(judges, answer).reindex(JUDGE_VERDICTS).fillna(0).astype(int).to_string()

    transcript.say("\n===== problem_match by judge verdict (number of pairs)")
    for reader in [*humans, "Opus"]:
        transcript.say(f"\n{reader}\n" + by_verdict(problem.labels[reader]))
    if len(humans) >= 2:
        n_connected = (levels[humans] >= 1).sum(axis=1)
        n_same = (levels[humans] == 2).sum(axis=1)
        transcript.say(
            "\nhumans, lenient (connected = RELATED_PROBLEM or SAME_PROBLEM)\n"
            + by_verdict(human_share_labels(n_connected, "connected", len(humans)))
        )
        transcript.say(
            "\nhumans, strict (SAME_PROBLEM)\n" + by_verdict(human_share_labels(n_same, "SAME", len(humans)))
        )


def kripp(ratings: pd.DataFrame, ordinal: bool) -> float:
    """Krippendorff's alpha for complete data; ratings: pairs x readers, values = categories (ordinal: sortable)."""
    categories = sorted(pd.unique(ratings.to_numpy().ravel()))
    position = {category: i for i, category in enumerate(categories)}
    coded = np.vectorize(position.get)(ratings.to_numpy())
    n_readers, n_categories = coded.shape[1], len(categories)
    # pairs x categories: how many readers gave the category
    counts = np.stack([(coded == c).sum(axis=1) for c in range(n_categories)], axis=1).astype(float)
    coincidence = (counts.T @ counts - np.diag(counts.sum(axis=0))) / (n_readers - 1)
    n_c = coincidence.sum(axis=1)
    n = n_c.sum()
    if ordinal:
        cum = np.cumsum(n_c)
        distance = np.array(
            [
                [
                    (cum[max(a, b)] - cum[min(a, b)] + n_c[min(a, b)] - (n_c[a] + n_c[b]) / 2) ** 2 if a != b else 0.0
                    for b in range(n_categories)
                ]
                for a in range(n_categories)
            ]
        )
    else:
        distance = 1.0 - np.eye(n_categories)
    expected = (np.outer(n_c, n_c) * distance).sum() / (n - 1)
    return float("nan") if expected == 0 else 1 - (coincidence * distance).sum() / expected


def alpha_ci(ratings: pd.DataFrame, ordinal: bool, draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED) -> str:
    """Return alpha with its 90% interval from a bootstrap over pairs, as text."""
    rng = np.random.default_rng(seed)
    resampled = [kripp(ratings.iloc[rng.integers(0, len(ratings), len(ratings))], ordinal) for _ in range(draws)]
    low, high = np.nanpercentile(resampled, [5, 95])
    return f"{kripp(ratings, ordinal):.2f} ({low:.2f} .. {high:.2f})"


def alt_test(model: pd.Series, human_ratings: pd.DataFrame, epsilon: float) -> tuple[list[AltTestRow], float]:
    """Run the alt-test of one model against the humans (same coding).

    Returns rho_f, rho_h and p per human left out, and the winning rate omega.
    """
    results = []
    for left_out in human_ratings.columns:
        others = human_ratings.drop(columns=left_out)
        score_model = others.eq(model, axis=0).mean(axis=1)  # share of the other humans the model matches (ACC)
        score_human = others.eq(human_ratings[left_out], axis=0).mean(axis=1)
        win_model = (score_model >= score_human).astype(float)
        win_human = (score_human >= score_model).astype(float)
        difference = win_human - win_model
        spread = difference.std(ddof=1)
        if spread > 0:
            t = (difference.mean() - epsilon) / (spread / np.sqrt(len(difference)))
        else:
            t = -np.inf if difference.mean() < epsilon else np.inf
        p_value = float(stats.t.cdf(t, len(difference) - 1))
        results.append((left_out, win_model.mean(), win_human.mean(), p_value))
    p_sorted = sorted(result[3] for result in results)
    n_tests = len(p_sorted)
    harmonic = sum(1 / x for x in range(1, n_tests + 1))
    thresholds = [(i + 1) / n_tests * FALSE_DISCOVERY_RATE / harmonic for i in range(n_tests)]
    cut = max([p_sorted[i] for i in range(n_tests) if p_sorted[i] <= thresholds[i]], default=-1)
    return results, float(np.mean([result[3] <= cut for result in results]))


def alpha_table(gold: GoldSet, tables: dict[str, QuestionTables], transcript: Transcript) -> None:
    """Report Krippendorff's alpha per question and group of readers, in four codings."""
    humans = gold.humans
    reader_groups = [
        ("humans", humans),
        ("humans + Opus", [*humans, "Opus"]),
        ("humans + Qwen", [*humans, "Qwen"]),
        ("humans + Gemma", [*humans, "Gemma"]),
        ("judges", ["Qwen", "Gemma"]),
        ("all readers", gold.readers),
    ]
    transcript.say("\n===== Krippendorff's alpha, 90% interval (bootstrap over pairs)")
    rows = []
    for name, question in tables.items():
        for group, columns in reader_groups:
            labels, levels = question.labels[columns], question.levels[columns]
            rows.append(
                {
                    "question": name,
                    "readers": group,
                    "nominal, original labels": alpha_ci(labels, False),
                    "ordinal, three levels": alpha_ci(levels, True),
                    "lenient cut": alpha_ci(levels >= 1, False),
                    "strict cut": alpha_ci(levels == 2, False),
                }
            )
    transcript.say(pd.DataFrame(rows).to_string(index=False))


def alt_test_table(gold: GoldSet, tables: dict[str, QuestionTables], transcript: Transcript) -> None:
    """Run the alt-test per question, coding and model, write the table and report it without the p values."""
    humans = gold.humans
    note = " (the paper asks for at least three: read as a comparison with each human, not as the formal gate)"
    transcript.say(
        f"\n===== alt-test (Calderon et al. 2025) with {len(humans)} human annotators"
        + (note if len(humans) < 3 else "")
    )
    rows = []
    for name, question in tables.items():
        levels = question.levels
        codings = {
            "original labels": question.labels,
            "three levels": levels,
            "lenient cut": levels >= 1,
            "strict cut": levels == 2,
        }
        for coding_name, coding in codings.items():
            models = {reader: coding[reader] for reader in MODEL_READERS}
            if coding_name == "strict cut":
                models["both judges same"] = coding["Qwen"] & coding["Gemma"]
            if coding_name == "lenient cut":  # the judges' strict verdict read as the humans' "connected"
                models["both judges same, as connected"] = (levels["Qwen"] == 2) & (levels["Gemma"] == 2)
            for model_name, model_answers in models.items():
                row: dict[str, object] = {"question": name, "coding": coding_name, "model": model_name}
                for epsilon in ALT_TEST_EPSILONS:
                    results, omega = alt_test(model_answers, coding[humans], epsilon)
                    if epsilon == 0.2:
                        row["rho (advantage prob.)"] = round(float(np.mean([result[1] for result in results])), 2)
                        for left_out, rho_f, rho_h, _ in results:
                            row[f"without {left_out}: rho_f / rho_h"] = f"{rho_f:.2f} / {rho_h:.2f}"
                    row[f"omega eps {epsilon}"] = omega
                    row[f"p eps {epsilon}"] = " ".join(f"{result[3]:.3f}" for result in results)
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(GOLD_DIR / f"{SET}_alt_test.csv", index=False)
    p_columns = [column for column in table.columns if column.startswith("p eps")]
    transcript.say(table.drop(columns=p_columns).to_string(index=False))


def agreement_figure(gold: GoldSet, pairs: pd.DataFrame) -> None:
    """Draw the problem question, reader by reader, at three levels of strictness.

    One sequential hue, the value in every cell.
    """
    plt.switch_backend("Agg")
    readers = gold.readers
    n = len(readers)
    colour_map = LinearSegmentedColormap.from_list("blue", HEAT_COLOURS)
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.9), constrained_layout=True)
    for axis, (measure, title) in zip(axes, FIGURE_PANELS):
        values = matrix(pairs, measure, readers).to_numpy()
        axis.imshow(np.where(np.eye(n, dtype=bool), np.nan, values), cmap=colour_map, vmin=20, vmax=100)
        for i in range(n):
            for j in range(n):
                if i != j:
                    colour = "white" if values[i, j] >= WHITE_TEXT_FROM else "#1f2933"
                    axis.text(j, i, f"{values[i, j]}", ha="center", va="center", fontsize=12, color=colour)
        axis.set_xticks(range(n), readers, fontsize=10.5)
        axis.set_yticks(range(n), readers, fontsize=10.5)
        axis.xaxis.tick_top()
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_xticks(np.arange(-0.5, n), minor=True)
        axis.set_yticks(np.arange(-0.5, n), minor=True)
        axis.grid(which="minor", color="white", linewidth=2)
        axis.tick_params(which="minor", length=0)
        axis.set_xlabel(title, fontsize=12, labelpad=10)
    figure.suptitle(
        f"Does the report describe the recall's problem? Agreement between readers, % of {len(gold.key)} pairs",
        fontsize=13,
        x=0.01,
        ha="left",
    )
    figure.savefig(GOLD_DIR / f"{SET}_agreement_problem.png", dpi=180, facecolor="white")


def main() -> None:
    """Compare the readers question by question, write the text, the tables and the figure."""
    gold = load_gold_set()
    transcript = Transcript()
    transcript.say(f"gold set {SET}: {len(gold.key)} pairs, readers {', '.join(gold.readers)}")
    tables = graded_questions(gold, transcript)
    yes_no_questions(gold, transcript)
    problem_by_judge_verdict(gold, tables["problem_match"], transcript)
    if len(gold.humans) >= 2:
        alpha_table(gold, tables, transcript)
        alt_test_table(gold, tables, transcript)
    (GOLD_DIR / f"{SET}_agreement.txt").write_text("\n".join(transcript.lines) + "\n", encoding="utf-8")
    agreement_figure(gold, tables["problem_match"].pairwise)
    print(f"-> {GOLD_DIR / f'{SET}_agreement.txt'}, {SET}_agreement_<question>.csv, {SET}_agreement_problem.png")


if __name__ == "__main__":
    main()
