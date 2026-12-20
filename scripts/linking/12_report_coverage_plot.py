#!/usr/bin/env python3
"""Report-side view of the identifier layer, per year of receipt: what can potentially be linked?

IDENTIFIER-ONLY, one class per report, no text model involved (the MiniLM attribution of 05 SET=report_sample stays
documented in docs/report-coverage-2026-09-14.md §5 as a stage-1 experiment; the LLM reader turns the contested bar
into verdicts later, on the same sample):
  echo_named      the report names an earlier recall of its device (correction number or text): recall-driven
                  reporting, removed from the early-warning population
  clean_T1..T4    shares an identifier with a recall of the device initiated 0-36 months AFTER receipt and has NO
                  recall of the device in the 60 months before (v7): the early-warning candidates, by most specific tier
  contested       a recall ahead (T1-T4) AND an earlier recall of the device (not named): potentially linkable, but
                  the reader has to rule out echo first
  no_forward      no firm-level identifier link to any recall in the next 36 months (earlier recall only, category
                  only, or nothing): nothing to link to, whatever the past
Shares come from the stratified report sample (50k per receipt year, 03 PAIRS_SAMPLE) scaled to the year totals of
the full coverage run (03 DIRECTION=report). Two panels, one x-axis (years):
  top     reports per year (millions), stacked by class; censored years (36-month follow-up incomplete at the
          2026-08-31 freeze) hatched
  bottom  share of the year's reports: clean T1, T1-T2, T1-T3, T1-T4 (blue), contested (steel), echo named (orange)

Output: docs/figures/report_coverage_by_year.png (+ .svg); the numbers as a table in the console.

Second figure (2026-09-23, author: "only earlier, earlier and forward, only forward, nothing"): the recall context of
every report: named echo taken out first (decided by the correction number), then four classes from the two windows,
no tiers:
  echo, named              the report carries the correction number of an earlier recall (or names it): removed
  only earlier recall      a recall of the device in the 60 months before receipt, none in the 36 months after
  earlier and ahead        both: the reader has to rule out echo before the report can count as a warning
  only recall ahead        a recall in the 36 months after and none before: clean early-warning candidates
  nothing                  no recall of the device in either window
Output: docs/figures/report_recall_context_by_year.png (+ .svg), 100%-stacked columns per year plus a weighted
"2013 to Aug 2023" pooled column (every report with complete follow-up); years with >50% censored reports hatched.

Third figure (2026-09-30): the same context RESOLVED by the reader (08 --set core_t1t3): the two candidate classes are
split into confirmed warning / repeat problem / echo by text / unrelated from the strict verdicts of both models, per
year and class, using the reports whose pairs are all judged; T4-only candidates shown separately (judged later).
Re-run at the end of the run for the final version. Output: docs/figures/report_recall_context_resolved_by_year.png.
Run: .venv/bin/python scripts/linking/12_report_coverage_plot.py
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import LINK, ROOT  # noqa: E402

type Colour = str
type LineLabel = tuple[float, str, Colour]  # value at the anchor year, text, colour of the line

CAND = LINK / "candidates"
FIGURES = ROOT / "docs" / "figures"
FIRST_YEAR, LAST_YEAR = 2013, 2026
LAST_POOLED_YEAR = 2023  # the pooled column holds reports with complete follow-up: received up to Aug 2023
LOOK_BACK_EMPTY_UNTIL = 2014  # recall events start in 2013, so no earlier recall can be found in 2013-2014
FORWARD_TIERS = ["T1", "T2", "T3", "T4"]
EPOCH_ORDINAL = 719163  # day number of 1970-01-01
SAMPLE_COLUMNS = [
    "mdr_report_key",
    "year",
    "in_pop",
    "censored",
    "exposed",
    "fwd_any",
    "tier_forward",
    "hard_echo",
    "n_prior",
    "n_forward",
]
COVERAGE_COLUMNS = ["year", "exposed", "best_tier", "censored", "hard_echo"]

# ---- look of all figures
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
PLOT_STYLE = {
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.titlecolor": INK,
}
BAR_WIDTH = 0.72
POOLED_LABEL = "pooled\n2013-8/2023"
POOLED_GAP = 0.6  # gap before the summary column
CENSORED_HATCH = "///"
LOOK_BACK_HATCH = "\\\\\\"

# ---- first figure: one class per report, by tier
SEGMENTS = ["echo_named", "clean_T1", "clean_T2", "clean_T3", "clean_T4", "contested", "no_forward"]
SEGMENT_LABELS = {
    "echo_named": "echo: the report names an earlier recall of its device (removed)",
    "clean_T1": "recall ahead, T1 exact product, no earlier recall",
    "clean_T2": "recall ahead, T2 product family, no earlier recall",
    "clean_T3": "recall ahead, T3 device line, no earlier recall",
    "clean_T4": "recall ahead, T4 firm + category, no earlier recall",
    "contested": "recall ahead (T1-T4) but also an earlier recall of the device: reader must rule out echo",
    "no_forward": "no recall of the device in the next 36 months",
}
# orange = removed; blue ordinal ramp = clean candidates by tier (validated ramp); steel = contested candidates;
# gray = nothing ahead
SEGMENT_COLOURS = {
    "echo_named": "#9a3412",
    "clean_T1": "#104281",
    "clean_T2": "#256abf",
    "clean_T3": "#5598e7",
    "clean_T4": "#86b6ef",
    "contested": "#a9b4c2",
    "no_forward": "#e1e0d9",
}
CUMULATIVE_LINE_COLOURS = {
    "T1": SEGMENT_COLOURS["clean_T1"],
    "T1-T2": SEGMENT_COLOURS["clean_T2"],
    "T1-T3": SEGMENT_COLOURS["clean_T3"],
    "T1-T4": "#2a78d6",
}
CONTESTED_LINE_COLOUR = "#6f7d8f"

# ---- second figure: the recall context of every report
CONTEXTS = ["only_ahead", "both", "only_earlier", "echo_named", "nothing"]
CONTEXT_LABELS = {
    "only_ahead": "only a recall ahead (36 months after receipt): clean early-warning candidates",
    "both": "earlier recall and recall ahead, not named: the reader must rule out echo first",
    "only_earlier": "only an earlier recall of the device (60 months before), not named: echo or noise",
    "echo_named": "echo, named: the report carries the earlier recall's correction number (decided, removed)",
    "nothing": "no recall of the device in either window",
}
# blue = clean candidates, steel = both, warm brown = history only, dark orange = named echo (as in figure 1),
# light gray = nothing
CONTEXT_COLOURS = {
    "only_ahead": "#256abf",
    "both": "#a9b4c2",
    "only_earlier": "#c9835a",
    "echo_named": "#9a3412",
    "nothing": "#e1e0d9",
}
MEDIAN_ROW_NAMES = {
    "only_ahead": "median recalls ahead",
    "both": "median ahead / earlier",
    "only_earlier": "median earlier recalls",
    "echo_named": "median ahead / earlier",
}

# ---- third figure: the candidate classes resolved by the reader
JUDGE_MODELS = ("qwen3_8_flash_next_awq_int4", "gemma_4_31b_it")
JUDGE_RESULTS = {model: CAND / f"judge_results_core_t1t3__{model}__compact.jsonl" for model in JUDGE_MODELS}
NOT_ATTRIBUTED = ["NONE", "UNCLEAR"]
RESOLVED = ["warning", "repeat", "echo_text", "unrelated"]
RESOLVED_COLOURS = {"warning": "#104281", "repeat": "#5598e7", "echo_text": "#eb6834", "unrelated": "#a9b4c2"}
RESOLVED_LABELS = {
    "warning": "confirmed warning: same problem as the recall ahead, not an earlier recall's (both models)",
    "repeat": "same problem, but a repeat of an earlier recall of the device",
    "echo_text": "echo by text: the report describes an earlier recall, not the recall ahead",
    "unrelated": "candidate, but the text is about neither recall",
}
OTHER_COLOURS = {"t4_only": "#c9d1db", "only_earlier": "#c9835a", "echo_named": "#9a3412", "nothing": "#e1e0d9"}
OTHER_LABELS = {
    "t4_only": "candidates are T4 (firm + category) only: judged later",
    "only_earlier": "only an earlier recall of the device, not named: echo or noise",
    "echo_named": "echo, named: the report carries the earlier recall's correction number",
    "nothing": "no recall of the device in either window",
}
PENDING_LABEL = "candidate, verdict pending (run in progress)"
PENDING_COLOUR = "#f1efe9"
INK_ON = {
    "context": ("nothing", "both"),  # classes light enough for dark numbers; the others get white
    "resolved": ("nothing", "unrelated", "t4_only", "pending"),
}


@dataclass
class YearView:
    """The class shares of the report sample per year of receipt, and what every figure needs from them."""

    shares: pd.DataFrame  # one row per year: reports, censored_pct, share of every class of figure 1 in %
    years: np.ndarray
    totals: dict[int, int]  # reports per year in the full coverage run
    mostly_censored: np.ndarray  # per year: more than half of the reports without complete follow-up
    first_mostly_censored: int | None


@dataclass
class ReportVerdicts:
    """The reader's verdicts of the core_t1t3 run, one row per report whose pairs are all judged."""

    per_report: pd.DataFrame  # year, h (has an earlier recall), v (warning / repeat / echo_text / unrelated)
    by_year_and_history: pd.DataFrame  # verdict shares per year x history
    pooled: pd.DataFrame  # the reports received up to LAST_POOLED_YEAR
    pooled_by_history: pd.DataFrame
    judged_share_by_year: pd.Series  # share of the run's reports that is fully judged
    run_report_years: pd.Series  # year of every report of the run


# ---------------------------------------------------------------------------------------------------------- inputs


def load_sample() -> pd.DataFrame:
    """Read the stratified report sample (population only) and give every report its class of figure 1."""
    sample = pd.read_parquet(CAND / "report_attribution_sample.parquet", columns=SAMPLE_COLUMNS)
    sample = sample[sample.in_pop].copy()
    hard = sample.hard_echo.fillna(False).to_numpy()
    forward_tier = ("clean_" + sample.tier_forward.fillna("none")).to_numpy()
    exposed, forward = sample.exposed.to_numpy(), sample.fwd_any.to_numpy()
    sample["cls"] = np.select(
        [hard, ~exposed & forward, exposed & forward], ["echo_named", forward_tier, "contested"], default="no_forward"
    )
    return sample


def load_year_totals() -> dict[int, int]:
    """Read the number of reports per year from the summary of the full coverage run."""
    with open(CAND / "report_coverage_summary.json") as file:
        summary = json.load(file)
    return {int(year): block["reports"] for year, block in summary["by_year"].items()}


def year_view(sample: pd.DataFrame, totals: dict[int, int]) -> YearView:
    """Compute the class shares per year from the sample."""
    shares = pd.DataFrame(
        {
            int(year): {  # pyright: ignore[reportArgumentType]
                "reports": totals.get(int(year)),  # pyright: ignore[reportArgumentType]
                "censored_pct": 100 * group.censored.fillna(True).mean(),
                **{segment: 100 * (group.cls == segment).mean() for segment in SEGMENTS},
            }
            for year, group in sample.groupby("year")
        }
    ).T.sort_index()
    shares = shares[(shares.index >= FIRST_YEAR) & (shares.index <= LAST_YEAR)].astype(float)
    years = shares.index.to_numpy()
    # Hatching marks years where MORE THAN HALF of the reports are censored (2024+); 2023 is 32% censored and drawn
    # plain, with a note (author 2026-09-23: the shift only starts in 2024).
    mostly_censored = shares.censored_pct.to_numpy() > 50
    first_mostly_censored = years[mostly_censored].min() if mostly_censored.any() else None
    return YearView(shares, years, totals, mostly_censored, first_mostly_censored)


def context(exposed: np.ndarray, forward: np.ndarray, hard: np.ndarray) -> np.ndarray:
    """Give every report its recall context: named echo first, then four classes from the two windows."""
    return np.select(
        [hard, exposed & ~forward, exposed & forward, ~exposed & forward],
        ["echo_named", "only_earlier", "both", "only_ahead"],
        default="nothing",
    )


def full_population_context() -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute the context shares per year and over all reports with complete follow-up.

    Shares from the FULL population (03 DIRECTION=report, all 22.7 M reports); the stratified sample reproduces them
    within 0.4 points in every class and year (checked 2026-09-23).
    """
    coverage = pd.read_parquet(CAND / "report_coverage.parquet", columns=COVERAGE_COLUMNS)
    forward = coverage.best_tier.isin(FORWARD_TIERS).to_numpy()
    coverage["ctx"] = context(coverage.exposed.to_numpy(), forward, coverage.hard_echo.fillna(False).to_numpy())
    counts = coverage.groupby("year").ctx.value_counts(normalize=True)
    by_year = counts.unstack().reindex(columns=CONTEXTS).fillna(0) * 100
    by_year = by_year[(by_year.index >= FIRST_YEAR) & (by_year.index <= LAST_YEAR)].astype(float)
    by_year.index = by_year.index.astype(int)
    pooled_full = (coverage[~coverage.censored].ctx.value_counts(normalize=True) * 100).round(1).to_dict()
    return by_year, {name: pooled_full.get(name, 0.0) for name in CONTEXTS}


def add_recall_counts(sample: pd.DataFrame) -> None:
    """Replace n_forward and n_prior of the sample by the number of distinct recalls per report.

    Distinct recalls per report from the UNCAPPED report pair sample (03 PAIRS_SAMPLE), not from the candidate table,
    whose 5,000-reports-per-recall cap undercounts pairs of chronic device lines (n_forward/n_prior of 05 count rows).
    """
    pairs = pd.read_parquet(
        CAND / "report_pairs_sample.parquet", columns=["mdr_report_key", "res_event_number", "direction"]
    )
    per_report = pairs.drop_duplicates().groupby(["mdr_report_key", "direction"]).size().unstack(fill_value=0)
    sample["n_forward"] = sample.mdr_report_key.map(per_report.get("forward")).fillna(0)  # pyright: ignore[reportArgumentType, reportCallIssue]
    sample["n_prior"] = sample.mdr_report_key.map(per_report.get("prior")).fillna(0)  # pyright: ignore[reportArgumentType, reportCallIssue]


def load_verdicts(path: Path) -> tuple[pd.Series, pd.Series]:
    """Read one model's result file: problem verdict and known-recall answer per pair (last answer per pair)."""
    with open(path) as file:
        records = pd.DataFrame([json.loads(line) for line in file if line.strip()])
    records = records.drop_duplicates("pair_id", keep="last").set_index("pair_id")
    return records.problem_match.astype(str).str.upper(), records.known_recall.astype(str).str.upper()


def load_report_verdicts() -> ReportVerdicts:
    """Turn the pair verdicts of both models into one verdict per report whose pairs are all judged."""
    (problem_a, known_a), (problem_b, known_b) = (load_verdicts(path) for path in JUDGE_RESULTS.values())
    judged_by_both = problem_a.index.intersection(problem_b.index)
    run_pairs = pd.read_csv(
        CAND / "judge_sample_core_t1t3.csv.gz",
        dtype=str,
        keep_default_na=False,
        usecols=["pair_id", "mdr_report_key", "day", "known_recalls"],
    ).set_index("pair_id")
    run_pairs["year"] = ((run_pairs.day.astype(int) - EPOCH_ORDINAL) // 365.25 + 1970).astype(int)
    pairs_per_report = run_pairs.groupby("mdr_report_key").size()
    judged = run_pairs.loc[judged_by_both]
    judged_per_report = judged.groupby("mdr_report_key").size()
    complete = set(judged_per_report[judged_per_report == pairs_per_report.loc[judged_per_report.index]].index)
    judged = judged[judged.mdr_report_key.isin(complete)]
    same_problem = (
        (problem_a.loc[judged.index] == "SAME_PROBLEM") & (problem_b.loc[judged.index] == "SAME_PROBLEM")
    ).to_numpy()
    attributed = (
        (~known_a.loc[judged.index].isin(NOT_ATTRIBUTED)) | (~known_b.loc[judged.index].isin(NOT_ATTRIBUTED))
    ).to_numpy()
    per_pair = pd.DataFrame(
        {
            "key": judged.mdr_report_key.to_numpy(),
            "year": judged.year.to_numpy(),
            "h": (judged.known_recalls.str.len() > 0).to_numpy(),
            "new": same_problem & ~attributed,
            "rep": same_problem & attributed,
            "echo": attributed & ~same_problem,
        }
    )
    per_report = per_pair.groupby("key").agg(
        year=("year", "first"), h=("h", "any"), new=("new", "any"), rep=("rep", "any"), echo=("echo", "any")
    )
    per_report["v"] = np.select(
        [per_report.new.to_numpy(), per_report.rep.to_numpy(), per_report.echo.to_numpy()],
        ["warning", "repeat", "echo_text"],
        default="unrelated",
    )
    run_report_years = run_pairs.groupby("mdr_report_key").year.first()
    # judged coverage of the run population per year
    judged_share_by_year = (per_report.groupby("year").size() / run_report_years.value_counts()).fillna(0)
    by_year_and_history = per_report.groupby(["year", "h"]).v.value_counts(normalize=True).unstack().fillna(0)
    pooled = per_report[per_report.year <= LAST_POOLED_YEAR]
    pooled_by_history = pooled.groupby("h").v.value_counts(normalize=True).unstack().fillna(0)
    return ReportVerdicts(
        per_report, by_year_and_history, pooled, pooled_by_history, judged_share_by_year, run_report_years
    )


def population_shares_with_t4() -> tuple[pd.DataFrame, pd.Series]:
    """Compute the population shares per year and pooled: figure-2 classes, T4-only candidates as a class of their own.

    The two candidate classes hold the reports with a T1-T3 candidate (in the run); reports whose only candidates are
    T4 go to "t4_only".
    """
    coverage = pd.read_parquet(CAND / "report_coverage.parquet", columns=COVERAGE_COLUMNS)
    exposed = coverage.exposed.to_numpy()
    forward = coverage.best_tier.isin(FORWARD_TIERS).to_numpy()
    t4_only = (coverage.best_tier == "T4").to_numpy()
    coverage["c"] = np.select(
        [
            coverage.hard_echo.fillna(False).to_numpy(),
            exposed & ~forward,
            forward & t4_only,
            exposed & forward,
            ~exposed & forward,
        ],
        ["echo_named", "only_earlier", "t4_only", "both", "only_ahead"],
        default="nothing",
    )
    by_year = coverage.groupby("year").c.value_counts(normalize=True).unstack().fillna(0) * 100
    by_year = by_year[(by_year.index >= FIRST_YEAR) & (by_year.index <= LAST_YEAR)]
    by_year.index = by_year.index.astype(int)
    pooled = coverage[~coverage.censored].c.value_counts(normalize=True) * 100
    return by_year, pooled


# --------------------------------------------------------------------------------------------------------- drawing


def style_axis(axis: Axes) -> None:
    """Give an axis the common look: surface colour, no top and right frame, horizontal grid behind the bars."""
    axis.set_facecolor(SURF)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def hatch(bar: Rectangle, pattern: str) -> None:
    """Hatch one bar in white."""
    bar.set_hatch(pattern)
    bar.set_edgecolor("#ffffff")


def draw_share_line(
    axis: Axes,
    years: np.ndarray,
    values: np.ndarray,
    colour: Colour,
    first_censored: int | None,
    line_width: float = 2,
    marker: str = "o",
) -> None:
    """Draw one share line; dashed from the first year with incomplete follow-up on."""
    look = {"color": colour, "linewidth": line_width, "marker": marker}
    look |= {"markersize": 4.5, "markerfacecolor": SURF, "markeredgewidth": 1.6}
    if first_censored is not None:
        complete, censored = years <= first_censored, years >= first_censored
        axis.plot(years[complete], values[complete], **look)
        axis.plot(years[censored], values[censored], linestyle=(0, (3, 2)), **look)
    else:
        axis.plot(years, values, **look)


def place_labels(axis: Axes, labels: list[LineLabel], years: np.ndarray, x_anchor: int, min_gap: float = 5.0) -> None:
    """Direct labels at the last complete year, pushed apart vertically so they never overlap."""
    ordered = sorted(labels, key=lambda label: label[0])
    heights = [label[0] for label in ordered]
    for i in range(1, len(heights)):
        heights[i] = max(heights[i], heights[i - 1] + min_gap)
    over = heights[-1] - 100
    if over > 0:
        heights = [height - over for height in heights]
    for (value, text, colour), height in zip(ordered, heights):
        axis.annotate(
            text,
            xy=(x_anchor, value),
            xytext=(years[-1] + 0.6, height),
            fontsize=8.8,
            color=INK2,
            va="center",
            arrowprops=dict(arrowstyle="-", color=colour, lw=0.8, alpha=0.6, shrinkA=0, shrinkB=2),
        )


def coverage_figure(view: YearView, sample_size: int) -> None:
    """Draw the first figure: reports per year stacked by class (top) and the class shares as lines (bottom)."""
    shares, years = view.shares, view.years
    censored = shares.censored_pct.to_numpy() > 0
    first_censored = years[censored].min() if censored.any() else None
    figure, (top, bottom_axis) = plt.subplots(
        2, 1, figsize=(11.5, 9), sharex=True, gridspec_kw={"height_ratios": [1.4, 1], "hspace": 0.12}, facecolor=SURF
    )
    for axis in (top, bottom_axis):
        style_axis(axis)

    # ---- top: stacked columns, absolute counts (sample shares x year totals)
    stack = np.zeros(len(years))
    for segment in SEGMENTS:
        millions = (shares[segment] / 100 * shares.reports).to_numpy() / 1e6
        bars = top.bar(
            years,
            millions,
            bottom=stack,
            width=BAR_WIDTH,
            color=SEGMENT_COLOURS[segment],
            edgecolor=SURF,
            linewidth=1.2,
            label=SEGMENT_LABELS[segment],
        )
        for bar, year_censored in zip(bars, censored):
            if year_censored:
                hatch(bar, CENSORED_HATCH)
        stack += millions
    for year, total in zip(years, stack):
        top.text(year, total + 0.04, f"{total:.1f}M", ha="center", va="bottom", fontsize=8.5, color=INK2)
    top.set_ylabel("reports received (millions)")
    figure.suptitle(
        "MAUDE reports per year: which ones can the identifier layer link to a recall in the next 36 months, "
        "and which are recall echo",
        x=0.02,
        ha="left",
        fontsize=11.5,
        color=INK,
        y=0.995,
    )
    top.legend(
        ncol=2,
        frameon=False,
        fontsize=8.3,
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        handlelength=1.2,
        columnspacing=1.4,
    )
    top.set_ylim(0, stack.max() * 1.08)

    # ---- bottom: share lines
    cumulative = {
        "T1": shares.clean_T1,
        "T1-T2": shares.clean_T1 + shares.clean_T2,
        "T1-T3": shares.clean_T1 + shares.clean_T2 + shares.clean_T3,
        "T1-T4": shares.clean_T1 + shares.clean_T2 + shares.clean_T3 + shares.clean_T4,
    }
    x_anchor = (first_censored - 1) if first_censored is not None else years[-1]
    lines: list[tuple[np.ndarray, Colour, str, float, str]] = [
        (shares.echo_named.to_numpy(), SEGMENT_COLOURS["echo_named"], "echo, named", 1.6, "o"),
        (shares.contested.to_numpy(), CONTESTED_LINE_COLOUR, "contested (recall ahead + earlier recall)", 1.4, ""),
    ]
    lines += [
        (series.to_numpy(), CUMULATIVE_LINE_COLOURS[name], f"clean {name}", 2, "o")
        for name, series in cumulative.items()
    ]
    labels: list[LineLabel] = []
    for values, colour, name, line_width, marker in lines:
        draw_share_line(bottom_axis, years, values, colour, first_censored, line_width, marker)
        at_anchor = float(values[years == x_anchor][0])
        labels.append((at_anchor, f"{name}  {at_anchor:.0f}%", colour))
    bottom_axis.set_ylabel("share of the year's reports (%)")
    bottom_axis.set_ylim(0, 100)
    bottom_axis.set_xticks(years)
    place_labels(bottom_axis, labels, years, x_anchor)
    bottom_axis.set_xlim(years[0] - 0.9, years[-1] + 4.6)
    if first_censored is not None:
        for axis in (top, bottom_axis):
            axis.axvspan(first_censored - 0.5, years[-1] + 0.5, color=GRID, alpha=0.35, lw=0)
        bottom_axis.text(
            first_censored - 0.4,
            96,
            "36-month follow-up incomplete\nat the 2026-08-31 freeze",
            fontsize=8.5,
            color=INK2,
            va="top",
        )
    figure.text(
        0.01,
        0.005,
        f"Unit: MAUDE report, year of FDA receipt; n = {sum(view.totals.values()):,} reports 2013-2026; class shares "
        f"from a stratified sample of {sample_size:,} reports "
        "(50,000 per year) scaled to the year totals. Identifiers only, no text model. Recall ahead = shares an "
        "identifier with a recall of the device initiated 0-36 months after receipt "
        "(T1 GTIN/lot, T2 catalog/model/brand, T3 K/PMA, T4 FEI/GS1/firm name; T2/T4 matches are firm-guarded). "
        "Earlier recall = a recall of the device initiated in the 60 months before "
        "receipt. Echo named = the report carries that recall's correction number or names it in the text. Whether "
        "a clean or contested candidate describes the recall's problem is the "
        "reader's verdict (judged pairs: same problem at T1 44%, T2 26%, T3 16%, T4 8%). Recall of the identifier "
        "layer on manufacturer-labelled precursor pairs: 91% (v7; 68% v6), see deterministic-eval note.",
        fontsize=7.5,
        color=MUTED,
        wrap=True,
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / "report_coverage_by_year.png", dpi=180, bbox_inches="tight", facecolor=SURF)
    figure.savefig(FIGURES / "report_coverage_by_year.svg", bbox_inches="tight", facecolor=SURF)


def print_coverage_table(sample: pd.DataFrame, view: YearView) -> None:
    """Print the numbers of the first figure and the class shares weighted over complete follow-up."""
    print(view.shares[["reports", "censored_pct", *SEGMENTS]].round(1).to_string())
    complete = sample[sample.censored == False]  # noqa: E712
    sampled_per_year = sample.year.value_counts()

    def reports_per_sampled_report(year: int) -> float:
        return view.totals[int(year)] / sampled_per_year[year]

    weight = complete.year.map(reports_per_sampled_report)
    weighted = {
        segment: round(100 * float(weight[complete.cls == segment].sum() / weight.sum()), 1) for segment in SEGMENTS
    }
    print("complete follow-up, weighted:", weighted)
    print("->", FIGURES / "report_coverage_by_year.png")


def median_recalls(reports: pd.DataFrame, column: str) -> str:
    """Return the median of a count column over the reports where it is positive, as text ('-' if there are none)."""
    positive = reports[column][reports[column] > 0]
    return f"{positive.median():.0f}" if len(positive) else "-"


def median_cell(reports: pd.DataFrame, context_name: str) -> str:
    """Return the text of one cell of the rows under the axis: median recalls ahead, earlier, or both."""
    if context_name == "only_ahead":
        return median_recalls(reports, "n_forward")
    if context_name == "only_earlier":
        return median_recalls(reports, "n_prior")
    return f"{median_recalls(reports, 'n_forward')} / {median_recalls(reports, 'n_prior')}"


def context_figure(sample: pd.DataFrame, view: YearView) -> None:
    """Draw the second figure: the recall context of every report, 100%-stacked per year plus a pooled column.

    Named echo (the report carries the earlier recall's correction number or names it) is already decided without any
    model, so it is taken out first (author 2026-09-23: "if we already know which to map, we should do this"); the
    other four classes follow from the two windows alone.
    """
    years = view.years
    sample["ctx"] = context(
        sample.exposed.to_numpy(), sample.fwd_any.to_numpy(), sample.hard_echo.fillna(False).to_numpy()
    )
    by_year, pooled = full_population_context()
    # the pooled column is built per REPORT (every report with 36 months of follow-up at the freeze), so it runs to
    # Aug 2023
    columns = [*by_year.index, POOLED_LABEL]
    values = {name: [*by_year[name].tolist(), pooled[name]] for name in CONTEXTS}
    positions = np.arange(len(columns), dtype=float)
    positions[-1] += POOLED_GAP
    partial = [
        (int(year), int(percent))
        for year, percent in zip(years, view.shares.censored_pct.to_numpy())
        if 0 < percent <= 50
    ]

    figure, axis = plt.subplots(figsize=(11.5, 6.2), facecolor=SURF)
    figure.subplots_adjust(top=0.78)
    style_axis(axis)
    stack = np.zeros(len(columns))
    for name in CONTEXTS:
        heights = np.array(values[name])
        bars = axis.bar(
            positions,
            heights,
            bottom=stack,
            width=BAR_WIDTH,
            color=CONTEXT_COLOURS[name],
            edgecolor=SURF,
            linewidth=1.2,
            label=CONTEXT_LABELS[name],
        )
        for i, bar in enumerate(bars):
            if i < len(years) and view.mostly_censored[i]:
                hatch(bar, CENSORED_HATCH)
            elif i < len(years) and years[i] <= LOOK_BACK_EMPTY_UNTIL:  # look-back truncated
                hatch(bar, LOOK_BACK_HATCH)
            centre = (bar.get_x() + bar.get_width() / 2, stack[i] + heights[i] / 2)
            if heights[i] >= 6:  # direct labels where they fit; text in ink, not in the series colour
                colour = INK if name in INK_ON["context"] else "#ffffff"
                axis.text(*centre, f"{heights[i]:.0f}", ha="center", va="center", fontsize=8, color=colour)
            elif name == "echo_named" and heights[i] >= 3:  # the 2020-2021 echo band is thin but worth its number
                axis.text(*centre, f"{heights[i]:.0f}", ha="center", va="center", fontsize=7, color="#ffffff")
        stack += heights
    axis.set_xticks(positions)
    axis.set_xticklabels([str(column) for column in columns], fontsize=9)
    axis.set_ylim(0, 100)
    axis.set_ylabel("share of the year's reports (%)")

    # median number of candidate recalls per report, per class and year (author 2026-09-23): how many recalls a report
    # in each group can be matched to. only_ahead -> recalls ahead; both -> ahead / earlier; only_earlier -> earlier
    # recalls.
    add_recall_counts(sample)
    complete = sample[sample.censored == False]  # noqa: E712
    cells = {
        name: [median_cell(sample[(sample.year == year) & (sample.ctx == name)], name) for year in by_year.index]
        + [median_cell(complete[complete.ctx == name], name)]
        for name in MEDIAN_ROW_NAMES
    }
    under_axis = axis.get_xaxis_transform()
    for k, (name, row_name) in enumerate(MEDIAN_ROW_NAMES.items()):
        height = -0.11 - 0.05 * k
        axis.text(
            positions[0] - 0.9, height, row_name, transform=under_axis, ha="right", va="center", fontsize=8, color=INK2
        )
        axis.plot(
            [positions[0] - 0.85, positions[0] - 0.55],
            [height, height],
            transform=under_axis,
            color=CONTEXT_COLOURS[name],
            lw=5,
            solid_capstyle="butt",
            clip_on=False,
        )
        for position, text in zip(positions, cells[name]):
            axis.text(position, height, text, transform=under_axis, ha="center", va="center", fontsize=8, color=INK2)
    axis.tick_params(axis="x", pad=2)
    if view.first_mostly_censored is not None:
        first = list(by_year.index).index(view.first_mostly_censored)
        axis.axvspan(positions[first] - 0.5, positions[len(years) - 1] + 0.5, color=GRID, alpha=0.35, lw=0)
        note = "36-month follow-up incomplete at the 2026-08-31 freeze"
        if partial:
            listed = ", ".join(f"{year}: {percent}% of reports censored, drawn plain" for year, percent in partial)
            note += "\n(" + listed + ")"
        axis.text(positions[first] - 0.4, 103, note, fontsize=8.5, color=INK2, va="bottom")
    axis.axvspan(positions[0] - 0.5, positions[1] + 0.5, color=GRID, alpha=0.35, lw=0)
    axis.text(
        positions[0] - 0.4,
        103,
        "2013-2014: look-back empty, recall events start 2013\n"
        '("only ahead" and "nothing" overstated; 2015-2017 look-back < 60 months)',
        fontsize=8.5,
        color=INK2,
        va="bottom",
    )
    figure.suptitle(
        "MAUDE reports per year: is there a recall of the device behind them, ahead of them, both, or neither?",
        x=0.02,
        ha="left",
        fontsize=11.5,
        color=INK,
        y=0.985,
    )
    legend = axis.legend(
        ncol=2,
        frameon=False,
        fontsize=8.3,
        loc="lower left",
        bbox_to_anchor=(0, 1.07),
        handlelength=1.2,
        columnspacing=1.4,
    )
    for handle in legend.legend_handles:  # swatches must show the plain colour, not the hatch of the first (2013) bar
        handle.set_hatch(None)  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]
    figure.text(
        0.01,
        -0.16,
        f"Unit: MAUDE report, year of FDA receipt; shares over ALL n = {sum(view.totals.values()):,} reports "
        "2013-2026 (full coverage table, no sampling). "
        "Identifiers only (T1-T4, firm-guarded), no text model. Echo named = the report carries the earlier "
        "recall's correction number or names it in the text. Recall ahead = a recall of the device initiated 0-36 "
        "months after receipt; earlier recall = one initiated "
        "in the 60 months before. The right column pools every report with complete 36-month follow-up at the "
        "freeze (received 2013 to Aug 2023). Hatched: years with more than half of the reports censored. Rows below "
        "the axis: median number of distinct recalls a report of that group is "
        "matched to (ahead = candidates the reader judges; earlier = the known-recall list shown to the reader), "
        f"from the uncapped pairs of a stratified sample of {len(sample):,} reports.",
        fontsize=7.5,
        color=MUTED,
        wrap=True,
    )
    figure.savefig(FIGURES / "report_recall_context_by_year.png", dpi=180, bbox_inches="tight", facecolor=SURF)
    figure.savefig(FIGURES / "report_recall_context_by_year.svg", bbox_inches="tight", facecolor=SURF)
    print(by_year.round(0).astype(int).to_string())
    print("2013-2022 weighted:", pooled)
    print("->", FIGURES / "report_recall_context_by_year.png")


def verdict_shares(table: pd.DataFrame, key: object) -> pd.Series:
    """Return the verdict shares of one group, empty if no report of the group is fully judged yet."""
    return table.loc[key] if key in table.index else pd.Series(dtype=float)  # pyright: ignore[reportArgumentType, reportCallIssue, reportReturnType]


def resolved(row: pd.Series, verdicts_by_history: dict[bool, pd.Series]) -> dict[str, float]:
    """Split the two candidate classes of one column by the reader's verdicts; the other classes stay."""
    out: dict[str, float] = {}
    for candidate_class, has_history in (("only_ahead", False), ("both", True)):
        share = row.get(candidate_class, 0.0)
        verdicts = verdicts_by_history[has_history]
        for verdict in RESOLVED:
            out[verdict] = out.get(verdict, 0.0) + share * float(verdicts.get(verdict, 0.0))
    for other in OTHER_COLOURS:
        out[other] = row.get(other, 0.0)
    return out


def resolved_table(by_year: pd.DataFrame, pooled: pd.Series, verdicts: ReportVerdicts) -> pd.DataFrame:
    """Build the columns of the third figure: per year and pooled, every class in % of the reports."""
    rows = []
    for year in by_year.index:
        of_year = {history: verdict_shares(verdicts.by_year_and_history, (year, history)) for history in (False, True)}
        rows.append(resolved(by_year.loc[year], of_year))
    of_pool = {history: verdict_shares(verdicts.pooled_by_history, history) for history in (False, True)}
    rows.append(resolved(pooled, of_pool))
    table = pd.DataFrame(rows, index=[*by_year.index, "pooled"])[RESOLVED + list(OTHER_COLOURS)]
    # candidate share not resolvable (no fully judged reports in that year x class yet)
    unresolved = 100 - table.sum(axis=1)
    table["pending"] = unresolved.clip(lower=0)
    return table


def resolved_figure(view: YearView) -> None:
    """Draw the third figure: the same recall context, RESOLVED by the reader (08 --set core_t1t3).

    Author 2026-09-30: "a version of the picture showing how the shares change" once the text verdicts are in. The two
    candidate classes of figure 2 (only a recall ahead; earlier recall and recall ahead) are split by what both models
    say:
      confirmed warning      same problem as the recall ahead, not attributed to an earlier recall (strict: both models)
      repeat problem         same problem, but the report also describes an earlier recall of the device (both models)
      echo, by text          attributed to an earlier recall, different problem from the recall ahead
      unrelated              neither
      T4 only                the report's only candidates are T4 (firm + category): not in this run, judged later
    Verdict shares per year x class come from the reports whose pairs are ALL judged; mid-run this over-represents
    reports with few candidates (row under the axis shows the judged coverage), at the end of the run it is the
    population.
    """
    years = view.years
    verdicts = load_report_verdicts()
    by_year, pooled = population_shares_with_t4()
    table = resolved_table(by_year, pooled, verdicts)

    figure, axis = plt.subplots(figsize=(11.5, 6.6), facecolor=SURF)
    figure.subplots_adjust(top=0.76)
    style_axis(axis)
    columns = [*by_year.index, POOLED_LABEL]
    positions = np.arange(len(columns), dtype=float)
    positions[-1] += POOLED_GAP
    stack = np.zeros(len(columns))
    labels = {**RESOLVED_LABELS, **OTHER_LABELS, "pending": PENDING_LABEL}
    colours = {**RESOLVED_COLOURS, **OTHER_COLOURS, "pending": PENDING_COLOUR}
    for name in [*RESOLVED, "pending", *OTHER_COLOURS]:
        heights = table[name].to_numpy()
        if name == "pending" and heights.max() < 0.05:
            continue
        bars = axis.bar(
            positions,
            heights,
            bottom=stack,
            width=BAR_WIDTH,
            color=colours[name],
            edgecolor=SURF,
            linewidth=1.2,
            label=labels[name],
        )
        for i, bar in enumerate(bars):
            if i < len(years) and view.mostly_censored[i]:
                hatch(bar, CENSORED_HATCH)
            elif i < len(years) and years[i] <= LOOK_BACK_EMPTY_UNTIL:
                hatch(bar, LOOK_BACK_HATCH)
            if heights[i] >= 5:
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    stack[i] + heights[i] / 2,
                    f"{heights[i]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=INK if name in INK_ON["resolved"] else "#ffffff",
                )
        stack += heights
    axis.set_xticks(positions)
    axis.set_xticklabels([str(column) for column in columns], fontsize=9)
    axis.set_ylim(0, 100)
    axis.set_ylabel("share of the year's reports (%)")
    pooled_judged = 100 * len(verdicts.pooled) / (verdicts.run_report_years <= LAST_POOLED_YEAR).sum()
    judged = [f"{100 * verdicts.judged_share_by_year.get(year, 0):.0f}%" for year in by_year.index]
    judged.append(f"{pooled_judged:.0f}%")
    height = -0.11
    under_axis = axis.get_xaxis_transform()
    axis.text(
        positions[0] - 0.9,
        height,
        "reports of the run fully judged",
        transform=under_axis,
        ha="right",
        va="center",
        fontsize=8,
        color=INK2,
    )
    for position, text in zip(positions, judged):
        axis.text(position, height, text, transform=under_axis, ha="center", va="center", fontsize=8, color=INK2)
    if view.first_mostly_censored is not None:
        first = list(by_year.index).index(view.first_mostly_censored)
        axis.axvspan(positions[first] - 0.5, positions[len(years) - 1] + 0.5, color=GRID, alpha=0.35, lw=0)
        note = "36-month follow-up incomplete at the 2026-08-31 freeze"
        axis.text(positions[first] - 0.4, 103, note, fontsize=8.5, color=INK2, va="bottom")
    axis.axvspan(positions[0] - 0.5, positions[1] + 0.5, color=GRID, alpha=0.35, lw=0)
    note = "2013-2014: look-back empty (recall events start 2013)"
    axis.text(positions[0] - 0.4, 103, note, fontsize=8.5, color=INK2, va="bottom")
    figure.suptitle(
        "MAUDE reports per year, resolved by the reader: which candidates describe the recall's problem, "
        "which are echo, which are neither?",
        x=0.02,
        ha="left",
        fontsize=11.5,
        color=INK,
        y=0.985,
    )
    legend = axis.legend(
        ncol=2,
        frameon=False,
        fontsize=8,
        loc="lower left",
        bbox_to_anchor=(0, 1.07),
        handlelength=1.2,
        columnspacing=1.4,
    )
    for handle in legend.legend_handles:
        handle.set_hatch(None)  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]
    figure.text(
        0.01,
        -0.12,
        f"Unit: MAUDE report, year of FDA receipt; class shares over ALL n = {sum(view.totals.values()):,} reports "
        "(full coverage table). The two candidate classes of the recall-context figure "
        "(only a recall ahead; earlier recall and recall ahead) are split by the reader's verdicts (08 --set "
        "core_t1t3, T1-T3 pairs, both models, prompt v1.0): a report counts as a "
        "confirmed warning if at least one of its recalls ahead is judged the same problem by both models and the "
        "report is not attributed to an earlier recall; as a repeat if it is; "
        "as echo by text if it is attributed to an earlier recall only. Verdict split per year and class from the "
        f"{len(verdicts.per_report):,} reports whose pairs are all judged (row under the axis: "
        "share of the run's reports that is); 'pending' = candidate share not yet resolvable. Windows: 36 months "
        "ahead, 60 months back.",
        fontsize=7.5,
        color=MUTED,
        wrap=True,
    )
    figure.savefig(FIGURES / "report_recall_context_resolved_by_year.png", dpi=180, bbox_inches="tight", facecolor=SURF)
    figure.savefig(FIGURES / "report_recall_context_resolved_by_year.svg", bbox_inches="tight", facecolor=SURF)
    print("\nresolved classes (% of the year's reports):")
    print(table.round(1).to_string())
    print("->", FIGURES / "report_recall_context_resolved_by_year.png")


def main() -> None:
    """Draw the three figures and print their numbers."""
    plt.switch_backend("Agg")
    plt.rcParams.update(PLOT_STYLE)  # pyright: ignore[reportArgumentType, reportCallIssue]
    sample = load_sample()
    view = year_view(sample, load_year_totals())
    coverage_figure(view, len(sample))
    print_coverage_table(sample, view)
    context_figure(sample, view)
    if all(path.exists() for path in JUDGE_RESULTS.values()):
        resolved_figure(view)
    else:
        print("third figure skipped: judge results for core_t1t3 not found")


if __name__ == "__main__":
    main()
