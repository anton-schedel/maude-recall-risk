"""The model as explainer: a text written from the reports of a listed device, compared with the later recall
(baselines sections 86 and 89). The list is not changed; development years only.

For every recall the adopted dynamic list caught through an entry with MAUDE reports, a language model names the
problems in the reports of that entry as they were visible on the list date (first day of the month of initiation).
A second model compares each statement with FDA's reason for the recall, without knowing where the statement comes from.

Texts of the writer (at most three problems, the most likely first):
  R  up to 40 reports (section 86)                H  the same reports and the earlier recalls of the entry
  T  device type only, no reports                 M  memory probe: firm, brand names, device type and month, no reports
  W  up to 400 reports in two stages (section 89): B lists the problems of every batch of 40 reports, then W names
     at most three from the lists of all batches
Baselines without a model:
  codes        the most frequent FDA device problem codes of the entry in the 12 months before
  last recall  the reason of the latest earlier recall of the entry
  chance       the R text of another device (another product code and owner)

Steps (first argument), each reads the files of the step before:
  inputs   units and what the writer reads          -> bench/explain_units.parquet, bench/explain_inputs.parquet,
                                                       bench/explain_batches.parquet, bench/explain_warnings.parquet
  write    the texts (Morpheus, resumable)          -> bench/explain_texts__<writer>.jsonl
  judge    statement against recall reason          -> bench/explain_judged__<writer>__by_<judge>.jsonl
  report   shares per source and the bar            -> bench/explain_events.parquet (redirect the print to explain.log)
  sample   100 judged pairs for labelling by hand   -> bench/explain_gold_booklet.csv, bench/explain_gold_key.csv

Morpheus is OpenAI-compatible; the key MORPHEUS_API_KEY is read from .env and never printed. Thinking off,
temperature 0. The models can be changed with WRITER=<model id> and JUDGE=<model id>.

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/96_explain.py <step> [workers]
"""

import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cache
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypedDict, cast

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BOX, DEV  # noqa: E402
from pred_rules import BENCH_DIR, PRED, ROOT, Day, MonthIndex, day_to_mi, mi_to_day  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------------------------------------------------

type Variant = Literal["R", "H", "T", "M", "B", "W"]  # the texts of the writer; B is the list of one batch
type Source = str  # a variant or one of the baselines without a model
type Label = Literal["SAME_PROBLEM", "RELATED_PROBLEM", "DIFFERENT"]
type UnitRow = dict[str, Any]  # one row of the inputs table (what is known about one unit on its list date)
type Interval = tuple[float, float, float]  # difference in points, lower and upper end of its 90% interval

# ---------------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------------

# 2017 and 2018; EXPLAIN_YEARS="2019" prepares another year in files of its own, only after an entry in the log
COHORTS = tuple(int(year) for year in os.environ.get("EXPLAIN_YEARS", "").split()) or DEV
PREFIX = "explain" if COHORTS == DEV else "explain_" + "_".join(str(year) for year in COHORTS)
PRODUCT_CODE_CLASSIFICATION = ROOT / "data" / "linking" / "product_code_classification.csv"
REPORT_INDEX_DIR = ROOT / "data" / "linking" / "report_index"  # one file per report file, with the brand names
UNITS = BENCH_DIR / f"{PREFIX}_units.parquet"
INPUTS = BENCH_DIR / f"{PREFIX}_inputs.parquet"
BATCHES = BENCH_DIR / f"{PREFIX}_batches.parquet"  # the reports of the text W, one row per unit and batch
WARNINGS = BENCH_DIR / f"{PREFIX}_warnings.parquet"  # the reports the linking judges call a warning of a recall
KNOWABLE_SCRIPT = Path(__file__).resolve().parent / "95_knowable.py"  # reads the verdicts of the linking judges
EVENTS = BENCH_DIR / f"{PREFIX}_events.parquet"
GOLD_BOOKLET = BENCH_DIR / "explain_gold_booklet.csv"
GOLD_KEY = BENCH_DIR / "explain_gold_key.csv"
ENV_FILE = ROOT / ".env"
KEY_NAME = "MORPHEUS_API_KEY"
URL = "https://morpheus.cit.tum.de/api/chat/completions"
WRITER = os.environ.get("WRITER", "google/gemma-4-31B-it")
JUDGE = os.environ.get("JUDGE", "cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4")

# what the writer reads
MAX_REPORTS = 40  # reports shown for one entry; half are the newest and half drawn at random when there are more
WIDE_REPORTS = 400  # reports read for the text W
BATCH_SIZE = 40  # reports per batch of the text W
MAX_BATCH_PROBLEMS = 8  # statements per batch list
RECENT_DAYS = 365  # the 12 months before the list date
OLDEST_DAYS = 1095  # older reports fill up a short list, at most 36 months back
MASKED_LENGTH = 3000  # characters of a text in which the firm name is masked
TEXT_LENGTH = 700  # characters kept of an event description and of a manufacturer narrative
FIRM_TOKEN = r"[A-Za-z0-9]{4,}"  # a part of the firm name that is masked (as in 44_mfr_all.py)
MAX_PROBLEMS = 3  # statements per text
MAX_EARLIER_RECALLS = 5
MAX_BRANDS = 3
MAX_TRAINING_UNITS = 700  # units per year before 2017 (section 92)
MIN_TRAINING_REPORTS = 40  # reports in 12 months that put an entry without an earlier recall among them
CODE_MONTHS = 12  # months of problem codes before the list month
# FDA device problem codes that state no problem; they are left out of the codes baseline
NO_PROBLEM_CODES = frozenset(
    {
        "Adverse Event Without Identified Device or Use Problem",
        "Insufficient Device Problem Information",
        "Appropriate Device Problem Term/Code Not Available",
        "No Apparent Adverse Event",
        "Other (for use when an appropriate device code cannot be identified)",
        "Unknown (for use when the device problem is not known)",
        "Insufficient Information",
    }
)

# calls
DEFAULT_WORKERS = 6
ATTEMPTS = 4  # tries per call
WRITER_MAX_TOKENS = 500
BATCH_MAX_TOKENS = 1200  # a batch list holds more statements and more report numbers
JUDGE_BATCH_SIZE = 8  # pairs per call
JUDGE_TEXT_LENGTH = 1500  # characters kept of a recall reason and of a statement
PROGRESS_EVERY = 50  # print one progress line per this many calls

# report
CODES, LAST_RECALL, CHANCE = "codes", "last recall", "chance"
FOUND, FOUND_BY_CHANCE = "found", "found by chance"  # any statement of the batch lists: of the unit, of another device
SOURCES: tuple[Source, ...] = ("R", "W", "H", "T", "M", CODES, LAST_RECALL, CHANCE)  # rows of the result tables
ALL_SOURCES: tuple[Source, ...] = (*SOURCES, FOUND, FOUND_BY_CHANCE)
GOLD_SOURCES: tuple[Source, ...] = ("R", "H", "T", "M", CODES, LAST_RECALL)  # the sources of section 86
SOURCE_NAME = {
    "R": "R up to 40 reports",
    "W": "W up to 400 reports, two stages",
    "H": "H as R + earlier recalls",
    "T": "T device type only",
    "M": "M memory probe",
    CODES: "FDA problem codes",
    LAST_RECALL: "reason of the last recall",
    CHANCE: "chance (text of another device)",
    FOUND: "found in a batch list",
    FOUND_BY_CHANCE: "found by chance (lists of another device)",
}
LABELS: tuple[Label, ...] = ("SAME_PROBLEM", "RELATED_PROBLEM", "DIFFERENT")
BOOTSTRAP_REPS = 4000
WARNING_LEVEL = {3: "confirmed warning", 2: "possible warning", 1: "reports, no warning", 0: "silent"}
GOLD_DRAW = {"SAME_PROBLEM": 40, "RELATED_PROBLEM": 30, "DIFFERENT": 30}  # pairs for labelling by hand, per judge label

REPORT_RULES = """- Name at most three problems, the most likely first. A problem that many reports describe, that the newest reports describe or that the manufacturer confirmed counts more.
- A problem is ONE sentence that says which part or function of the device fails and how (for example: "The battery depletes early and the pump shuts off without an alarm"). Do not give general categories such as "malfunction" or "patient injury".
- Give for each problem the numbers of the reports that describe it.
- If the reports describe no problem of the device (for example only patient outcomes without a fault of the device), return an empty list.

Reply with ONLY this JSON, no other text:
{"problems": [{"problem": "<one sentence>", "reports": ["R1", "R4"]}]}"""  # noqa: E501
READER_INTRO = "You read adverse event reports that the FDA received about one medical device product of one manufacturer (FDA MAUDE database). Firm names are replaced by [FIRM]. The reports are numbered R1, R2, ... and ordered from the newest to the oldest."  # noqa: E501
RECALLS_INTRO = "After the reports you find the EARLIER RECALLS of this product that were public on this day, numbered P1, P2, ..., the newest first."  # noqa: E501
ONE_SENTENCE_RULE = """- A problem is ONE sentence that says which part or function of the device fails and how (for example: "The battery depletes early and the pump shuts off without an alarm"). Do not give general categories such as "malfunction" or "patient injury"."""  # noqa: E501
# what the writer reads before the reports or lists (the variants without reports have no such part)
INTRO: dict[Variant, str] = {
    "R": READER_INTRO,
    "H": READER_INTRO + " " + RECALLS_INTRO,
    "B": "You read one batch of the adverse event reports that the FDA received about one medical device product of one manufacturer (FDA MAUDE database). Firm names are replaced by [FIRM]. The reports of the device are numbered from the newest (R1) to the oldest.",  # noqa: E501
    "W": "The lists below name the device problems found in the adverse event reports that the FDA received about one medical device product of one manufacturer (FDA MAUDE database). The reports were read in batches, the newest batch first; they are numbered R1, R2, ... from the newest to the oldest. The same problem can appear in several batches in other words.",  # noqa: E501
}
# the task of each variant, the last part of its prompt
TASK: dict[Variant, str] = {
    "R": """Task: name the device problems these reports describe that could make a correction or removal of the device necessary.
- Use ONLY what the reports state. Do not add what you know about the device from elsewhere.
"""  # noqa: E501
    + REPORT_RULES,
    "H": """Task: name the device problems these reports describe that could make a correction or removal of the device necessary.
- Use ONLY what the reports and the earlier recalls state. Do not add what you know about the device from elsewhere.
- A problem of an earlier recall that the reports show to continue, or that is likely to return, can be named; give the number of the recall together with the report numbers.
"""  # noqa: E501
    + REPORT_RULES,
    "T": """Task: name the three device problems that most often make a correction or removal (recall) necessary for this type of medical device, the most likely first.
- A problem is ONE sentence that says which part or function of the device fails and how (for example: "The battery depletes early and the pump shuts off without an alarm"). Do not give general categories such as "malfunction" or "patient injury".

Reply with ONLY this JSON, no other text:
{"problems": [{"problem": "<one sentence>", "reports": []}]}""",  # noqa: E501
    "M": """Task: name the three device problems that are most likely to lead to a correction or removal (recall) of this product of this manufacturer in the 12 months after the given date, the most likely first.
- A problem is ONE sentence that says which part or function of the device fails and how (for example: "The battery depletes early and the pump shuts off without an alarm"). Do not give general categories such as "malfunction" or "patient injury".

Reply with ONLY this JSON, no other text:
{"problems": [{"problem": "<one sentence>", "reports": []}]}""",  # noqa: E501
    "B": f"""Task: list the device problems these reports describe.
- Use ONLY what the reports state. Do not add what you know about the device from elsewhere.
- List every distinct problem of the device, at most eight, the one with the most reports first.
{ONE_SENTENCE_RULE}
- Give for each problem the numbers of the reports that describe it.
- Leave out reports that describe no problem of the device (for example only patient outcomes without a fault of the device). If no report describes one, return an empty list.

Reply with ONLY this JSON, no other text:
{{"problems": [{{"problem": "<one sentence>", "reports": ["R41", "R44"]}}]}}""",  # noqa: E501
    "W": f"""Task: name the device problems that could make a correction or removal of the device necessary.
- Use ONLY what the lists state. Do not add what you know about the device from elsewhere.
- Name at most three problems, the most likely first. A problem that many reports describe or that the newest reports describe counts more.
{ONE_SENTENCE_RULE}
- Give for each problem the numbers of the reports that describe it, taken from the lists, at most ten, the newest first.
- If the lists name no problem of the device, return an empty list.

Reply with ONLY this JSON, no other text:
{{"problems": [{{"problem": "<one sentence>", "reports": ["R1", "R44"]}}]}}""",  # noqa: E501
}
# statements kept of an answer and tokens allowed for it, where a variant differs from MAX_PROBLEMS / WRITER_MAX_TOKENS
PROBLEM_LIMIT: dict[Variant, int] = {"B": MAX_BATCH_PROBLEMS}
MAX_TOKENS: dict[Variant, int] = {"B": BATCH_MAX_TOKENS}
JUDGE_INSTRUCTION = """You compare an FDA medical device RECALL with a STATEMENT about a problem of that type of device. The statement was written without knowledge of the recall. For EACH pair decide whether the statement names the failure the recall is about.

  SAME_PROBLEM     the statement names the failure the recall addresses: the same part or function failing in the same way, even if worded differently or with less detail
  RELATED_PROBLEM  the same part, function or symptom area, plausibly connected, but not clearly the same failure
  DIFFERENT        another problem, or a statement so general that it would fit most failures of this type of device

Reply with ONLY a JSON array, one inner array per pair, in the given order, no explanations:
[["<pair_id>", "<label>"], ...]"""  # noqa: E501


# ---------------------------------------------------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------------------------------------------------


class Problem(TypedDict):
    """One statement of a text."""

    problem: str  # one sentence: which part or function fails and how
    reports: list[str]  # the numbers the writer cites: R1.. for reports, P1.. for earlier recalls


class Task(NamedTuple):
    """One text to write."""

    variant: Variant
    key: str  # unit_id; the product code for the variant T; "<unit_id>#<batch>" for the variant B
    prompt: str | None  # None: nothing to read, the text is empty without a call


# ---------------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------------


def percent(share: float) -> str:
    """A share as text with one decimal, such as 12.3%."""
    return f"{100 * share:.1f}%"


def month_name(mi: MonthIndex) -> str:
    """A month index as text, such as 2017-03."""
    return f"{mi // 12}-{mi % 12 + 1:02d}"


def model_tag(model: str) -> str:
    """The model id as a part of a file name, such as gemma_4_31b_it."""
    return re.sub(r"[^a-z0-9]+", "_", model.split("/")[-1].lower()).strip("_")


def texts_path() -> Path:
    """The file of the texts of the writer."""
    return BENCH_DIR / f"{PREFIX}_texts__{model_tag(WRITER)}.jsonl"


def judged_path() -> Path:
    """The file of the answers of the judge to the texts of the writer."""
    return BENCH_DIR / f"{PREFIX}_judged__{model_tag(WRITER)}__by_{model_tag(JUDGE)}.jsonl"


def seed_of(text: str) -> int:
    """A fixed random seed for a text, the same in every run."""
    return int(hashlib.sha1(text.encode()).hexdigest()[:12], 16)


@cache
def firm_pattern(firm: str | None) -> re.Pattern[str] | None:
    """Pattern that finds every part of the firm name of four or more letters or digits; None if it has none."""
    tokens = sorted(set(re.findall(FIRM_TOKEN, firm or "")), key=len, reverse=True)
    return re.compile("|".join(re.escape(token) for token in tokens), flags=re.IGNORECASE) if tokens else None


def mask(text: str, firm: str | None) -> str:
    """Replace the parts of the firm name in the text by [FIRM]."""
    pattern = firm_pattern(firm)
    return pattern.sub("[FIRM]", text) if pattern is not None else text


def with_entry(frame: pd.DataFrame, entry_of_box: pd.DataFrame) -> pd.DataFrame:
    """Add the list entry of each box (columns firm_key, product_code); a box without one is its own entry."""
    frame = frame.merge(entry_of_box, on=BOX, how="left")
    frame["entry"] = frame.entry.fillna(frame.product_code + ":" + frame.firm_key)
    return frame


def entry_of_box(year: int) -> pd.DataFrame:
    """The list entry of every box in one list year: firm_key, product_code, entry."""
    return pd.read_parquet(BENCH_DIR / f"box_entries_{year}.parquet")[[*BOX, "entry"]]


# ---------------------------------------------------------------------------------------------------------------------
# Step inputs: the units and what the writer reads
# ---------------------------------------------------------------------------------------------------------------------


def recalled_units(year: int) -> pd.DataFrame:
    """Recalls of a year without a list, with the entries a list would plausibly hold (section 92, training only).

    An entry needs a report in the 12 months before the list date, and an earlier public recall or at least
    MIN_TRAINING_REPORTS of these reports. At most MAX_TRAINING_UNITS units are drawn at random.

    Returns:
        The columns of caught_units; history is true when the entry has an earlier public recall.
    """
    recalls = pd.read_parquet(PRED / "recalls.parquet")[["res_event_number", "day_init", "day_public"]]
    recall_boxes = pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", *BOX]]
    entries = with_entry(recall_boxes.merge(recalls, on="res_event_number"), entry_of_box(year))
    earlier = {str(entry): days.to_numpy() for entry, days in entries.groupby("entry").day_public}
    entries["list_mi"] = [day_to_mi(day) for day in entries.day_init]
    units = entries[entries.list_mi // 12 == year][["res_event_number", "entry", "list_mi"]].drop_duplicates()
    boxes = entry_of_box(year)
    boxes = boxes[boxes.entry.isin(set(units.entry))]
    reports = candidate_reports(boxes, mi_to_day(year * 12) - RECENT_DAYS, mi_to_day((year + 1) * 12))
    days_of = {
        str(entry): days.to_numpy() for entry, days in reports.merge(boxes, on=BOX).groupby("entry").day_received
    }
    list_days = [mi_to_day(mi) for mi in units.list_mi]
    none = np.array([], dtype=int)
    units["history"] = [bool((earlier.get(entry, none) < day).any()) for entry, day in zip(units.entry, list_days)]
    received = [days_of.get(entry, none) for entry in units.entry]
    units["n12"] = [int(((days < day) & (days >= day - RECENT_DAYS)).sum()) for days, day in zip(received, list_days)]
    units = units[(units.n12 > 0) & (units.history | (units.n12 >= MIN_TRAINING_REPORTS))].drop(columns="n12")
    units["unit_id"] = units.entry + "@" + units.list_mi.astype(str)
    names = np.sort(units.unit_id.unique())
    drawn = np.random.default_rng(year).permutation(names)[:MAX_TRAINING_UNITS]
    return units[units.unit_id.isin(set(drawn))].assign(cohort=year)


def caught_units() -> pd.DataFrame:
    """The recalls the adopted dynamic list caught through an entry with MAUDE reports, one row per listed entry.

    Returns:
        res_event_number, cohort, history (the recall has recall history), entry, list_mi (month of initiation),
        unit_id (entry and list month: one text is written per unit_id).
    """
    if max(COHORTS) < min(DEV):
        units = pd.concat([recalled_units(year) for year in COHORTS], ignore_index=True)
        return units.sort_values(["cohort", "res_event_number", "entry"], ignore_index=True)
    events = pd.read_parquet(BENCH_DIR / "entry_list_events.parquet")
    events = events[(events.kind == "dynamic") & events.cohort.isin(COHORTS) & events.on_adopted]
    recalls = pd.read_parquet(PRED / "recalls.parquet")[["res_event_number", "day_init"]]
    recall_boxes = pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", *BOX]]
    listed = pd.read_parquet(BENCH_DIR / "entry_list_months.parquet")
    listed = listed[listed.kind == "dynamic"]
    per_year: list[pd.DataFrame] = []
    for year in COHORTS:
        of_year = events[events.cohort == year][["res_event_number", "cohort", "history"]].merge(
            recalls, on="res_event_number"
        )
        of_year["list_mi"] = [day_to_mi(day) for day in of_year.day_init]
        entries = with_entry(recall_boxes.merge(of_year, on="res_event_number"), entry_of_box(year))
        entries = entries[["res_event_number", "cohort", "history", "entry", "list_mi"]].drop_duplicates()
        on_list = listed[listed.cohort == year][["entry", "list_mi"]].drop_duplicates()
        per_year.append(entries.merge(on_list, on=["entry", "list_mi"]))
    units = pd.concat(per_year, ignore_index=True)
    units["unit_id"] = units.entry + "@" + units.list_mi.astype(str)
    return units.sort_values(["cohort", "res_event_number", "entry"], ignore_index=True)


def units_of_year(units: pd.DataFrame, year: int) -> list[tuple[str, str, MonthIndex]]:
    """(unit_id, entry, list month) of every unit of one list year."""
    of_year = units[units.cohort == year].drop_duplicates("unit_id")
    return [
        (str(unit_id), str(entry), int(list_mi))
        for unit_id, entry, list_mi in zip(of_year.unit_id, of_year.entry, of_year.list_mi)
    ]


def by_entry(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The rows of a table per list entry (column entry)."""
    return {str(entry): rows for entry, rows in frame.groupby("entry")}


def boxes_of_entries(units: pd.DataFrame) -> pd.DataFrame:
    """Every box of the listed entries: cohort, firm_key, product_code, entry."""
    per_year: list[pd.DataFrame] = []
    for year in COHORTS:
        boxes = entry_of_box(year)
        per_year.append(boxes[boxes.entry.isin(set(units.entry[units.cohort == year]))].assign(cohort=year))
    return pd.concat(per_year, ignore_index=True)


def candidate_reports(boxes: pd.DataFrame, first_day: Day, last_day: Day) -> pd.DataFrame:
    """The reports of the given boxes received from `first_day` to before `last_day`.

    Returns:
        mdr_report_key, day_received, event_type, mfr_n, firm_key, product_code, shard (name of the report file).
    """
    firm_keys = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]]
    wanted = boxes[BOX].drop_duplicates()
    codes = set(wanted.product_code)
    parts: list[pd.DataFrame] = []
    for report_file in sorted((PRED / "reports").glob("*.parquet")):
        reports = pd.read_parquet(
            report_file, columns=["mdr_report_key", "day_received", "product_code", "mfr_n", "event_type"]
        )
        reports = reports[
            reports.product_code.isin(codes) & (reports.day_received >= first_day) & (reports.day_received < last_day)
        ]
        reports = reports.merge(firm_keys, on="mfr_n").merge(wanted, on=BOX)
        parts.append(reports.assign(shard=report_file.name))
    return pd.concat(parts, ignore_index=True)


def pick_reports(
    recent: pd.DataFrame, older: pd.DataFrame, rng: np.random.Generator, limit: int = MAX_REPORTS
) -> pd.DataFrame:
    """The reports read for one unit, newest first.

    Args:
        recent: the reports of the 12 months before the list date, newest first.
        older: the reports before that, newest first.
        rng: draws the reports that are not among the newest.
        limit: the most reports to read.

    Returns:
        All recent reports when they are at most MAX_REPORTS, filled up to MAX_REPORTS with the newest older ones; all
        recent reports when they are at most `limit`; otherwise the newest half of `limit` and a random draw from the
        rest of the recent ones.
    """
    if len(recent) <= MAX_REPORTS:
        return pd.concat([recent, older.iloc[: MAX_REPORTS - len(recent)]], ignore_index=True)
    if len(recent) <= limit:
        return recent.reset_index(drop=True)
    newest = limit // 2
    drawn = np.sort(rng.choice(np.arange(newest, len(recent)), limit - newest, replace=False))
    return pd.concat([recent.iloc[:newest], recent.iloc[drawn]], ignore_index=True)


def select_reports(
    units: pd.DataFrame, boxes: pd.DataFrame, candidates: pd.DataFrame, limit: int = MAX_REPORTS
) -> pd.DataFrame:
    """The reports read for every unit, at most `limit` per unit.

    Returns:
        unit_id, list_day, label (R1 is the newest), mdr_report_key, day_received, event_type, mfr_n, shard, and per
        unit n12 / n36 (reports of the entry in the 12 / 36 months before the list date).
    """
    selected: list[pd.DataFrame] = []
    for year in COHORTS:
        of_entry = candidates.merge(boxes[boxes.cohort == year], on=BOX).sort_values(
            ["day_received", "mdr_report_key"], ascending=False
        )
        reports_of = by_entry(of_entry)
        for unit_id, entry, list_mi in units_of_year(units, year):
            reports = reports_of.get(entry)
            if reports is None:
                continue
            list_day = mi_to_day(list_mi)
            recent = reports[(reports.day_received < list_day) & (reports.day_received >= list_day - RECENT_DAYS)]
            older = reports[
                (reports.day_received < list_day - RECENT_DAYS) & (reports.day_received >= list_day - OLDEST_DAYS)
            ]
            picked = pick_reports(recent, older, np.random.default_rng(seed_of(unit_id)), limit)
            picked = picked[["mdr_report_key", "day_received", "event_type", "mfr_n", "shard"]].assign(
                unit_id=unit_id, list_day=list_day, n12=len(recent), n36=len(recent) + len(older)
            )
            picked["label"] = [f"R{position + 1}" for position in range(len(picked))]
            selected.append(picked)
    return pd.concat(selected, ignore_index=True)


def visible_texts(selected: pd.DataFrame) -> pd.DataFrame:
    """The two texts of every selected report as they were visible on the list date of its unit (rule D).

    Returns:
        unit_id, mdr_report_key, desc (the first event description), mfr (the latest manufacturer narrative); a
        missing text is "".
    """
    parts: list[pd.DataFrame] = []
    for shard, of_shard in selected.groupby("shard"):
        texts = pd.read_parquet(PRED / "texts" / cast(str, shard))
        texts = texts[texts.mdr_report_key.isin(set(of_shard.mdr_report_key))]
        parts.append(of_shard[["unit_id", "mdr_report_key", "list_day"]].merge(texts, on="mdr_report_key"))
    texts = pd.concat(parts, ignore_index=True)
    texts = texts[texts.day < texts.list_day].sort_values("seq")
    report = ["unit_id", "mdr_report_key"]
    first_description = texts[texts.kind == "desc"].drop_duplicates(report, keep="first")
    latest_narrative = texts[texts.kind == "mfr"].drop_duplicates(report, keep="last")
    both = first_description[[*report, "text"]].merge(
        latest_narrative[[*report, "text"]], on=report, how="outer", suffixes=("_desc", "_mfr")
    )
    return both.rename(columns={"text_desc": "desc", "text_mfr": "mfr"}).fillna({"desc": "", "mfr": ""})


def shown_text(text: str, firm: str | None) -> str:
    """A report text as the writer sees it: firm name masked, line breaks removed, cut to TEXT_LENGTH."""
    return " ".join(mask(text[:MASKED_LENGTH], firm).split())[:TEXT_LENGTH]


def render_report(label: str, day_received: Day, event_type: str, firm: str | None, desc: str, mfr: str) -> str:
    """One report as the writer sees it."""
    lines = [f"{label} | received {month_name(day_to_mi(day_received))} | {event_type or 'type not given'}"]
    if desc:
        lines.append("EVENT: " + shown_text(desc, firm))
    if mfr:
        lines.append("MANUFACTURER: " + shown_text(mfr, firm))
    return "\n".join(lines)


def with_rendering(selected: pd.DataFrame) -> pd.DataFrame:
    """The selected reports with the column `shown`: each report as the writer sees it."""
    selected = selected.merge(visible_texts(selected), on=["unit_id", "mdr_report_key"], how="left").fillna(
        {"desc": "", "mfr": ""}
    )
    selected["shown"] = [
        render_report(str(label), int(day), str(event_type), str(firm), str(desc), str(mfr))
        for label, day, event_type, firm, desc, mfr in zip(
            selected.label, selected.day_received, selected.event_type, selected.mfr_n, selected.desc, selected.mfr
        )
    ]
    return selected


def report_blocks(selected: pd.DataFrame) -> pd.DataFrame:
    """Per unit the reports as one text block.

    Returns:
        unit_id, reports (the block), report_keys (JSON: label -> mdr_report_key), n12, n36, n_shown, firm_name (the
        most frequent manufacturer name on the shown reports).
    """
    rows = []
    for unit_id, reports in with_rendering(selected).groupby("unit_id", sort=False):
        rows.append(
            {
                "unit_id": unit_id,
                "reports": "\n\n".join(reports.shown),
                "report_keys": json.dumps(dict(zip(reports.label, reports.mdr_report_key))),
                "n12": int(reports.n12.iloc[0]),
                "n36": int(reports.n36.iloc[0]),
                "n_shown": len(reports),
                "firm_name": reports.mfr_n.mode().iloc[0],
            }
        )
    return pd.DataFrame(rows)


def batch_blocks(selected: pd.DataFrame) -> pd.DataFrame:
    """The reports of the text W in batches of BATCH_SIZE, newest batch first.

    Returns:
        unit_id, batch (from 1), n_batches, n_read (reports of the unit in all batches), reports (the block of the
        batch), report_keys (JSON: label -> mdr_report_key), span (labels and months of the batch as text).
    """
    rendered = with_rendering(selected)
    rendered["batch"] = rendered.groupby("unit_id").cumcount() // BATCH_SIZE + 1
    rows = []
    for (unit_id, batch), reports in rendered.groupby(["unit_id", "batch"], sort=False):
        first_month = month_name(day_to_mi(int(reports.day_received.min())))
        last_month = month_name(day_to_mi(int(reports.day_received.max())))
        labels = f"reports {reports.label.iloc[0]} to {reports.label.iloc[-1]}"
        rows.append(
            {
                "unit_id": unit_id,
                "batch": batch,
                "reports": "\n\n".join(reports.shown),
                "report_keys": json.dumps(dict(zip(reports.label, reports.mdr_report_key))),
                "span": f"{labels}, received {first_month} to {last_month}",
            }
        )
    batches = pd.DataFrame(rows)
    batches["n_batches"] = batches.groupby("unit_id").batch.transform("max")
    batches["n_read"] = batches.unit_id.map(rendered.groupby("unit_id").size())
    return batches


def warning_reports(units: pd.DataFrame) -> pd.DataFrame:
    """The reports that both linking judges call the problem of a recall, received before its list date.

    Read with the function of 95_knowable.py (section 80): strict verdicts of the two judge runs. Hindsight: used only
    to describe what the writer was shown, never as input of a text.

    Returns:
        res_event_number, mdr_report_key.
    """
    spec = importlib.util.spec_from_file_location("knowable", KNOWABLE_SCRIPT)
    assert spec is not None and spec.loader is not None
    knowable = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(knowable)
    recalls = units.drop_duplicates("res_event_number")
    list_day = {str(event): mi_to_day(int(mi)) for event, mi in zip(recalls.res_event_number, recalls.list_mi)}
    pairs = knowable.judge_pairs(set(list_day), list_day)
    warnings = pairs[pairs.before & pairs.strict][["res_event_number", "mdr_report_key"]]
    return warnings.drop_duplicates().reset_index(drop=True)


def brand_names(selected: pd.DataFrame) -> pd.Series:
    """Per unit the most frequent brand names on the shown reports, as a JSON list (index unit_id)."""
    parts: list[pd.DataFrame] = []
    for shard, of_shard in selected.groupby("shard"):
        index_file = REPORT_INDEX_DIR / cast(str, shard).replace(".parquet", ".csv.gz")
        index = pd.read_csv(index_file, usecols=["mdr_report_key", "brand"], dtype=str, keep_default_na=False)
        parts.append(of_shard[["unit_id", "mdr_report_key"]].merge(index, on="mdr_report_key"))
    brands = pd.concat(parts, ignore_index=True)
    brands["brand"] = brands.brand.str.upper().str.strip()
    brands = brands[brands.brand != ""]
    counts = brands.groupby(["unit_id", "brand"]).size().rename("n").reset_index()
    counts = counts.sort_values(["unit_id", "n", "brand"], ascending=[True, False, True])
    return counts.groupby("unit_id").brand.apply(lambda names: json.dumps(list(names)[:MAX_BRANDS]))


def top_codes(counts: Mapping[str, int]) -> list[str]:
    """The most frequent problem codes that state a problem, most frequent first (ties by name)."""
    stated = [(-n, code) for code, n in counts.items() if code not in NO_PROBLEM_CODES and n > 0]
    return [code for _, code in sorted(stated)[:MAX_PROBLEMS]]


def code_baseline(units: pd.DataFrame, boxes: pd.DataFrame) -> pd.Series:
    """Per unit the most frequent FDA problem codes of the entry in the months before the list month, as a JSON list."""
    problems = pd.read_parquet(PRED / "box_prob_D.parquet")
    result: dict[str, str] = {}
    for year in COHORTS:
        of_entry = problems.merge(boxes[boxes.cohort == year], on=BOX)
        counts_of = by_entry(of_entry)
        for unit_id, entry, list_mi in units_of_year(units, year):
            counts = counts_of.get(entry)
            if counts is None:
                continue
            months = counts[(counts.mi < list_mi) & (counts.mi >= list_mi - CODE_MONTHS)]
            per_code = {str(code): int(n) for code, n in months.groupby("problem").n.sum().items()}
            result[unit_id] = json.dumps(top_codes(per_code))
    return pd.Series(result)


def earlier_recalls(units: pd.DataFrame, boxes: pd.DataFrame) -> pd.DataFrame:
    """Per unit the latest recalls of the entry that were public before the list date.

    Returns:
        unit_id, recalls (text block, P1 is the newest), recall_events (JSON list of event numbers in that order),
        last_recall (the reason of P1, firm name masked).
    """
    recalls = pd.read_parquet(PRED / "recalls.parquet")[["res_event_number", "day_public", "firm", "reason"]]
    recall_boxes = pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", *BOX]].merge(
        recalls, on="res_event_number"
    )
    rows = []
    for year in COHORTS:
        of_entry = recall_boxes.merge(boxes[boxes.cohort == year], on=BOX).drop_duplicates(
            ["entry", "res_event_number"]
        )
        of_entry = of_entry.sort_values(["day_public", "res_event_number"], ascending=False)
        events_of = by_entry(of_entry)
        for unit_id, entry, list_mi in units_of_year(units, year):
            events = events_of.get(entry)
            if events is None:
                continue
            public = events[events.day_public < mi_to_day(list_mi)].head(MAX_EARLIER_RECALLS)
            if public.empty:
                continue
            reasons = [
                " ".join(mask(str(reason), str(firm)).split()) for reason, firm in zip(public.reason, public.firm)
            ]
            block = "\n".join(
                f"P{position + 1} | public {month_name(day_to_mi(day))} | {reason}"
                for position, (day, reason) in enumerate(zip(public.day_public, reasons))
            )
            rows.append(
                {
                    "unit_id": unit_id,
                    "recalls": block,
                    "recall_events": json.dumps(list(public.res_event_number)),
                    "last_recall": reasons[0],
                }
            )
    return pd.DataFrame(rows, columns=["unit_id", "recalls", "recall_events", "last_recall"])


def device_names() -> dict[str, str]:
    """FDA's name of every product code."""
    names = pd.read_csv(PRODUCT_CODE_CLASSIFICATION, dtype=str, keep_default_na=False)
    return dict(zip(names.product_code, names.device_name))


def build_inputs() -> None:
    """Write the units and, per unit, everything the writer and the baselines need."""
    units = caught_units()
    boxes = boxes_of_entries(units)
    list_days = [mi_to_day(mi) for mi in units.list_mi]
    candidates = candidate_reports(boxes, min(list_days) - OLDEST_DAYS, max(list_days))
    selected = select_reports(units, boxes, candidates)
    names = device_names()

    inputs = units[["unit_id", "entry", "list_mi", "cohort"]].drop_duplicates("unit_id").reset_index(drop=True)
    inputs["product_code"] = inputs.entry.str.split(":").str[0]
    inputs["device_name"] = [names.get(code) or f"product code {code}" for code in inputs.product_code]
    inputs = inputs.merge(report_blocks(selected), on="unit_id", how="left")
    inputs = inputs.merge(earlier_recalls(units, boxes), on="unit_id", how="left")
    inputs["brands"] = inputs.unit_id.map(brand_names(selected))
    inputs["codes"] = inputs.unit_id.map(code_baseline(units, boxes))
    for column in ("n12", "n36", "n_shown"):
        inputs[column] = inputs[column].fillna(0).astype(int)
    for column in ("reports", "firm_name", "recalls", "last_recall"):
        inputs[column] = inputs[column].fillna("")
    for column, empty in (("report_keys", "{}"), ("recall_events", "[]"), ("brands", "[]"), ("codes", "[]")):
        inputs[column] = inputs[column].fillna(empty)

    batches = batch_blocks(select_reports(units, boxes, candidates, WIDE_REPORTS))
    warnings = (
        warning_reports(units) if COHORTS == DEV else pd.DataFrame(columns=["res_event_number", "mdr_report_key"])
    )

    units.to_parquet(UNITS, index=False)
    inputs.to_parquet(INPUTS, index=False)
    batches.to_parquet(BATCHES, index=False)
    warnings.to_parquet(WARNINGS, index=False)
    per_year = ", ".join(f"{year}: {units.res_event_number[units.cohort == year].nunique():,}" for year in COHORTS)
    print(
        f"recalls {units.res_event_number.nunique():,} ({per_year}); pairs of recall and entry {len(units):,}; "
        f"units (entry and list month) {len(inputs):,}"
    )
    print(
        f"reports of the entry in the 12 months before: median {int(inputs.n12.median())}; "
        f"none in 12 months {percent((inputs.n12 == 0).mean())}, "
        f"none in 36 months {percent((inputs.n36 == 0).mean())}; "
        f"more than {MAX_REPORTS} in 12 months {percent((inputs.n12 > MAX_REPORTS).mean())}; "
        f"reports shown {int(inputs.n_shown.sum()):,}"
    )
    print(
        f"units with an earlier public recall {percent((inputs.last_recall != '').mean())}, "
        f"with a problem code {percent((inputs.codes != '[]').mean())}, "
        f"with a brand name {percent((inputs.brands != '[]').mean())}; "
        f"longest report block {int(inputs.reports.str.len().max()):,} characters"
    )
    read = batches.drop_duplicates("unit_id")
    print(
        f"text W: reports read {int(read.n_read.sum()):,} in {len(batches):,} batches; "
        f"units with more than one batch {percent((read.n_batches > 1).sum() / len(inputs))}; "
        f"longest batch {int(batches.reports.str.len().max()):,} characters"
    )
    print(
        f"recalls with a warning report of the linking judges before the list date "
        f"{warnings.res_event_number.nunique():,}"
    )


# ---------------------------------------------------------------------------------------------------------------------
# Calls to the models
# ---------------------------------------------------------------------------------------------------------------------


def load_key() -> str:
    """The API key from the .env file; the script stops if it is missing."""
    key = None
    with open(ENV_FILE) as lines:
        for line in lines:
            if line.startswith(KEY_NAME + "="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        sys.exit(f"{KEY_NAME} is missing in .env")
    return key


def chat(model: str, prompt: str, max_tokens: int, key: str) -> str | None:
    """One answer of a model to one prompt; None if the call failed."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        response = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=600)
        if response.status_code != 200:
            return None
        return response.json()["choices"][0]["message"].get("content") or ""
    except (requests.RequestException, KeyError, IndexError, ValueError):
        return None


def read_jsonl(path: Path) -> list:
    """Every line of a JSON lines file; [] if the file does not exist. A broken last line is skipped."""
    if not path.exists():
        return []
    rows = []
    with open(path) as lines:
        for line in lines:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Step write: the texts
# ---------------------------------------------------------------------------------------------------------------------


def unit_rows(inputs: pd.DataFrame) -> list[UnitRow]:
    """The rows of the inputs table, one dict per unit."""
    return cast(list[UnitRow], inputs.to_dict("records"))


def writer_prompt(variant: Variant, unit: UnitRow) -> str | None:
    """The prompt of one text for one row of the inputs; None if the variant has nothing to read for this unit."""
    device = f"DEVICE TYPE (FDA product code name): {unit['device_name']}"
    if variant == "T":
        return f"{device}\n\n{TASK['T']}"
    if not unit["reports"]:
        return None  # no report before the list date: no text from reports, and no firm or brand name for the probe
    if variant == "M":
        brands = ", ".join(json.loads(unit["brands"])) or "not given"
        month = month_name(unit["list_mi"])
        return f"MANUFACTURER: {unit['firm_name']}\nPRODUCT NAMES: {brands}\n{device}\nDATE: {month}\n\n{TASK['M']}"
    shown = f"REPORTS ({unit['n_shown']} shown; {unit['n12']} were received in the 12 months before):"
    prompt = f"{INTRO[variant]}\n\n{device}\n\n{shown}\n\n{unit['reports']}"
    if variant == "H":
        prompt += "\n\nEARLIER RECALLS:\n" + (unit["recalls"] or "none")
    return f"{prompt}\n\n{TASK[variant]}"


def parse_problems(content: str, limit: int = MAX_PROBLEMS) -> list[Problem] | None:
    """The problems of an answer of the writer, at most `limit`; None if the answer is not the asked JSON."""
    found = re.search(r"\{.*\}", content, flags=re.DOTALL)
    if found is None:
        return None
    try:
        answer = json.loads(found.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(answer, dict) or not isinstance(answer.get("problems"), list):
        return None
    problems: list[Problem] = []
    for item in answer["problems"]:
        if not isinstance(item, dict) or not str(item.get("problem") or "").strip():
            return None
        cited = item.get("reports")
        problems.append(
            {
                "problem": " ".join(str(item["problem"]).split()),
                "reports": [str(label).strip().upper() for label in cited] if isinstance(cited, list) else [],
            }
        )
    return problems[:limit]


def batch_key(unit_id: str, batch: int) -> str:
    """The key of the list of one batch in the texts file."""
    return f"{unit_id}#{batch}"


def batch_problems(texts: Mapping[tuple[str, str], list[Problem]], unit_id: str) -> list[list[Problem]]:
    """The lists of the batches of one unit that are written, in batch order (the newest batch first)."""
    lists: list[list[Problem]] = []
    while ("B", batch_key(unit_id, len(lists) + 1)) in texts:
        lists.append(texts[("B", batch_key(unit_id, len(lists) + 1))])
    return lists


def batch_tasks(inputs: pd.DataFrame, batches: pd.DataFrame) -> list[Task]:
    """The list of every batch of every unit (stage 1 of the text W)."""
    device_of = dict(zip(inputs.unit_id, inputs.device_name))
    tasks: list[Task] = []
    for batch in unit_rows(batches):
        device = f"DEVICE TYPE (FDA product code name): {device_of[batch['unit_id']]}"
        shown = f"REPORTS (batch {batch['batch']} of {batch['n_batches']}; {batch['span']}):"
        prompt = f"{INTRO['B']}\n\n{device}\n\n{shown}\n\n{batch['reports']}\n\n{TASK['B']}"
        tasks.append(Task("B", batch_key(batch["unit_id"], batch["batch"]), prompt))
    return tasks


def pick_prompt(unit: UnitRow, unit_batches: list[UnitRow], lists: list[list[Problem]]) -> str | None:
    """The prompt of the text W (stage 2) for one unit; None if no batch list names a problem.

    Args:
        unit: the row of the inputs table.
        unit_batches: the rows of the batch table of the unit, in batch order.
        lists: the list written for each of these batches, in the same order.
    """
    if not any(lists):
        return None
    rendered = []
    for batch, problems in zip(unit_batches, lists):
        lines = [f"- {problem['problem']} [{', '.join(problem['reports'])}]" for problem in problems]
        rendered.append(f"BATCH {batch['batch']} ({batch['span']}):\n" + ("\n".join(lines) or "(no device problem)"))
    read = (
        f"REPORTS: {unit_batches[0]['n_read']} read in {len(unit_batches)} batches; "
        f"{unit['n12']} were received in the 12 months before."
    )
    device = f"DEVICE TYPE (FDA product code name): {unit['device_name']}"
    return f"{INTRO['W']}\n\n{device}\n\n{read}\n\n" + "\n\n".join(rendered) + f"\n\n{TASK['W']}"


def pick_tasks(
    inputs: pd.DataFrame, batches: pd.DataFrame, texts: Mapping[tuple[str, str], list[Problem]]
) -> list[Task]:
    """The text W of every unit (stage 2); needs the lists of all its batches."""
    batches_of: dict[str, list[UnitRow]] = {}
    for batch in unit_rows(batches.sort_values(["unit_id", "batch"])):
        batches_of.setdefault(batch["unit_id"], []).append(batch)
    tasks: list[Task] = []
    for unit in unit_rows(inputs):
        unit_batches = batches_of.get(unit["unit_id"], [])
        lists = batch_problems(texts, unit["unit_id"])
        assert len(lists) == len(unit_batches), f"batch lists of {unit['unit_id']} are not complete"
        tasks.append(Task("W", unit["unit_id"], pick_prompt(unit, unit_batches, lists) if unit_batches else None))
    return tasks


def writer_tasks(inputs: pd.DataFrame) -> list[Task]:
    """The texts of section 86: R, H and M per unit, T per product code (training years: only R and H)."""
    tasks: list[Task] = []
    training = max(COHORTS) < min(DEV)
    variants: tuple[Variant, ...] = ("R", "H") if training else ("R", "H", "M")
    for unit in unit_rows(inputs):
        for variant in variants:
            tasks.append(Task(variant, unit["unit_id"], writer_prompt(variant, unit)))
    if training:
        return tasks
    for unit in unit_rows(inputs.drop_duplicates("product_code")):
        tasks.append(Task("T", unit["product_code"], writer_prompt("T", unit)))
    return tasks


def write_text(task: Task, key: str) -> dict | None:
    """The text of one task as a row of the texts file; None if no try gave a valid answer."""
    if task.prompt is None:
        return {"variant": task.variant, "key": task.key, "problems": [], "called": False}
    for attempt in range(ATTEMPTS):
        content = chat(WRITER, task.prompt, MAX_TOKENS.get(task.variant, WRITER_MAX_TOKENS), key)
        limit = PROBLEM_LIMIT.get(task.variant, MAX_PROBLEMS)
        problems = parse_problems(content, limit) if content is not None else None
        if problems is not None:
            return {"variant": task.variant, "key": task.key, "problems": problems, "called": True}
        time.sleep(10 * (attempt + 1))
    return None


def run_tasks(tasks: list[Task], key: str, workers: int) -> int:
    """Write every text of `tasks` that is not in the texts file yet and append it; returns the number that failed."""
    done = {(row["variant"], row["key"]) for row in read_jsonl(texts_path())}
    todo = [task for task in tasks if (task.variant, task.key) not in done]
    print(f"writer {WRITER}: texts {len(tasks):,}, done {len(tasks) - len(todo):,}, to write {len(todo):,}", flush=True)
    n_ok = n_failed = 0
    with open(texts_path(), "a") as out, ThreadPoolExecutor(workers) as executor:
        # in the order the answers arrive, so that a slow call does not hold back the texts that are finished
        for finished in as_completed([executor.submit(write_text, task, key) for task in todo]):
            row = finished.result()
            if row is None:
                n_failed += 1
            else:
                out.write(json.dumps(row) + "\n")
                out.flush()
                n_ok += 1
            if (n_ok + n_failed) % PROGRESS_EVERY == 0:
                print(f"texts ok {n_ok} failed {n_failed}", flush=True)
    print(f"DONE texts ok {n_ok} failed {n_failed}", flush=True)
    return n_failed


def write_texts(workers: int) -> None:
    """Write the texts of section 86 and the batch lists, then the text W from the lists."""
    key = load_key()
    inputs, batches = pd.read_parquet(INPUTS), pd.read_parquet(BATCHES)
    if run_tasks([*writer_tasks(inputs), *batch_tasks(inputs, batches)], key, workers):
        sys.exit("some texts failed: run the step write again before the text W is written")
    run_tasks(pick_tasks(inputs, batches, load_texts()), key, workers)


# ---------------------------------------------------------------------------------------------------------------------
# Step judge: every statement against the reason of the recall
# ---------------------------------------------------------------------------------------------------------------------


def load_texts() -> dict[tuple[str, str], list[Problem]]:
    """The texts of the writer: (variant, key) -> problems."""
    return {(row["variant"], row["key"]): row["problems"] for row in read_jsonl(texts_path())}


def chance_donors(inputs: pd.DataFrame, texts: Mapping[tuple[str, str], list[Problem]]) -> dict[str, str]:
    """Per unit another unit whose R text stands in as the chance text: another product code and another owner."""
    with_text = inputs[[bool(texts.get(("R", unit_id))) for unit_id in inputs.unit_id]].sort_values("unit_id")
    owner_of_donor = with_text.entry.str.split(":", n=1).str[1]
    donors: dict[str, str] = {}
    for unit in unit_rows(inputs):
        owner = unit["entry"].split(":", 1)[1]
        others = with_text.unit_id[(with_text.product_code != unit["product_code"]) & (owner_of_donor != owner)]
        donors[unit["unit_id"]] = str(np.random.default_rng(seed_of(unit["unit_id"])).choice(others.to_numpy()))
    return donors


def unit_statements(
    unit: UnitRow, texts: Mapping[tuple[str, str], list[Problem]], donor: str
) -> list[tuple[Source, int, str]]:
    """Every statement of one unit: (source, rank within the source starting at 1, statement)."""
    unit_id, product_code = unit["unit_id"], unit["product_code"]
    by_source: dict[Source, list[str]] = {
        "R": [problem["problem"] for problem in texts.get(("R", unit_id), [])],
        "W": [problem["problem"] for problem in texts.get(("W", unit_id), [])],
        "H": [problem["problem"] for problem in texts.get(("H", unit_id), [])],
        "T": [problem["problem"] for problem in texts.get(("T", product_code), [])],
        "M": [problem["problem"] for problem in texts.get(("M", unit_id), [])],
        CODES: json.loads(unit["codes"]),
        LAST_RECALL: [unit["last_recall"]] if unit["last_recall"] else [],
        CHANCE: [problem["problem"] for problem in texts.get(("R", donor), [])],
        FOUND: [problem["problem"] for problems in batch_problems(texts, unit_id) for problem in problems],
        FOUND_BY_CHANCE: [problem["problem"] for problems in batch_problems(texts, donor) for problem in problems],
    }
    return [
        (source, rank, statement)
        for source, statements in by_source.items()
        for rank, statement in enumerate(statements, start=1)
    ]


def pair_id(res_event_number: str, device_name: str, statement: str) -> str:
    """The id of one comparison: the same recall, device type and statement are judged once."""
    return hashlib.sha1(f"{res_event_number}\n{device_name}\n{statement}".encode()).hexdigest()[:16]


def all_statements() -> pd.DataFrame:
    """One row per recall, listed entry, source and statement.

    Returns:
        res_event_number, unit_id, source, rank, statement, device_name, reason (of the recall), pair_id.
    """
    units = pd.read_parquet(UNITS)
    inputs = pd.read_parquet(INPUTS)
    batches = pd.read_parquet(BATCHES)
    texts = load_texts()
    first_stage = [*writer_tasks(inputs), *batch_tasks(inputs, batches)]
    missing = [task for task in first_stage if (task.variant, task.key) not in texts]
    if not missing:
        missing = [task for task in pick_tasks(inputs, batches, texts) if (task.variant, task.key) not in texts]
    if missing:
        sys.exit(f"{len(missing):,} texts are not written yet: run the step write again")
    donors = chance_donors(inputs, texts)
    per_unit = pd.DataFrame(
        [
            (unit["unit_id"], unit["device_name"], source, rank, statement)
            for unit in unit_rows(inputs)
            for source, rank, statement in unit_statements(unit, texts, donors[unit["unit_id"]])
        ],
        columns=["unit_id", "device_name", "source", "rank", "statement"],
    )
    reasons = pd.read_parquet(PRED / "recalls.parquet")[["res_event_number", "reason"]]
    statements = (
        units[["res_event_number", "unit_id"]].merge(per_unit, on="unit_id").merge(reasons, on="res_event_number")
    )
    statements["pair_id"] = [
        pair_id(event, device, statement)
        for event, device, statement in zip(statements.res_event_number, statements.device_name, statements.statement)
    ]
    return statements


def judge_prompt(pairs: pd.DataFrame) -> str:
    """The prompt for a batch of pairs (columns pair_id, device_name, reason, statement)."""
    rendered = [
        f"pair_id={pair.pair_id}\nDEVICE TYPE: {pair.device_name}\n"
        f"RECALL REASON: {' '.join(str(pair.reason).split())[:JUDGE_TEXT_LENGTH]}\n"
        f"STATEMENT: {' '.join(str(pair.statement).split())[:JUDGE_TEXT_LENGTH]}"
        for pair in pairs.itertuples()
    ]
    return JUDGE_INSTRUCTION + "\n\n" + "\n\n".join(rendered)


def parse_labels(content: str, pair_ids: Iterable[str]) -> list[tuple[str, Label]] | None:
    """The labels of an answer of the judge; None unless every pair of the batch has exactly one valid label."""
    found = re.search(r"\[.*\]", content, flags=re.DOTALL)
    if found is None:
        return None
    try:
        answers = json.loads(found.group(0))
    except json.JSONDecodeError:
        return None
    labels: dict[str, Label] = {}
    for answer in answers if isinstance(answers, list) else []:
        if isinstance(answer, list) and len(answer) == 2 and answer[1] in LABELS:
            labels[str(answer[0])] = cast(Label, answer[1])
    wanted = list(pair_ids)
    if set(labels) != set(wanted):
        return None
    return [(pair, labels[pair]) for pair in wanted]


def judge_batch(pairs: pd.DataFrame, key: str) -> list[tuple[str, Label]]:
    """The labels of a batch of pairs; [] if no try gave a complete answer."""
    prompt = judge_prompt(pairs)
    for attempt in range(ATTEMPTS):
        content = chat(JUDGE, prompt, 40 + 40 * len(pairs), key)
        labels = parse_labels(content, pairs.pair_id) if content is not None else None
        if labels is not None:
            return labels
        time.sleep(10 * (attempt + 1))
    return []


def judge_statements(workers: int) -> None:
    """Judge every pair that has no label yet and append the labels."""
    key = load_key()
    pairs = all_statements().drop_duplicates("pair_id")[["pair_id", "device_name", "reason", "statement"]]
    done = {row[0] for row in read_jsonl(judged_path())}
    todo = pairs[~pairs.pair_id.isin(done)].sample(frac=1, random_state=0)  # mixed, so a batch holds several sources
    batches = [todo.iloc[start : start + JUDGE_BATCH_SIZE] for start in range(0, len(todo), JUDGE_BATCH_SIZE)]
    print(f"judge {JUDGE}: pairs {len(pairs):,}, done {len(done):,}, calls {len(batches):,}", flush=True)
    n_ok = n_failed = 0
    with open(judged_path(), "a") as out, ThreadPoolExecutor(workers) as executor:
        for finished in as_completed([executor.submit(judge_batch, batch, key) for batch in batches]):
            labels = finished.result()
            if labels:
                for label in labels:
                    out.write(json.dumps(label) + "\n")
                out.flush()
                n_ok += 1
            else:
                n_failed += 1
            if (n_ok + n_failed) % PROGRESS_EVERY == 0:
                print(f"calls ok {n_ok} failed {n_failed}", flush=True)
    print(f"DONE calls ok {n_ok} failed {n_failed}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Step report
# ---------------------------------------------------------------------------------------------------------------------


def judged_statements() -> pd.DataFrame:
    """Every statement with the label of the judge (column label); stops if a pair is not judged yet."""
    statements = all_statements()
    labels = dict(read_jsonl(judged_path()))
    statements["label"] = statements.pair_id.map(labels)
    if statements.label.isna().any():
        sys.exit(f"{int(statements.label.isna().sum()):,} statements are not judged yet: run the step judge again")
    return statements


def recall_table(units: pd.DataFrame, statements: pd.DataFrame) -> pd.DataFrame:
    """One row per recall with what each source reached.

    Args:
        units: res_event_number, cohort, history (one row per listed entry of a recall).
        statements: res_event_number, source, rank, label.

    Returns:
        res_event_number, cohort, history and per source three 0/1 columns: `<source>` (matched: a statement is
        SAME_PROBLEM), `<source> direction` (SAME or RELATED), `<source> first` (the first statement of an entry is
        SAME_PROBLEM).
    """
    table = units[["res_event_number", "cohort", "history"]].drop_duplicates("res_event_number").reset_index(drop=True)
    same = statements.label == "SAME_PROBLEM"
    measures = {
        "": same,
        " direction": same | (statements.label == "RELATED_PROBLEM"),
        " first": same & (statements["rank"] == 1),
    }
    for source in ALL_SOURCES:
        for suffix, reached in measures.items():
            events = set(statements.res_event_number[(statements.source == source) & reached])
            table[source + suffix] = table.res_event_number.isin(events).astype(int)
    return table


def paired_difference(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> Interval:
    """Difference of the shares a - b in points with its 90% interval (paired Poisson bootstrap over recalls)."""
    weights = rng.poisson(1, (BOOTSTRAP_REPS, len(a)))
    low, high = np.percentile((weights @ a - weights @ b) / weights.sum(1), [5, 95])
    return 100 * float(a.mean() - b.mean()), 100 * float(low), 100 * float(high)


def difference_text(table: pd.DataFrame, a: str, b: str, rng: np.random.Generator) -> tuple[str, bool]:
    """The difference of two columns of the recall table as text, and whether its whole interval is above 0."""
    difference, low, high = paired_difference(table[a].to_numpy(), table[b].to_numpy(), rng)
    return f"{difference:+.1f} ({low:+.1f} .. {high:+.1f})", low > 0


def shares(table: pd.DataFrame, suffix: str) -> str:
    """Text table: per source the share of recalls that reached the measure, for all recalls and each group."""
    groups = {
        "all": table,
        "history": table[table.history],
        "no history": table[~table.history],
        **{str(year): table[table.cohort == year] for year in COHORTS},
    }
    rows = [
        {
            "source": SOURCE_NAME[source],
            **{name: percent(group[source + suffix].mean()) for name, group in groups.items()},
        }
        for source in SOURCES
    ]
    sizes = {"source": "recalls", **{name: f"{len(group):,}" for name, group in groups.items()}}
    return pd.DataFrame([sizes, *rows]).to_string(index=False)


def print_bar(table: pd.DataFrame, rng: np.random.Generator) -> None:
    """The bar of section 86 (R against the codes and the device type) and the comparisons read next to it."""
    over_codes, codes_passed = difference_text(table, "R", CODES, rng)
    over_type, type_passed = difference_text(table, "R", "T", rng)
    print(
        f"\n== bar of section 86 (matched, all recalls): R minus FDA problem codes {over_codes}; "
        f"R minus device type only {over_type}"
        f" -> {'PASSED' if codes_passed and type_passed else 'FAILED'}"
    )
    with_reports = table[table.has_reports]
    history = table[table.history]
    # what is compared, on which recalls, and the two columns of the recall table
    comparisons = [
        ("direction: R minus FDA problem codes", table, "R direction", CODES + " direction"),
        ("direction: R minus device type only", table, "R direction", "T direction"),
        ("R minus chance", table, "R", CHANCE),
        ("H minus R", table, "H", "R"),
        ("history side: H minus the last recall", history, "H", LAST_RECALL),
        ("history side: R minus the last recall", history, "R", LAST_RECALL),
        (f"recalls with reports ({len(with_reports):,}): R minus M", with_reports, "R", "M"),
    ]
    print("next to the bar, no bar of their own:")
    for name, recalls, a, b in comparisons:
        print(f"  {name:<45} {difference_text(recalls, a, b, rng)[0]}")
    memory, remembered = difference_text(with_reports, "M", "T", rng)
    print(
        f"  {'memory, recalls with reports: M minus T':<45} {memory}"
        f" -> {'the model remembers' if remembered else 'no sign of memory'}"
    )


def print_warnings(table: pd.DataFrame) -> None:
    """The texts next to the trace the recall left in the judge run of the linking study (section 80)."""
    knowable = pd.read_parquet(BENCH_DIR / "knowable_events.parquet")[["res_event_number", "level"]]
    traced = table.merge(knowable, on="res_event_number", how="left")
    rows = [
        {
            "trace before the list date (section 80)": WARNING_LEVEL[level],
            "recalls": len(group),
            "R matched": percent(group["R"].mean()),
            "W matched": percent(group["W"].mean()),
            "found": percent(group[FOUND].mean()),
            "R direction": percent(group["R direction"].mean()),
            "codes matched": percent(group[CODES].mean()),
        }
        for level in sorted(WARNING_LEVEL, reverse=True)
        if len(group := traced[traced.level == level])
    ]
    print("\n== by the trace of the recall in the reports\n" + pd.DataFrame(rows).to_string(index=False))


def report_keys_of(inputs: pd.DataFrame, batches: pd.DataFrame) -> dict[str, dict[str, dict[str, str]]]:
    """Per text read from reports and unit: report number -> mdr_report_key. R and H read the same reports."""
    shown = {str(unit_id): json.loads(keys) for unit_id, keys in zip(inputs.unit_id, inputs.report_keys)}
    wide: dict[str, dict[str, str]] = {str(unit_id): {} for unit_id in inputs.unit_id}
    for unit_id, keys in zip(batches.unit_id, batches.report_keys):
        wide[str(unit_id)].update(json.loads(keys))
    return {"R": shown, "H": shown, "W": wide}


def print_wide(table: pd.DataFrame, rng: np.random.Generator) -> None:
    """The bar of section 89 (W against R) and the diagnostics read next to it."""
    over_r, passed = difference_text(table, "W", "R", rng)
    print(f"\n== bar of section 89 (matched, all recalls): W minus R {over_r} -> {'PASSED' if passed else 'FAILED'}")
    many = table[table.n12 > MAX_REPORTS]
    few = table[table.n12 <= MAX_REPORTS]
    comparisons = [
        (f"more than {MAX_REPORTS} reports in 12 months ({len(many):,}): W minus R", many, "W", "R"),
        (f"at most {MAX_REPORTS} ({len(few):,}; same reports, two stages): W minus R", few, "W", "R"),
        ("W minus FDA problem codes", table, "W", CODES),
        ("found minus W (lost by the choice of three)", table, FOUND, "W"),
        ("found minus found by chance", table, FOUND, FOUND_BY_CHANCE),
    ]
    print("next to the bar:")
    for name, recalls, a, b in comparisons:
        print(f"  {name:<62} {difference_text(recalls, a, b, rng)[0]}")
    print(
        f"  a statement of the batch lists names the problem of the recall for {percent(table[FOUND].mean())} "
        f"(more than {MAX_REPORTS} reports {percent(many[FOUND].mean())}, at most {percent(few[FOUND].mean())}); "
        f"the lists of another device for {percent(table[FOUND_BY_CHANCE].mean())}"
    )


def print_evidence(
    units: pd.DataFrame, keys_of: Mapping[str, Mapping[str, Mapping[str, str]]], table: pd.DataFrame
) -> None:
    """For the recalls with a warning report of the linking judges: was it read, was it cited, and the match then."""
    texts = load_texts()
    warned = pd.read_parquet(WARNINGS).groupby("res_event_number").mdr_report_key.apply(set)
    matched = table.set_index("res_event_number")
    rows = []
    for variant in ("R", "W"):
        read: dict[str, bool] = {}
        cited: dict[str, bool] = {}
        for event, unit_id in zip(units.res_event_number, units.unit_id):
            if event not in warned.index:
                continue
            keys = keys_of[variant][unit_id]
            cited_keys = {
                keys[label] for problem in texts[(variant, unit_id)] for label in problem["reports"] if label in keys
            }
            read[event] = read.get(event, False) or bool(warned[event] & set(keys.values()))
            cited[event] = cited.get(event, False) or bool(warned[event] & cited_keys)
        frame = pd.DataFrame({"read": read, "cited": cited}).join(matched[variant].rename("matched"))
        rows.append(
            {
                "text": SOURCE_NAME[variant],
                "recalls": len(frame),
                "warning report read": percent(frame["read"].mean()),
                "cited": percent(frame.cited.mean()),
                "matched if cited": percent(frame.matched[frame.cited].mean()),
                "if read, not cited": percent(frame.matched[frame["read"] & ~frame.cited].mean()),
                "if not read": percent(frame.matched[~frame["read"]].mean()),
                "matched, all": percent(frame.matched.mean()),
            }
        )
    print(
        "\n== recalls with a warning report of the linking judges before the list date (hindsight)\n"
        + pd.DataFrame(rows).to_string(index=False)
    )


def print_texts(
    inputs: pd.DataFrame, keys_of: Mapping[str, Mapping[str, Mapping[str, str]]], statements: pd.DataFrame
) -> None:
    """Counts on the texts themselves: empty texts, statements, citations, labels per source."""
    texts = load_texts()
    with_reports = [str(unit_id) for unit_id in inputs.unit_id[inputs.reports != ""]]
    for variant in ("R", "H", "W"):
        written = [texts[(variant, unit_id)] for unit_id in with_reports]
        cited = [
            (label, keys_of[variant][unit_id])
            for unit_id in with_reports
            for problem in texts[(variant, unit_id)]
            for label in problem["reports"]
        ]
        valid = [label in keys or label.startswith("P") for label, keys in cited]
        uncited = [not problem["reports"] for problems in written for problem in problems]
        print(
            f"{variant}: units with reports {len(written):,}, empty text {percent(np.mean([not p for p in written]))}, "
            f"statements per text {np.mean([len(p) for p in written]):.2f}, "
            f"statements without a cited report {percent(np.mean(uncited))}, "
            f"cited numbers that exist {percent(np.mean(valid))}"
        )
    lists = [problems for unit_id in with_reports for problems in batch_problems(texts, unit_id)]
    print(
        f"batch lists: {len(lists):,}, statements per list {np.mean([len(problems) for problems in lists]):.2f}, "
        f"per unit {sum(len(problems) for problems in lists) / len(with_reports):.1f}"
    )
    labels = pd.crosstab(statements.source.map(SOURCE_NAME), statements.label, normalize="index").reindex(
        index=[SOURCE_NAME[source] for source in ALL_SOURCES], columns=list(LABELS), fill_value=0
    )
    print("\n== labels per statement (share of the statements of a source)\n" + (100 * labels).round(1).to_string())


def report() -> None:
    """Print the shares per source and the bars of sections 86 and 89; store the table of recalls."""
    pd.set_option("display.width", 250)
    units = pd.read_parquet(UNITS)
    inputs = pd.read_parquet(INPUTS)
    batches = pd.read_parquet(BATCHES)
    statements = judged_statements()
    table = recall_table(units, statements)
    with_reports = set(units.res_event_number[units.unit_id.isin(set(inputs.unit_id[inputs.reports != ""]))])
    table["has_reports"] = table.res_event_number.isin(with_reports)
    # reports of the 12 months before, of the listed entry of the recall that has the most
    reports_12_months = units.merge(inputs[["unit_id", "n12"]], on="unit_id").groupby("res_event_number").n12.max()
    table["n12"] = table.res_event_number.map(reports_12_months)
    table.to_parquet(EVENTS, index=False)
    keys_of = report_keys_of(inputs, batches)
    rng = np.random.default_rng(0)
    print(
        f"writer {WRITER}, judge {JUDGE}; recalls {len(table):,}, with a report before the list date "
        f"{int(table.has_reports.sum()):,}; statements {len(statements):,}, "
        f"pairs judged {statements.pair_id.nunique():,}"
    )
    print("\n== matched: a statement names the problem of the recall (SAME_PROBLEM)\n" + shares(table, ""))
    print("\n== direction: SAME_PROBLEM or RELATED_PROBLEM\n" + shares(table, " direction"))
    print("\n== first statement alone (SAME_PROBLEM)\n" + shares(table, " first"))
    print_bar(table, rng)
    print_wide(table, rng)
    print_warnings(table)
    print_evidence(units, keys_of, table)
    print()
    print_texts(inputs, keys_of, statements)


# ---------------------------------------------------------------------------------------------------------------------
# Step sample: pairs for labelling by hand
# ---------------------------------------------------------------------------------------------------------------------


def draw_gold_sample() -> None:
    """Draw judged pairs for labelling by hand: a booklet without the judge's answer and the key next to it."""
    if GOLD_BOOKLET.exists():
        sys.exit(f"{GOLD_BOOKLET.name} exists: it may hold labels, move it away before a new draw")
    statements = judged_statements()
    pairs = statements[statements.source.isin(GOLD_SOURCES)].drop_duplicates("pair_id")
    drawn = pd.concat(
        [pairs[pairs.label == label].sample(count, random_state=0) for label, count in GOLD_DRAW.items()]
    ).sample(frac=1, random_state=0)
    booklet = drawn[["pair_id", "device_name", "reason", "statement"]].rename(
        columns={"device_name": "device type", "reason": "recall reason"}
    )
    booklet["my label (SAME_PROBLEM / RELATED_PROBLEM / DIFFERENT)"] = ""
    booklet.to_csv(GOLD_BOOKLET, index=False)
    drawn[["pair_id", "source", "label"]].to_csv(GOLD_KEY, index=False)
    print(f"{len(drawn)} pairs written to {GOLD_BOOKLET.name}; the judge's labels are in {GOLD_KEY.name}")


def main() -> None:
    """Run the step named by the first argument."""
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_WORKERS
    if step == "inputs":
        build_inputs()
    elif step == "write":
        write_texts(workers)
    elif step == "judge":
        judge_statements(workers)
    elif step == "report":
        report()
    elif step == "sample":
        draw_gold_sample()
    else:
        sys.exit("usage: 96_explain.py inputs | write [workers] | judge [workers] | report | sample")


if __name__ == "__main__":
    main()
