#!/usr/bin/env python3
"""LLM judge for report-recall pairs.

Morpheus Qwen/Gemma; the stratified set was judged by Claude Haiku via the `claude` CLI.

Draws a stratified random sample of report-recall pairs from the sampled
identifier pools (scores.csv.gz): N pairs per sub-tier (udi, token, catmodel, brand,
premarket, fei, gs1, name, code), at most 2 pairs per recall event so no
single big pool dominates. The judge sees the recall (firm, product description,
lot/model codes, reason) and the report (manufacturer, brand, model, catalog,
lot, UDI, product code, narrative) - NOT the similarity score - and answers two
separate questions:

  device_match : SAME_PRODUCT | SAME_FAMILY | SAME_FIRM_OTHER_PRODUCT | DIFFERENT_FIRM | UNCLEAR
                 (is the report about the recalled device?  <- what the identifier tier claims)
  problem_match: SAME_PROBLEM | RELATED_PROBLEM | UNRELATED | UNCLEAR
                 (does the report describe the failure the recall is about?  <- what the
                  semantic layer / LLM gate has to decide)

Providers (--provider): `claude` = local `claude` CLI (-p, JSON output); `morpheus` = TUM CIT
Morpheus, OpenAI-compatible chat endpoint (MORPHEUS_API_KEY in .env; models e.g.
cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4, google/gemma-4-31B-it; thinking disabled). Resumable;
with --provider morpheus the result/state files carry a model tag so two models can run side by side.

Sets (--set):
  ''                 stratified 60 pairs per sub-tier from the sampled pools (precision of the filter)
  repeat_recalls     EVENT-level echo design step E2 (docs/echo-attribution-2026-09-13.md): every
                     (follow-up recall B, earlier same-firm+code recall A within 36 m) pair; the judge
                     compares the two recall reasons -> is B a repeat/expansion of A's problem?
  first_recall_all   ALL T1-T4 pairs of first-recall events (most specific tier per pair) WITH the echo
                     design step E3: each pair also lists the recalls of the report's device that were
                     already initiated at the report's receipt date (from the exposure table 04
                     DIRECTION=post and the id links of 11 section F), and the judge answers two more
                     questions: known_recall (which known recall's problem the report describes, or NONE)
                     and recall_response (was the report filed because of a recall). Sample file holds
                     keys only; texts are joined at run time (narratives_/index_rows_first_recall_all).
  core_t1t3          THE RUN (supervisor 2026-09-23: "start with tier 1-3"): ALL T1-T3 pairs of ALL recall events
                     (most specific tier per pair, capped candidate table), same four questions as
                     first_recall_all. v1.0 rules: reports that NAME an earlier recall (correction number /
                     text, 11 section F) are excluded (decided by the manufacturer, used as the reader's echo
                     test set instead); known-recall list = every earlier recall of the device within the
                     60-month look-back, newest first, uncapped (entries beyond 15 shortened to id/date/product);
                     narrative shown in full (safety limit 6,000 chars); recall reason up to 2,500 chars;
                     identical prompts (same recall, narrative text, brand/model/catalog/code, known list)
                     are judged ONCE, twins recorded in judge_dups_<set>.parquet (09 expands them).
                     Build: --dry-run writes judge_sample_ + keys_core_t1t3.parquet -> 04 KEYS=...
                     OUT=narratives_core_t1t3.csv.gz, 06 KEYS=... OUT=index_rows_core_t1t3.csv.gz. Prompt hash printed
                     at start and stored in the state file.
  core_t4            T4 as its own set (2026-10-22, author: full run, cut to a sample if it shows no signal): every
                     pair whose MOST SPECIFIC tier is T4 (subtiers name/fei/gs1 and the v7 cross-code xcatmodel), i.e.
                     no pair already in core_t1t3; same prompt v1.0, same named-echo exclusion, same twin dedup. Pair
                     ids 'b...'. The run order (shuffle + round-robin over events) makes any stopping point a
                     per-event random sample.

Outputs: data/linking/semantic/judge_sample.csv, judge_results.jsonl (stratified);
         data/linking/candidates/judge_{sample,results,state}_<set>[__<modeltag>].*
Run: .venv/bin/python scripts/linking/08_llm_judge.py [--n-per-subtier 60] [--workers 5] [--dry-run]
     .venv/bin/python scripts/linking/08_llm_judge.py --set repeat_recalls --provider morpheus \
         --model cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4 --workers 8 --batch 6
Throughput dry run (methodology D7; Morpheus is the only rate limit, no documented quota, no rate-limit headers):
     .venv/bin/python scripts/linking/08_llm_judge.py --set first_recall_all --provider morpheus \
         --model cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4,google/gemma-4-31B-it \
         --bench 12x8,24x8,8x16,16x4,32x8,12x16 --bench-minutes 20 --bench-hours 48
     -> data/linking/morpheus/throughput_bench.jsonl (per window: pairs/h per model, latency p50/p90, tokens per
        pair, failures, timestamp); the judged pairs are kept as normal results.
"""

import argparse
import functools
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import (  # noqa: E402
    LINK,
    SEM,
    SUBTIERS,
    Record,
    build_event,
    first_recall_events,
    load_env,
    load_recalls,
    pair_subtiers,
    prior_recalls,
)

type Answer = dict[str, Any]  # one verdict, as an object with the fields of the answer format
type CallMeta = dict[str, Any]  # latency and token usage of a successful call, or the error of a failed one
type CallResult = tuple[list[Answer], str, CallMeta]  # (answers, 'ok' | 'failed' | 'limit' | 'skipped', meta)
type Renderer = Callable[[Any], str]  # one row of the sample -> its block of text in the prompt
type EventKeys = dict[str, dict[str, Any]]  # recall event -> its matching keys (02)
type RecallsByEvent = dict[str | None, list[Record]]

MORPHEUS_URL = "https://morpheus.cit.tum.de/api/chat/completions"
DEFAULT_MODELS = {"claude": "claude-haiku-4-5-20251001", "morpheus": "cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4"}
# report-recall pair sets with the four E3 questions, texts joined at run time
PAIR_SETS = ("first_recall_all", "core_t1t3", "core_t4")
EXCLUDES_NAMED_ECHO = ("core_t1t3", "core_t4")
# field order of the compact (positional) answer; the parser maps it back to the verbose object
COMPACT_FIELDS_PAIR_SETS = ["pair_id", "device_match", "problem_match", "known_recall", "recall_response", "confidence"]
COMPACT_FIELDS_REPEAT = ["pair_id", "relation", "expansion", "confidence"]
COMPACT_FIELDS_STRATIFIED = ["pair_id", "device_match", "problem_match", "confidence"]
REDACTION = r"\(B\)\(\d\)"
MIN_NARRATIVE_CHARS = 20  # below this a report has no usable event description
# the repeat test compares a recall with the recalls of the 36 months before it (run of 2026-09-13), not with the
# 60 months that the later rules use as their default
REPEAT_WINDOW_DAYS = 1095
# v1.0: full text (2.7% exceeded the old 1,500 cap; the cut part was the conclusion)
NARRATIVE_CHARS = 6000
# entries beyond the 15 most recent keep id, date and product only (chronic lines like Alaris have up to ~90)
KNOWN_FULL_MAX = 15
PER_EVENT_IN_STRATIFIED_SAMPLE = 2
SAMPLE_COLUMNS = ["res_event_number", "tier", "subtier", "mdr_report_key", "day", "days_before_recall", "class"]
INDEX_ROW_COLUMNS = [
    "mdr_report_key",
    "date_received",
    "product_code",
    "pma_pmn",
    "udi",
    "mfr",
    "brand",
    "model",
    "catalog",
    "lot",
]

# ---- the frozen instructions
INSTR = """You are auditing an automatic link between an FDA device RECALL and an FDA MAUDE adverse-event REPORT.
For EACH pair below answer two independent questions.

Q1 device_match - is the report about the recalled device? Use the identifiers (firm, brand, model/catalog, lot, UDI, product description).
  SAME_PRODUCT            the report's device is the recalled product (same model/catalog/UDI or clearly the same named product)
  SAME_FAMILY             same firm and same product family/line, but a different variant/model than the one recalled, or not determinable at model level
  SAME_FIRM_OTHER_PRODUCT same manufacturer (incl. subsidiaries/corporate family), clearly a different product
  DIFFERENT_FIRM          the report's device comes from another manufacturer
  UNCLEAR                 identifiers too sparse to tell

Q2 problem_match - does the report describe the failure the recall is about? Compare the report narrative with the recall reason.
  SAME_PROBLEM     the reported malfunction/injury is the failure mode the recall addresses
  RELATED_PROBLEM  same component or symptom area, plausibly connected, but not clearly the same failure
  UNRELATED        a different problem
  UNCLEAR          narrative too vague

Reply with ONLY a JSON array, one object per pair, in the given order:
[{"pair_id": "...", "device_match": "...", "problem_match": "...", "confidence": 0.0-1.0, "rationale": "<= 25 words"}]
"""  # noqa: E501

# ---- E2 repeat test: recall B vs its earlier recall A (same firm + product code)
INSTR_REPEAT = """You are auditing FDA medical device recalls. Each pair below shows a LATER recall B and an EARLIER recall A of the same
firm and product category, A initiated before B. Decide whether B addresses the problem A already addressed.

relation:
  SAME_PROBLEM       B is about the same failure mode / root cause as A (a repeat, an expansion to more lots or models,
                     a re-issue, or the same defect recurring), even if worded differently
  RELATED_PROBLEM    same component or symptom area, plausibly connected, but a distinct failure mode
  DIFFERENT_PROBLEM  an unrelated problem with the same or a similar device
  UNCLEAR            reasons too vague to decide

expansion: YES if B's text indicates it extends or re-issues A (additional lots/serials/models, "expanded", "additional",
           "update to previous recall", same correction continued); NO otherwise; UNCLEAR if not determinable.

Reply with ONLY a JSON array, one object per pair, in the given order:
[{"pair_id": "...", "relation": "...", "expansion": "YES|NO|UNCLEAR", "confidence": 0.0-1.0, "rationale": "<= 25 words"}]
"""  # noqa: E501

# ---- E3: report vs recall B with the recalls KNOWN at the report's receipt date (TEXT-AT-RUNTIME)
TWO_QUESTIONS = "For EACH pair below answer two independent questions."
FOUR_QUESTIONS = "For EACH pair below answer four independent questions."
TWO_QUESTIONS_REPLY = (
    "Reply with ONLY a JSON array, one object per pair, in the given order:\n"
    '[{"pair_id": "...", "device_match": "...", "problem_match": "...", "confidence": 0.0-1.0, "rationale": "<= 25 words"}]'  # noqa: E501
)
KNOWN_QUESTIONS_AND_REPLY = """Q3 known_recall - each pair also lists the EARLIER recalls of the same device/firm that were already initiated when the report
   was received ("KNOWN EARLIER RECALLS"). Does the report describe the failure mode addressed by one of them?
   Answer with that recall's id, NONE if the reported problem is not the problem of any listed known recall (or none is listed),
   or UNCLEAR if the narrative is too vague to decide. Judge this independently of Q2.

Q4 recall_response - was the report filed as a consequence of a recall/field action (device returned or complaint raised after a
   recall notice, retrospective reporting, mentions of recall/correction/removal/field safety notice)? YES / NO / UNCLEAR.

Reply with ONLY a JSON array, one object per pair, in the given order:
[{"pair_id": "...", "device_match": "...", "problem_match": "...", "known_recall": "<id>|NONE|UNCLEAR", "recall_response": "YES|NO|UNCLEAR", "confidence": 0.0-1.0, "rationale": "<= 25 words"}]"""  # noqa: E501
# rendering rules are part of the frozen prompt: version them and hash instruction + rendering rules together
RENDER_VERSION = (
    "render v1.0 (2026-09-23): narrative full text (<= 6000 chars), recall reason <= 2500, lot/model "
    "codes <= 400, known-recall list uncapped within 60 m, newest first, entries > 15 as id/date/product only"
)

LIMIT_PAT = re.compile(
    r"usage limit|rate limit|limit reached|reached your limit|hit your limit|too many requests|"
    r"overloaded|429|out of (?:usage|credits)|quota|resets? at|try again",
    re.I,
)
EXIT_PAUSED = 75  # usage window exhausted (or the CLI failing repeatedly): stop, keep results, resume later
MORPHEUS_ATTEMPTS = 3
CLAUDE_ATTEMPTS = 2
FAILURES_BEFORE_PAUSE = 3


@dataclass
class Options:
    """The command line."""

    n_per_subtier: int
    workers: int
    batch: int
    provider: str  # claude | morpheus
    model: str  # as given (or the provider's default); for Morpheus possibly several, comma-separated
    models: list[str]
    dry_run: bool
    limit: int
    set_name: str  # '' | repeat_recalls | first_recall_all | core_t1t3 | core_t4
    bench: str
    bench_minutes: int
    bench_hours: float
    output_format: str  # verbose | compact

    @property
    def run_tag(self) -> str:
        """Tag of the run in the names of the result and state files."""
        return model_tag(self.models[0], self.provider) if len(self.models) == 1 else "__multi"


@dataclass
class Files:
    """The files of one set."""

    sample: Path
    results: Path  # with several models: the name pattern, one file per model
    state: Path
    narratives: Path
    index_rows: Path


@dataclass
class PairTexts:
    """The texts of a report-recall pair set, joined to the pairs when a prompt is rendered."""

    events: dict[str, Any]  # recall event -> matching profile (rules.build_event)
    narratives: pd.DataFrame  # event type and narrative, indexed by report key
    index_rows: pd.DataFrame  # the identifiers of the report, indexed by report key
    recalls: RecallsByEvent
    known_full: dict[str, str] = field(default_factory=dict)  # rendered known-recall entries, by event
    known_short: dict[str, str] = field(default_factory=dict)


@dataclass
class Judge:
    """What a call to the model needs."""

    options: Options
    instruction: str
    render: Renderer
    answer_fields: list[str]  # field order of a compact answer
    morpheus_key: str
    stop: threading.Event = field(default_factory=threading.Event)  # set on a pause: no further calls


@dataclass
class Run:
    """The pairs of one run and its counters."""

    sample: pd.DataFrame  # the pairs of the set that get a verdict (one per distinct prompt)
    todo: pd.DataFrame  # the pairs not yet judged by every model, in run order
    # per model: which todo rows still need THIS model (pairs judged by one model only, e.g. around a pause). Computed
    # ONCE as a boolean array. Doing `b.pair_id.isin(done[m])` per batch converted the 500k-entry done set on every
    # call and ate ~60 s of single-threaded CPU per chunk after the first resume (throughput 7.2k -> 3.2k pairs/h,
    # found 2026-09-27).
    todo_mask: dict[str, np.ndarray | None]
    done: dict[str, set[str]]  # per model: pairs judged before this run
    outputs: dict[str, TextIO]  # per model: the result file, open for appending
    state: dict[str, Any]
    state_file: Path
    ok_pairs: dict[str, int]
    ok_calls: int = 0
    failed_calls: int = 0
    consecutive_failures: int = 0
    paused: bool = False


# ---------------------------------------------------------------- command line and files


def parse_options() -> Options:
    """Read the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-subtier", type=int, default=60)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--provider", default="claude", choices=["claude", "morpheus"])
    parser.add_argument(
        "--model",
        default="",
        help="default: claude-haiku-4-5-20251001 (claude) / cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4 (morpheus)",
    )
    parser.add_argument("--dry-run", action="store_true", help="build the sample only")
    parser.add_argument(
        "--limit", type=int, default=0, help="judge at most N not-yet-judged pairs (smoke test), 0 = all"
    )
    parser.add_argument(
        "--set", default="", help="'' | repeat_recalls | first_recall_all | core_t1t3 | core_t4 (see module docstring)"
    )
    parser.add_argument(
        "--bench",
        default="",
        help="throughput dry run: cycle through worker x batch settings, e.g. '12x8,24x8,12x16,32x4'; "
        "each setting runs --bench-minutes on real pairs (results are kept), stats per window -> "
        "data/linking/morpheus/throughput_bench.jsonl",
    )
    parser.add_argument("--bench-minutes", type=int, default=20, help="minutes per bench window")
    parser.add_argument(
        "--bench-hours", type=float, default=48, help="total bench duration (cycles the settings until then)"
    )
    parser.add_argument(
        "--output-format",
        default="verbose",
        choices=["verbose", "compact"],
        help="verbose = one JSON object per pair incl. a <= 25-word rationale (~100 completion tokens/pair); "
        "compact = one positional array per pair, no keys, no rationale (throughput test 2026-09-23). Compact "
        "results go to a separate file (suffix __compact) so verdicts of both formats can be compared on the same "
        "pairs.",
    )
    args = parser.parse_args()
    model = args.model or DEFAULT_MODELS[args.provider]
    # --model a,b (morpheus only): several models in ONE process - texts are loaded once, every batch is sent to each
    # model, results go to one file per model. Halves memory versus one process per model.
    several = args.provider == "morpheus"
    models = [name.strip() for name in model.split(",") if name.strip()] if several else [model]
    return Options(
        n_per_subtier=args.n_per_subtier,
        workers=args.workers,
        batch=args.batch,
        provider=args.provider,
        model=model,
        models=models,
        dry_run=args.dry_run,
        limit=args.limit,
        set_name=args.set,
        bench=args.bench,
        bench_minutes=args.bench_minutes,
        bench_hours=args.bench_hours,
        output_format=args.output_format,
    )


def model_tag(model: str, provider: str) -> str:
    """Tag of a Morpheus model in file names ('' for the claude CLI)."""
    if provider == "claude":
        return ""
    return "__" + re.sub(r"[^A-Za-z0-9]+", "_", model.split("/")[-1]).strip("_").lower()


def read_morpheus_key(options: Options) -> str:
    """Read the Morpheus key from .env ('' if the provider is the claude CLI)."""
    if options.provider != "morpheus":
        return ""
    load_env()
    return os.environ.get("MORPHEUS_API_KEY") or sys.exit("MORPHEUS_API_KEY missing in .env")


def files_of(options: Options) -> Files:
    """Name the files of the set; compact results and state go to files of their own."""
    name, tag = options.set_name, options.run_tag
    if name:
        folder = LINK / "candidates"
        files = Files(
            sample=folder / f"judge_sample_{name}.csv.gz",
            results=folder / f"judge_results_{name}{tag}.jsonl",
            state=folder / f"judge_state_{name}{tag}.json",
            narratives=folder / f"narratives_{name}.csv.gz",
            index_rows=folder / f"index_rows_{name}.csv.gz",
        )
    else:
        files = Files(
            sample=SEM / "judge_sample.csv",
            results=SEM / "judge_results.jsonl",
            state=SEM / "judge_state.json",
            narratives=SEM / "narratives.csv.gz",
            index_rows=SEM / "pool_index_rows.csv.gz",
        )
    if options.output_format == "compact":
        files.results = files.results.with_name(files.results.name.replace(".jsonl", "__compact.jsonl"))
        files.state = files.state.with_name(files.state.name.replace(".json", "__compact.json"))
    return files


def result_files(options: Options, files: Files) -> dict[str, Path]:
    """One result file per model (multi-model runs share the sample and the text tables)."""
    if len(options.models) == 1:
        return {options.models[0]: files.results}
    return {
        model: files.results.with_name(files.results.name.replace("__multi", model_tag(model, options.provider)))
        for model in options.models
    }


def judged_pairs(path: Path) -> set[str]:
    """Read the ids of the pairs that already have a verdict in a result file."""
    if not path.exists():
        return set()
    with open(path) as file:
        return {json.loads(line)["pair_id"] for line in file if line.strip()}


# ---------------------------------------------------------------- 1. sample


def load_event_keys() -> EventKeys:
    """Read the matching keys of every recall event (02)."""
    with gzip.open(LINK / "event_keys.json.gz", "rt", encoding="utf-8") as file:
        return json.load(file)


def count_listed(listed: str) -> int:
    """Count the recalls in a ';'-joined list."""
    return len([event for event in listed.split(";") if event])


def recall_fields(event: str, prefix: str, recalls: RecallsByEvent, keys: EventKeys) -> dict[str, Any]:
    """Describe one recall event for the repeat test, every field under the given prefix (A or B)."""
    product_rows = recalls[event]
    longest = max(product_rows, key=lambda row: len(row.get("reason_for_recall") or ""))
    return {
        f"{prefix}_firm": longest.get("recalling_firm", ""),
        f"{prefix}_init": longest.get("event_date_initiated", ""),
        f"{prefix}_class": keys[event].get("class", ""),
        f"{prefix}_codes": ";".join(sorted(keys[event]["codes"])),
        f"{prefix}_product": (max((row.get("product_description") or "" for row in product_rows), key=len))[:500],
        f"{prefix}_reason": (longest.get("reason_for_recall") or "")[:1200],
        f"{prefix}_root_cause": longest.get("root_cause_description", "") or "",
        f"{prefix}_n_products": len(product_rows),
    }


def build_repeat_sample(files: Files) -> pd.DataFrame:
    """Build the E2 set and write it.

    One row per (follow-up recall B, prior recall A of the same firm + product code, A initiated in the 36 months
    before B). Recall-level texts only; the judge never sees reports here.
    """
    keys = load_event_keys()
    # newest earlier recall first; earlier recalls of the same day by event number, so that the order is fixed
    prior = prior_recalls(keys, REPEAT_WINDOW_DAYS).sort_values(["ev", "init_p", "ev_p"], ascending=[True, False, True])
    prior = prior.reset_index(drop=True)
    recalls, _ = load_recalls()
    rows = []
    pair: Any
    for i, pair in enumerate(prior.itertuples(index=False)):
        row = {
            "pair_id": f"r{i:06d}",
            "res_event_number": pair.ev,
            "prior": pair.ev_p,
            "months_between": round((pair.init - pair.init_p) / 30.44, 1),
        }
        row.update(recall_fields(pair.ev, "B", recalls, keys))
        row.update(recall_fields(pair.ev_p, "A", recalls, keys))
        rows.append(row)
    sample = pd.DataFrame(rows)
    sample.to_csv(files.sample, index=False)
    print(
        f"set repeat_recalls: {len(sample):,} (B, prior A) pairs over {sample.res_event_number.nunique():,} "
        f"follow-up events -> {files.sample}"
    )
    return sample


def candidate_pairs(set_name: str, keys: EventKeys) -> pd.DataFrame:
    """Select the pairs of a pair set from the candidate table, each with its most specific tier."""
    candidates = pd.read_parquet(LINK / "candidates" / "candidate_table.parquet")
    if set_name == "first_recall_all":
        first = first_recall_events(keys)
        candidates = candidates[
            candidates.res_event_number.isin(first) & candidates.tier.isin(["T1", "T2", "T3", "T4"])
        ]
    elif set_name == "core_t1t3":  # every recall event, tiers T1-T3 (T4 incl. xcatmodel is its own set core_t4)
        candidates = candidates[candidates.tier.isin(["T1", "T2", "T3"])]
    # most specific tier per pair
    candidates = candidates.sort_values(["tier", "subtier"]).drop_duplicates(["res_event_number", "mdr_report_key"])
    if set_name == "core_t4":  # pairs whose most specific tier is T4; pairs also reached by T1-T3 are in core_t1t3
        candidates = candidates[candidates.tier == "T4"]
    candidates["subtier"] = candidates.subtier.astype(str)
    return candidates[SAMPLE_COLUMNS].reset_index(drop=True)


def reports_with_narrative(narratives_file: Path) -> set[str]:
    """Return the reports that have a usable event description."""
    narratives = pd.read_csv(narratives_file, dtype=str, keep_default_na=False, usecols=["mdr_report_key", "narrative"])
    narratives = narratives.drop_duplicates("mdr_report_key")
    chars = narratives.narrative.str.replace(REDACTION, " ", regex=True).str.strip().str.len()
    return set(narratives.mdr_report_key[chars >= MIN_NARRATIVE_CHARS])


def build_pair_set_sample(options: Options, files: Files) -> pd.DataFrame:
    """Build an E3 pair set and write it: keys + known-recall lists only (texts joined at run time)."""
    set_name = options.set_name
    keys = load_event_keys()
    sample = candidate_pairs(set_name, keys)
    reports = set(sample.mdr_report_key)
    # reports without a usable event description are dropped (same rule as the T1 set). For a NEW set the narratives
    # do not exist yet (04 needs this build's keys first): then the filter is applied at run time instead (see
    # TEXT-AT-RUNTIME).
    n_candidates = len(sample)
    if files.narratives.exists():
        sample = sample[sample.mdr_report_key.isin(reports_with_narrative(files.narratives))]
    else:
        print(
            f"  {files.narratives.name} not there yet: narrative filter deferred to run time; "
            f"fetch with 04 KEYS=keys_{set_name}.parquet",
            flush=True,
        )
    # known recalls at receipt: exposure table (identifier-matched recalls initiated on/before the report's day)
    # plus recalls the report names by id (11 section F, relation 'echo'); B itself excluded
    exposure = pd.read_parquet(
        LINK / "candidates" / "exposure_table.parquet", columns=["res_event_number", "mdr_report_key", "day"]
    )
    exposure = exposure[exposure.mdr_report_key.isin(reports)].drop_duplicates(["res_event_number", "mdr_report_key"])

    def initiation_day(event: str) -> int:
        return keys.get(event, {}).get("init", 10**9)

    exposure["init"] = exposure.res_event_number.map(initiation_day)
    links = pd.read_parquet(
        LINK / "report_recall_links.parquet", columns=["mdr_report_key", "res_event_number", "init", "relation"]
    )
    links = links[links.mdr_report_key.isin(reports) & (links.relation == "echo")]
    links = links.drop_duplicates(["res_event_number", "mdr_report_key"])
    n_named = 0
    if set_name in EXCLUDES_NAMED_ECHO:
        # v1.0: a report that NAMES an earlier recall (initiated on/before its receipt) is decided echo by the
        # manufacturer -> out of the warning population; kept aside as the reader's echo test set (methodology D1/D5)
        named_links = links.merge(
            sample[["mdr_report_key", "day"]].drop_duplicates("mdr_report_key"), on="mdr_report_key"
        )
        named = set(named_links.mdr_report_key[named_links.init <= named_links.day])
        n_named = int(sample.mdr_report_key.isin(named).sum())
        sample = sample[~sample.mdr_report_key.isin(named)]
        reports = set(sample.mdr_report_key)
        exposure = exposure[exposure.mdr_report_key.isin(reports)]
        links = links[links.mdr_report_key.isin(reports)]
    columns = ["mdr_report_key", "res_event_number", "init"]
    known = pd.concat([exposure[columns], links[columns]]).drop_duplicates(["mdr_report_key", "res_event_number"])
    known = known.sort_values("init", ascending=False)
    known_map = known.groupby("mdr_report_key").apply(lambda group: list(zip(group.res_event_number, group.init)))
    known_map = known_map.to_dict()
    linked_map = links.groupby("mdr_report_key").res_event_number.apply(set).to_dict()
    # v1.0 (2026-09-23): the known-recall list is UNCAPPED within the 60-month look-back (the old cap of 6 was the
    # p90 of 2026-09-13 and cut 9% of the reports with recall history on the v7 exposure table); newest first
    known_lists, linked_lists = [], []
    pair: Any
    for pair in sample.itertuples(index=False):
        earlier = [
            event
            for event, initiated in known_map.get(pair.mdr_report_key, [])
            if initiated <= pair.day and event != pair.res_event_number
        ]
        linked = linked_map.get(pair.mdr_report_key, set()) - {pair.res_event_number}
        known_lists.append(";".join(earlier))
        linked_lists.append(";".join(sorted(linked)))
    sample = sample.assign(known_recalls=known_lists, linked_recalls=linked_lists)
    sample["pair_id"] = [f"{'b' if set_name == 'core_t4' else 'a'}{i:07d}" for i in range(len(sample))]
    sample.to_csv(files.sample, index=False)
    keys_file = files.sample.parent / f"keys_{set_name}.parquet"
    sample[["mdr_report_key"]].drop_duplicates().to_parquet(keys_file, index=False)
    n_known = sample.known_recalls.map(count_listed)
    with_known = n_known[n_known > 0]
    print(
        f"set {set_name}: {len(sample):,} pairs "
        f"({n_candidates - len(sample) - n_named:,} pairs dropped without narrative, "
        f"{n_named:,} pairs of named-echo reports excluded) "
        f"over {sample.res_event_number.nunique():,} events, {sample.mdr_report_key.nunique():,} reports; "
        f"pairs with >=1 known recall {float((sample.known_recalls != '').mean()):.1%} "
        f"(list length p50 {int(with_known.median()) if (n_known > 0).any() else 0}, "
        f"p90 {int(with_known.quantile(0.9)) if (n_known > 0).any() else 0}, max {int(n_known.max())}), "
        f"with an id-linked recall {float((sample.linked_recalls != '').mean()):.1%} "
        f"-> {files.sample}; report keys -> {keys_file}",
        flush=True,
    )
    return sample


def build_stratified_sample(options: Options, files: Files) -> pd.DataFrame:
    """Draw the stratified set from the sampled pools, join the texts of both sides, and write it."""
    scores = pd.read_csv(SEM / "scores.csv.gz", dtype={"mdr_report_key": str, "res_event_number": str})
    picks: list[pd.DataFrame] = []
    for subtier in SUBTIERS:
        shuffled = scores[scores.subtier == subtier].sample(frac=1, random_state=1)
        per_event = shuffled.groupby("res_event_number").head(PER_EVENT_IN_STRATIFIED_SAMPLE)
        picks.append(per_event.sample(n=min(options.n_per_subtier, len(per_event)), random_state=2))
    sample = pd.concat(picks).drop_duplicates(["res_event_number", "mdr_report_key"]).reset_index(drop=True)
    sample["pair_id"] = [f"p{i:04d}" for i in range(len(sample))]

    coverage = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
    firm_matches = dict(zip(coverage.res_event_number, coverage.firm_matches))
    recalls, _ = load_recalls()
    narratives = pd.read_csv(SEM / "narratives.csv.gz", dtype=str, keep_default_na=False)
    narratives = narratives.drop_duplicates("mdr_report_key").set_index("mdr_report_key")
    index_rows = pd.read_csv(SEM / "pool_index_rows.csv.gz", dtype=str, keep_default_na=False)
    index_rows = index_rows.set_index("mdr_report_key")
    events = {
        event: build_event(recalls[event], firm_matches.get(event, "")) for event in sample.res_event_number.unique()
    }
    extra = []
    pair: Any
    for pair in sample.itertuples(index=False):
        event = events[pair.res_event_number]
        row = index_rows.loc[pair.mdr_report_key].to_dict() if pair.mdr_report_key in index_rows.index else {}
        narrative = narratives.loc[pair.mdr_report_key] if pair.mdr_report_key in narratives.index else None
        narrative_text = narrative["narrative"] if narrative is not None else ""
        extra.append(
            {
                "recall_firm": event["firm"],
                "recall_codes": ";".join(sorted(event["codes"])),
                "recall_product": event["product_description"][:600],
                "recall_code_info": event["code_info"],
                "recall_reason": event["reason"][:1200],
                "report_mfr": row.get("mfr", ""),
                "report_brand": row.get("brand", ""),
                "report_model": row.get("model", ""),
                "report_catalog": row.get("catalog", ""),
                "report_lot": row.get("lot", ""),
                "report_udi": row.get("udi", ""),
                "report_pma": row.get("pma_pmn", ""),
                "report_code": row.get("product_code", ""),
                "report_date": row.get("date_received", ""),
                "report_event_type": narrative["event_type"] if narrative is not None else "",
                "report_narrative": re.sub(REDACTION, " ", narrative_text, flags=re.I)[:1500],
                "all_subtiers": ";".join(sorted(pair_subtiers(event, row))) if row else "",
            }
        )
    sample = pd.concat([sample, pd.DataFrame(extra)], axis=1)
    sample = sample[sample.report_narrative.str.len() >= MIN_NARRATIVE_CHARS]
    sample.to_csv(files.sample, index=False)
    print(f"sample: {len(sample)} pairs; per subtier: {sample.subtier.value_counts().to_dict()}")
    return sample


def load_or_build_sample(options: Options, files: Files) -> pd.DataFrame:
    """Reuse the sample of the set if it exists, build and write it otherwise."""
    if files.sample.exists():
        sample = pd.read_csv(files.sample, dtype=str, keep_default_na=False)
        print(f"reusing sample {files.sample} ({len(sample)} pairs)")
        return sample
    if options.set_name == "repeat_recalls":
        return build_repeat_sample(files)
    if options.set_name in PAIR_SETS:
        return build_pair_set_sample(options, files)
    return build_stratified_sample(options, files)


# ---------------------------------------------------------------- 2. the prompt


def compact_fields(set_name: str) -> list[str]:
    """Field order of the compact (positional) answer of a set."""
    if set_name in PAIR_SETS:
        return COMPACT_FIELDS_PAIR_SETS
    return COMPACT_FIELDS_REPEAT if set_name == "repeat_recalls" else COMPACT_FIELDS_STRATIFIED


def with_known_questions(base: str) -> str:
    """Turn the two-question instruction into the four-question one (Q3 known_recall, Q4 recall_response)."""
    text = base.replace(TWO_QUESTIONS, FOUR_QUESTIONS).replace(TWO_QUESTIONS_REPLY, KNOWN_QUESTIONS_AND_REPLY)
    assert "Q3 known_recall" in text
    return text


def instruction(set_name: str, output_format: str) -> str:
    """Return the instruction the judge of a set receives, in the given answer format."""
    text = INSTR_REPEAT if set_name == "repeat_recalls" else INSTR
    if set_name in PAIR_SETS:
        text = with_known_questions(text)
    if output_format == "compact":
        # same questions and labels, only the answer shape changes: positional arrays, no keys, no rationale
        fields = compact_fields(set_name)
        placeholders = ", ".join(f'"<{name}>"' if name != "confidence" else "<confidence 0.0-1.0>" for name in fields)
        text, n_replaced = re.subn(
            r"Reply with ONLY a JSON array, one object per pair.*\Z",
            "Reply with ONLY a JSON array, one inner array per pair, in the given order, no keys, no explanations:\n"
            "[[" + placeholders + "], ...]\n"
            "Field order: " + ", ".join(fields) + ". Use exactly the label sets defined above.",
            text,
            flags=re.S,
        )
        assert n_replaced == 1, "compact format: answer spec not found in the instruction"
    return text


def prompt_hash(instruction_text: str) -> str:
    """Hash the instruction together with the rendering rules."""
    return hashlib.sha256((instruction_text + "\n" + RENDER_VERSION).encode("utf-8")).hexdigest()[:12]


def pair_block(pair: Any) -> str:  # noqa: ANN401
    """Render one pair of the stratified set (texts are columns of the sample)."""
    return (
        f"=== PAIR {pair.pair_id} ===\n"
        f"RECALL: firm={pair.recall_firm} | product codes={pair.recall_codes}\n"
        f"  product: {pair.recall_product}\n"
        f"  lot/model codes: {pair.recall_code_info[:400]}\n"
        f"  reason for recall: {pair.recall_reason}\n"
        f"REPORT: manufacturer={pair.report_mfr} | brand={pair.report_brand} | model={pair.report_model} "
        f"| catalog={pair.report_catalog} "
        f"| lot={pair.report_lot} | UDI={pair.report_udi} | premarket={pair.report_pma} "
        f"| product code={pair.report_code} | event type={pair.report_event_type}\n"
        f"  narrative: {pair.report_narrative}\n"
    )


def repeat_block(pair: Any) -> str:  # noqa: ANN401
    """Render one pair of the repeat test: a later recall B and an earlier recall A."""
    return (
        f"=== PAIR {pair.pair_id} ===\n"
        f"RECALL B (later): firm={pair.B_firm} | initiated {pair.B_init} | class {pair.B_class} "
        f"| product codes={pair.B_codes}\n"
        f"  product: {pair.B_product}\n  reason: {pair.B_reason}\n  root cause: {pair.B_root_cause}\n"
        f"RECALL A (earlier, {pair.months_between} months before): firm={pair.A_firm} | initiated {pair.A_init} "
        f"| class {pair.A_class}\n"
        f"  product: {pair.A_product}\n  reason: {pair.A_reason}\n  root cause: {pair.A_root_cause}\n"
    )


def load_pair_texts(sample: pd.DataFrame, files: Files) -> tuple[PairTexts, pd.DataFrame]:
    """Load the texts of a pair set for run-time rendering; pairs without a usable narrative leave the sample."""
    print("loading texts for run-time rendering ...", flush=True)
    recalls, _ = load_recalls()
    coverage = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
    firm_matches = dict(zip(coverage.res_event_number, coverage.firm_matches))
    events = {
        event: build_event(recalls[event], firm_matches.get(event, "")) for event in sample.res_event_number.unique()
    }
    narratives = pd.read_csv(
        files.narratives, dtype=str, keep_default_na=False, usecols=["mdr_report_key", "event_type", "narrative"]
    ).drop_duplicates("mdr_report_key")
    narratives["narrative"] = narratives.narrative.str.replace(REDACTION, " ", regex=True).str.slice(0, NARRATIVE_CHARS)
    # no usable event description -> the pair cannot be judged
    narratives = narratives[narratives.narrative.str.strip().str.len() >= MIN_NARRATIVE_CHARS]
    narratives = narratives.set_index("mdr_report_key")
    n_without_narrative = int((~sample.mdr_report_key.isin(narratives.index)).sum())
    if n_without_narrative:
        sample = sample[sample.mdr_report_key.isin(narratives.index)]
        print(
            f"  {n_without_narrative:,} pairs skipped: report without a usable narrative (< 20 chars or not fetched)",
            flush=True,
        )
    index_rows = pd.read_csv(files.index_rows, dtype=str, keep_default_na=False, usecols=INDEX_ROW_COLUMNS)
    index_rows = index_rows.drop_duplicates("mdr_report_key").set_index("mdr_report_key")
    print(f"  events {len(events):,}, narratives {len(narratives):,}, index rows {len(index_rows):,}", flush=True)
    return PairTexts(events, narratives, index_rows, recalls), sample


def known_txt(texts: PairTexts, event: str, short: bool = False) -> str:
    """Render one known earlier recall (short: id, date and product only); rendered once per event."""
    cache = texts.known_short if short else texts.known_full
    if event not in cache:
        product_rows = texts.recalls.get(event, [])
        longest: Record = (
            max(product_rows, key=lambda row: len(row.get("reason_for_recall") or "")) if product_rows else {}
        )
        head = (
            f"    - recall {event} | initiated {longest.get('event_date_initiated', '')} "
            f"| firm {longest.get('recalling_firm', '')}"
        )
        if short:
            cache[event] = head + f" | product: {(longest.get('product_description') or '')[:120]}\n"
        else:
            cache[event] = (
                head
                + f"\n      product: {(longest.get('product_description') or '')[:200]}\n"
                + f"      reason: {(longest.get('reason_for_recall') or '')[:400]}\n"
            )
    return cache[event]


def known_pair_block(pair: Any, texts: PairTexts) -> str:  # noqa: ANN401
    """Render one pair of a pair set: recall, report and the recalls known at the report date."""
    event = texts.events[pair.res_event_number]
    report = pair.mdr_report_key
    index_row = texts.index_rows.loc[report] if report in texts.index_rows.index else None
    narrative = texts.narratives.loc[report] if report in texts.narratives.index else None

    def identifier(column: str) -> str:
        return index_row[column] if index_row is not None and column in index_row.index else ""

    known = [known_event for known_event in (pair.known_recalls or "").split(";") if known_event]
    if known:
        known_text = "".join(known_txt(texts, known_event) for known_event in known[:KNOWN_FULL_MAX])
        if len(known) > KNOWN_FULL_MAX:
            known_text += "".join(known_txt(texts, known_event, short=True) for known_event in known[KNOWN_FULL_MAX:])
    else:
        known_text = "    none\n"
    return (
        f"=== PAIR {pair.pair_id} ===\n"
        f"RECALL: firm={event['firm']} | product codes={';'.join(sorted(event['codes']))}\n"
        f"  product: {event['product_description'][:600]}\n"
        f"  lot/model codes: {event['code_info'][:400]}\n"
        f"  reason for recall: {event['reason'][:2500]}\n"
        f"REPORT: received {identifier('date_received')} | manufacturer={identifier('mfr')} "
        f"| brand={identifier('brand')} | model={identifier('model')} | catalog={identifier('catalog')} "
        f"| lot={identifier('lot')} | UDI={identifier('udi')} | premarket={identifier('pma_pmn')} "
        f"| product code={identifier('product_code')} "
        f"| event type={narrative['event_type'] if narrative is not None else ''}\n"
        f"  narrative: {narrative['narrative'] if narrative is not None else ''}\n"
        f"  KNOWN EARLIER RECALLS of this device at the report date:\n{known_text}"
    )


# ---------------------------------------------------------------- 3. calls


def normalize(answers: list[Any], fields: list[str]) -> list[Answer]:
    """Answers may be objects (verbose) or positional arrays (compact); return objects."""
    return [
        dict(zip(fields, answer)) if isinstance(answer, list) else answer
        for answer in answers
        if isinstance(answer, (dict, list))
    ]


def answers_of_batch(reply: str, batch: pd.DataFrame, fields: list[str]) -> list[Answer]:
    """Read the JSON array out of a reply and keep the answers that belong to the batch."""
    array = re.search(r"\[.*\]", reply, flags=re.S)
    answers = normalize(json.loads(array.group(0)), fields)  # pyright: ignore[reportOptionalMemberAccess]
    ids = set(batch.pair_id)
    return [answer for answer in answers if answer.get("pair_id") in ids]


def call_morpheus(judge: Judge, prompt: str, batch: pd.DataFrame, model: str | None = None) -> CallResult:
    """OpenAI-compatible chat call to Morpheus.

    -> (results, status, meta); meta = latency and token usage of the successful call (the bench mode aggregates
    them).
    """
    body = {
        "model": model or judge.options.models[0],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 400 + 320 * len(batch),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    last = ""
    started = time.time()
    for attempt in range(MORPHEUS_ATTEMPTS):
        try:
            response = requests.post(
                MORPHEUS_URL, headers={"Authorization": f"Bearer {judge.morpheus_key}"}, json=body, timeout=600
            )
            if response.status_code == 429:
                time.sleep(30 * (attempt + 1))
                last = "429"
                continue
            if response.status_code != 200:
                last = f"HTTP {response.status_code} {response.text[:200]}"
                time.sleep(5)
                continue
            payload = response.json()
            reply = payload["choices"][0]["message"].get("content") or ""
            answers = answers_of_batch(reply, batch, judge.answer_fields)
            if len(answers) == len(batch):
                usage = payload.get("usage") or {}
                return (
                    answers,
                    "ok",
                    {
                        "latency": time.time() - started,
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "attempts": attempt + 1,
                    },
                )
            last = f"incomplete {len(answers)}/{len(batch)}"
        except Exception as error:  # noqa: BLE001
            last = str(error)[:300]
    status = "limit" if last == "429" else "failed"
    return [], status, {"latency": time.time() - started, "error": last[:120]}


def call_claude(judge: Judge, prompt: str, batch: pd.DataFrame) -> CallResult:
    """Call the local `claude` CLI with the prompt on stdin."""
    command = ["claude", "-p", "--model", judge.options.model, "--output-format", "json"]
    last = ""
    for _ in range(CLAUDE_ATTEMPTS):
        try:
            process = subprocess.run(command, input=prompt, capture_output=True, text=True, timeout=300)
            raw = process.stdout.strip()
            try:
                output = json.loads(raw)
            except json.JSONDecodeError:
                output = {"result": raw, "is_error": process.returncode != 0}
            reply = output.get("result", "") if isinstance(output, dict) else str(output)
            last = (reply or "")[:300] + " | " + (process.stderr or "")[:300]
            if (isinstance(output, dict) and output.get("is_error")) or process.returncode != 0:
                if LIMIT_PAT.search(last):
                    return [], "limit", {}
                continue
            answers = answers_of_batch(reply, batch, judge.answer_fields)
            if len(answers) == len(batch):
                return answers, "ok", {}
        except Exception as error:  # noqa: BLE001
            last = str(error)[:300]
    if LIMIT_PAT.search(last):
        return [], "limit", {}
    return [], "failed", {}


def call(judge: Judge, batch: pd.DataFrame, model: str | None = None) -> CallResult:
    """-> (results, status, meta) with status in {'ok', 'failed', 'limit', 'skipped'}; never raises."""
    if judge.stop.is_set():
        return [], "skipped", {}
    prompt = judge.instruction + "\n" + "\n".join(judge.render(pair) for pair in batch.itertuples(index=False))
    if judge.options.provider == "morpheus":
        return call_morpheus(judge, prompt, batch, model)
    return call_claude(judge, prompt, batch)


# ---------------------------------------------------------------- 4. the run


def md5_of(text: str) -> str:
    """Hash a text (the evidence of a pair) to find identical prompts."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def one_pair_per_prompt(sample: pd.DataFrame, set_name: str, files: Files, texts: PairTexts) -> pd.DataFrame:
    """Keep one pair per distinct prompt; the twins are recorded once and expanded by 09.

    v1.0 dedup: pairs whose rendered evidence is identical (same recall, same narrative text, same brand/model/
    catalog/product code, same known-recall list) get ONE verdict; twins are recorded once in
    judge_dups_<set>.parquet. Bulk-filed reports share their text: ~20% of the benchmark pairs (measured
    2026-09-23).
    """
    n_all_pairs = len(sample)
    twins_file = files.sample.parent / f"judge_dups_{set_name}.parquet"
    if twins_file.exists():
        twins = pd.read_parquet(twins_file)
    else:
        narrative_text = texts.narratives.narrative.str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
        identifiers = texts.index_rows[["brand", "model", "catalog", "product_code"]].astype(str).agg("|".join, axis=1)
        key = (
            sample.res_event_number
            + "|"
            + sample.mdr_report_key.map(narrative_text).fillna("")
            + "|"
            + sample.mdr_report_key.map(identifiers).fillna("")
            + "|"
            + sample.known_recalls.fillna("")
        )
        digest = key.map(md5_of)
        representative = sample.groupby(digest.to_numpy()).pair_id.transform("first")
        twins = pd.DataFrame({"pair_id": sample.pair_id.to_numpy(), "rep_id": representative.to_numpy()})
        twins.to_parquet(twins_file, index=False)
    sample = sample[sample.pair_id.isin(set(twins.rep_id))]
    print(
        f"dedup: {n_all_pairs:,} pairs -> {len(sample):,} distinct prompts "
        f"({1 - len(sample) / n_all_pairs:.1%} judged once via twins; {twins_file.name})",
        flush=True,
    )
    return sample


def pairs_to_judge(sample: pd.DataFrame, done_by_all: set[str], options: Options) -> pd.DataFrame:
    """Put the pairs that still need a verdict into run order."""
    todo = sample[~sample.pair_id.isin(done_by_all)].sample(frac=1, random_state=3)  # shuffle so batches mix events
    if options.set_name:
        # round-robin over events: every event gets its first pairs judged early, so partial results
        # already answer the per-event question (precursor present? how early?) for all events
        rank = todo.groupby("res_event_number").cumcount()
        todo = todo.assign(_rank=rank).sort_values(["_rank"], kind="stable").drop(columns="_rank")
    if options.limit:
        todo = todo.head(options.limit)
    return todo


def start_run(sample: pd.DataFrame, n_all_pairs: int, done: dict[str, set[str]], judge: Judge, files: Files) -> Run:
    """Work out what is left to judge, write the state file and open the result files.

    done: per model, the pairs judged before this run.
    """
    options = judge.options
    models = options.models
    paths = result_files(options, files)
    done_by_all = set.intersection(*done.values()) if models else set()
    todo = pairs_to_judge(sample, done_by_all, options)
    todo_mask = {model: (~todo.pair_id.isin(done[model])).to_numpy() if done[model] else None for model in models}
    already = ", ".join(f"{model_name(model, options)}={len(done[model]):,}" for model in models)
    print(f"judging {len(todo):,} pairs over {len(models)} model(s) (already done: " + already + ")", flush=True)
    state = {
        "set": options.set_name or "stratified",
        "models": models,
        "total_pairs": int(len(sample)),
        "total_pairs_incl_twins": int(n_all_pairs),
        "done_pairs": {model: int(len(done[model])) for model in models},
        "prompt_hash": prompt_hash(judge.instruction),
        "output_format": options.output_format,
        "render_version": RENDER_VERSION,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "running",
    }
    files.state.write_text(json.dumps(state, indent=1))
    outputs: dict[str, TextIO] = {model: open(paths[model], "a") for model in models}  # noqa: SIM115
    return Run(sample, todo, todo_mask, done, outputs, state, files.state, ok_pairs={model: 0 for model in models})


def model_name(model: str, options: Options) -> str:
    """Short name of a model in progress lines."""
    return model_tag(model, options.provider).strip("_") or model


def run_window(
    judge: Judge, run: Run, workers: int, batch: int, i_start: int, max_seconds: float | None = None
) -> tuple[int, dict[str, Any]]:
    """Judge todo[i_start:] with the given worker count and pairs per call.

    Stops at the end of todo, on a pause, or after max_seconds (bench window). Batches are sliced lazily
    (materialising ~300k slices up front cost several GB of RAM); submissions go in chunks so a pause does not leave
    thousands of queued futures spinning.
    -> (next pair index, stats of this window)
    """
    options, todo = judge.options, run.todo
    models = options.models
    window_start = time.time()
    window_pairs = {model: 0 for model in models}
    window_calls = window_failed = 0
    window_errors: dict[str, int] = {}
    latencies: list[float] = []
    prompt_tokens = completion_tokens = 0
    n_batches = (len(todo) - i_start + batch - 1) // batch

    def tasks(first: int, last: int) -> list[tuple[pd.DataFrame, str]]:
        out = []
        for i in range(first, min(last, n_batches)):
            low, high = i_start + i * batch, i_start + (i + 1) * batch
            pairs = todo.iloc[low:high]
            for model in models:
                mask = run.todo_mask[model]
                for_model = pairs[mask[low:high]] if mask is not None else pairs
                if len(for_model):
                    out.append((for_model, model))
        return out

    chunk = max(1, workers * 4 // len(models))  # batches per chunk (each batch -> one call per model)
    next_batch = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        while next_batch < n_batches and not judge.stop.is_set():
            if max_seconds and time.time() - window_start > max_seconds:
                break
            futures = {
                executor.submit(call, judge, pairs, model): (pairs, model)
                for pairs, model in tasks(next_batch, next_batch + chunk)
            }
            for future in as_completed(futures):
                _, model = futures[future]
                answers, status, meta = future.result()
                if status == "ok":
                    run.ok_calls += 1
                    window_calls += 1
                    run.ok_pairs[model] += len(answers)
                    window_pairs[model] += len(answers)
                    run.consecutive_failures = 0
                    latencies.append(meta.get("latency", 0.0))
                    prompt_tokens += meta.get("prompt_tokens", 0)
                    completion_tokens += meta.get("completion_tokens", 0)
                    for answer in answers:
                        run.outputs[model].write(json.dumps(answer) + "\n")
                    run.outputs[model].flush()
                elif status in ("failed", "limit"):
                    run.failed_calls += 1
                    window_failed += 1
                    run.consecutive_failures += 1
                    error = (meta.get("error") or "?").split(" ")[0][:40]  # timeout / incomplete / HTTP / 429
                    window_errors[error] = window_errors.get(error, 0) + 1
                    # an explicit limit message, or 3 failures in a row -> pause; results so far are on disk.
                    # In bench mode a failing setting (e.g. batch 24 -> incomplete answers) is a measurement, not a
                    # reason to stop the dry run: only a real limit pauses (bench 2026-09-21 died on 6x24 after 6 h).
                    repeated = run.consecutive_failures >= FAILURES_BEFORE_PAUSE and not options.bench
                    if status == "limit" or repeated:
                        judge.stop.set()
                        run.paused = True
            next_batch += chunk
            if (next_batch // chunk) % 5 == 0 or judge.stop.is_set():
                elapsed = max(1, time.time() - window_start)
                rate = sum(window_pairs.values()) / len(models) / elapsed  # pairs per hour PER MODEL, this window
                remaining = len(todo) - i_start - sum(window_pairs.values()) / len(models)
                progress = "  ".join(
                    f"{model_name(model, options)} ~{len(run.done[model]) + run.ok_pairs[model]:,}" for model in models
                )
                print(
                    f"  {progress} / {len(run.sample):,} pairs  ok_calls {run.ok_calls}  failed {run.failed_calls}  "
                    f"{rate * 3600:,.0f} pairs/h per model "
                    f"({workers}x{batch})  eta {remaining / max(rate, 1e-6) / 3600:.1f} h",
                    flush=True,
                )
                run.state.update(
                    {
                        "done_pairs": {model: int(len(run.done[model]) + run.ok_pairs[model]) for model in models},
                        "failed_calls": run.failed_calls,
                        "pairs_per_hour_per_model": round(rate * 3600),
                        "workers": workers,
                        "batch": batch,
                        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                run.state_file.write_text(json.dumps(run.state, indent=1))
    elapsed = max(1e-6, time.time() - window_start)
    n_pairs = sum(window_pairs.values())
    latencies.sort()
    stats = {
        "start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(window_start)),
        "seconds": round(elapsed),
        "workers": workers,
        "batch": batch,
        "models": models,
        "pairs_per_model": n_pairs / len(models),
        "pairs_per_hour_per_model": round(n_pairs / len(models) / elapsed * 3600),
        "ok_calls": window_calls,
        "failed_calls": window_failed,
        "errors": window_errors,
        "latency_p50_s": round(latencies[len(latencies) // 2], 1) if latencies else None,
        "latency_p90_s": round(latencies[int(len(latencies) * 0.9)], 1) if latencies else None,
        "prompt_tokens_per_pair": round(prompt_tokens / n_pairs) if n_pairs else None,
        "completion_tokens_per_pair": round(completion_tokens / n_pairs) if n_pairs else None,
    }
    return i_start + min(next_batch, n_batches) * batch, stats


def run_bench(judge: Judge, run: Run) -> None:
    """Throughput dry run.

    Cycle the settings, one window each, until --bench-hours; every window's stats are appended to the bench log
    with a timestamp, so day/night effects and the worker x batch optimum can be read off afterwards.
    """
    options = judge.options
    settings = [
        (int(workers), int(batch))
        for workers, batch in (setting.lower().split("x") for setting in options.bench.split(","))
    ]
    bench_log = LINK / "morpheus" / "throughput_bench.jsonl"
    bench_log.parent.mkdir(parents=True, exist_ok=True)
    position, n_windows, end = 0, 0, time.time() + options.bench_hours * 3600
    while position < len(run.todo) and time.time() < end and not judge.stop.is_set():
        workers, batch = settings[n_windows % len(settings)]
        n_windows += 1
        position, stats = run_window(judge, run, workers, batch, position, max_seconds=options.bench_minutes * 60)
        stats.update({"set": options.set_name or "stratified", "output_format": options.output_format})
        with open(bench_log, "a") as file:
            file.write(json.dumps(stats) + "\n")
        print(
            f"BENCH {workers}x{batch}: {stats['pairs_per_hour_per_model']:,} pairs/h per model | "
            f"latency p50 {stats['latency_p50_s']} s p90 {stats['latency_p90_s']} s | "
            f"{stats['prompt_tokens_per_pair']} prompt + {stats['completion_tokens_per_pair']} completion "
            f"tokens/pair | failed {stats['failed_calls']}",
            flush=True,
        )


def finish_run(judge: Judge, run: Run, files: Files) -> None:
    """Close the result files, write the final state, and exit with EXIT_PAUSED if the run was paused."""
    for output in run.outputs.values():
        output.close()
    paths = result_files(judge.options, files)
    n_done = {model: len(judged_pairs(paths[model])) for model in judge.options.models}
    if run.paused:
        status = "paused_usage_limit"
    else:
        status = "complete" if min(n_done.values()) >= len(run.sample) else "stopped"
    run.state.update(
        {
            "done_pairs": n_done,
            "failed_calls": run.failed_calls,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": status,
        }
    )
    run.state_file.write_text(json.dumps(run.state, indent=1))
    if run.paused:
        print(
            f"PAUSED (usage limit or repeated failures) at {n_done}/{len(run.sample):,} pairs; "
            f"results kept in {list(paths.values())}",
            flush=True,
        )
        sys.exit(EXIT_PAUSED)
    print(f"DONE {n_done}/{len(run.sample):,} -> {list(paths.values())}")


def main() -> None:
    """Build or reuse the sample of the set and, unless --dry-run, judge it."""
    options = parse_options()
    morpheus_key = read_morpheus_key(options)
    files = files_of(options)
    sample = load_or_build_sample(options, files)
    if options.dry_run:
        sys.exit(0)

    set_name = options.set_name
    instruction_text = instruction(set_name, options.output_format)
    render: Renderer = repeat_block if set_name == "repeat_recalls" else pair_block
    texts = None
    if set_name in PAIR_SETS:
        print(
            f"prompt hash {prompt_hash(instruction_text)} | format {options.output_format} | {RENDER_VERSION}",
            flush=True,
        )
        texts, sample = load_pair_texts(sample, files)
        render = functools.partial(known_pair_block, texts=texts)

    judge = Judge(options, instruction_text, render, compact_fields(set_name), morpheus_key)
    paths = result_files(options, files)
    done = {model: judged_pairs(paths[model]) for model in options.models}
    n_all_pairs = len(sample)
    if texts is not None and not options.bench:
        sample = one_pair_per_prompt(sample, set_name, files, texts)
    run = start_run(sample, n_all_pairs, done, judge, files)
    if options.bench:
        run_bench(judge, run)
    else:
        run_window(judge, run, options.workers, options.batch, 0)
    finish_run(judge, run, files)


if __name__ == "__main__":
    main()
