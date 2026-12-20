#!/usr/bin/env python3
"""Materialise identifier pools at REPORT level: one row per (recall event, report,
sub-tier) for reports received in the 36 months before initiation.

Two modes (env EVENTS):
  sample (default)  the 10 hand-verified Class I anchors + 60 random events per best
                    tier T1..T5 (~310 events), incl. a T5 same-category background sample
                    -> data/linking/semantic/pool_members.csv.gz (+ events_meta.json,
                    graded_report_numbers.json) for the semantic scripts 04-05.
  all               every 2013+ recall event, T1-T4 only (T5 is the haystack)
                    -> data/linking/candidates/candidate_table.parquet (+ events_meta.json,
                    candidate_table_summary.json): the frozen candidate universe.

Keys come from 02_identifier_coverage.py (event_keys.json.gz: GTINs, premarket numbers,
lot tokens, brand names, catalog/model values, FEIs, matched firm names, GS1 prefixes -
all as exact values of the report index), so every rule is a plain merge per shard:
  udi/premarket    exact, no firm guard (globally unique identifiers)
  token/catmodel/brand   same code AND same firm (reg_no == FEI or mfr name in matched names)
  xcatmodel (v7)   catalog/model value AND same firm, report code NOT in the recall's codes but a SIBLING code
                   (same FDA review panel; `sib_codes` in event_keys) -> T4
  fei/gs1/name     same code AND firm key
Windows: forward 36 months (FORWARD_WINDOW), earlier recalls / exposure 60 months (BACK_WINDOW, v7), see rules.py.
Per (event, sub-tier) at most CAP rows are kept as a uniform random sample (order
statistics on a random key); exact pool sizes live in identifier_coverage_events.csv.

DIRECTION=post (with EVENTS=all): the EXPOSURE table, mirror of the candidate table for the echo
design (docs/echo-attribution-2026-09-13.md, step E0): the same identifier-matched reports, but
received FROM initiation until the later of the recall's termination date and initiation + 36
months. One lookup from report -> recalls of its device already initiated at receipt ("known
recalls"), plus the per-recall echo diagnostic. -> data/linking/candidates/exposure_table.parquet
(+ exposure_table_summary.json). `before_termination` marks rows inside [initiation, termination].

DIRECTION=report (with EVENTS=all): REPORT-side coverage, echo-aware. For every one of the 22.7 M
reports: exposure (a recall of the device initiated in the 36 months BEFORE receipt: `prior_sub`,
`n_prior`, `days_since_prior`), the best tier to any recall initiated 0-36 months AFTER receipt
(`best_sub`, `n_events`, `min_lead`; uncapped), category-only flag `t5_any`, `censored` (follow-up
incomplete at the freeze), `hard_echo` (names an earlier recall, from 11 section F) and the class
exposed_hard_echo / exposed / clean_linked / category_only / none -> report_coverage.parquet
(+ report_coverage_summary.json, per year). Figure: 12_report_coverage_plot.py.
  PAIRS_SAMPLE=<n per year>: the individual matches in both directions for a stratified report sample plus the
  hard-labelled validation reports -> report_pairs_sample.parquet + report_sample_keys.parquet (input of 05
  SET=report_sample, the text attribution echo-vs-recall-ahead; see the PAIRS_SAMPLE comment below).

Run: .venv/bin/python scripts/linking/03_pool_members.py                # sample
     EVENTS=all CAP=5000 .venv/bin/python scripts/linking/03_pool_members.py
     EVENTS=all DIRECTION=post .venv/bin/python scripts/linking/03_pool_members.py
     EVENTS=all DIRECTION=report .venv/bin/python scripts/linking/03_pool_members.py
     EVENTS=all DIRECTION=report PAIRS_SAMPLE=50000 .venv/bin/python scripts/linking/03_pool_members.py
"""

import glob
import gzip
import json
import os
import random
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import (  # noqa: E402
    BACK_WINDOW,
    FORWARD_WINDOW,
    GS1_LEN,
    IDX,
    LINK,
    SEM,
    SUB2TIER,
    SUBTIERS,
    load_recalls,
    norm_firm,
    sibling_codes,
    to_ord,
)

type EventNumber = str  # res_event_number
type EventKeys = dict[str, Any]  # the keys of one recall event, as written by 02 (event_keys.json.gz)
type Stratum = str  # "anchor", the best tier of the event, or "" (mode all, event without a coverage row)
type Record = dict[str, Any]

MODE = os.environ.get("EVENTS", "sample")
# pre = candidate table (reports before initiation), post = exposure table (after initiation),
# report = REPORT-side coverage: for every report, the best identifier tier to ANY recall initiated in the 36 months
#          after receipt (uncapped, aggregated per report) + category-only flag + censoring -> report_coverage.parquet
DIRECTION = os.environ.get("DIRECTION", "pre")
# PAIRS_SAMPLE=<n reports per receipt year> (DIRECTION=report only): instead of the aggregated coverage table, write
# the individual (report, recall) identifier matches in BOTH directions (recalls initiated in the 36 months before
# receipt = the report's known recalls; recalls in the 36 months after = the links the pipeline looks for) for a
# stratified random sample of reports, plus the hard-labelled reports needed to validate a text attribution
# (reports that name an earlier recall = truth "echo"; manufacturer precursor labels = truth "recall ahead").
# -> candidates/report_pairs_sample.parquet + report_sample_keys.parquet; consumed by 05 SET=report_sample.
PAIRS_SAMPLE = int(os.environ.get("PAIRS_SAMPLE", 0))
SHARDS = int(os.environ["SHARDS"]) if os.environ.get("SHARDS") else None  # smoke test: first N shards only
SUMMARY_ONLY = bool(os.environ.get("SUMMARY_ONLY"))  # report mode: recompute classes + summary from the parquet
# corpus freeze: a report needs day + WINDOW <= FREEZE_DAY for a complete follow-up
FREEZE_DAY: int = to_ord("2026-08-31")  # pyright: ignore[reportAssignmentType]
WINDOW = FORWARD_WINDOW  # 36 months: reports before initiation (candidate pairs), recalls after receipt (report view)
BACK = BACK_WINDOW  # 60 months (v7): exposure / earlier recalls of the device at receipt (rules.py for the data)
CAP = int(os.environ.get("CAP", 5000 if MODE == "all" else 3000))
CAP_BY_SUB = {"code": 300, "fei": 600, "gs1": 600, "name": 600} if MODE == "sample" else {}
PER_TIER = 60
ANCHORS = [
    "Z-1667-2025",
    "Z-1609-2024",
    "Z-0427-2026",
    "Z-2334-2025",
    "Z-0120-2021",
    "Z-0610-2020",
    "Z-1285-2024",
    "Z-0094-2024",
    "Z-0002-2025",
    "Z-0154-2023",
]
# smoke runs (e.g. SHARDS=8) set OUT_DIR to write elsewhere so the live tables are never overwritten
OUT_DIR = (
    Path(os.environ["OUT_DIR"]) if os.environ.get("OUT_DIR") else (SEM if MODE == "sample" else LINK / "candidates")
)
SEED = 20260903
SUB_ID = {subtier: position for position, subtier in enumerate(SUBTIERS)}
NO_LINK = len(SUBTIERS)  # value of best_sub / prior_sub for a report without an identifier link

GUARDED = {"token", "cat", "model", "brand", "xcat", "xmodel"}  # key tables that need the same firm on the report
SUB_OF = {"cat": "catmodel", "model": "catmodel", "xcat": "xcatmodel", "xmodel": "xcatmodel"}
XCODE = {"xcat", "xmodel"}  # merged without product code, then restricted to the recall's sibling codes
SHARD_COLUMNS = [
    "mdr_report_key",
    "date_received",
    "product_code",
    "pma_pmn",
    "udi",
    "reg_no",
    "mfr",
    "brand",
    "model",
    "catalog",
    "lot",
]
REPORT_COLUMNS = [
    "mdr_report_key",
    "day",
    "best_sub",
    "n_events",
    "min_lead",
    "prior_sub",
    "n_prior",
    "days_since_prior",
    "t5_any",
    "censored",
]
LINKED = ["T1", "T2", "T3", "T4"]
REPORT_CLASSES = ["exposed_hard_echo", "exposed_product", "exposed_firm", "clean_linked", "category_only", "none"]
PROGRESS_EVERY_SHARDS = 20
VALIDATION_ECHO_REPORTS = 30_000
VALIDATION_TOP_EVENT_REPORTS = 6_000
ECHO_MIN_REPORTS = 20  # an event needs this many matched reports around initiation for the echo diagnostic
ECHO_MONTHS_DAYS = 365
EXACT_POOL_COLUMNS = [
    "T1_udi",
    "T1_token",
    "T3_premarket",
    "T2_catmodel",
    "T2_brand",
    "T4_fei",
    "T4_gs1",
    "T4_name",
]
GRADED_PAIRS = LINK.parent / "audit_labels" / "extended_precision_graded_reason_only_stale.csv"


@dataclass
class KeyTables:
    """The identifiers of the chosen recall events as tables that merge with a shard of the report index."""

    events: dict[EventNumber, EventKeys]
    by_identifier: dict[str, pd.DataFrame]  # identifier -> (its report columns, ev)
    lots: pd.Series  # lot token -> ev, sorted by token
    event_codes: pd.DataFrame  # ev, product_code
    sibling_codes: pd.DataFrame  # ev, product_code of the same review panel (v7)
    event_feis: pd.DataFrame  # ev, reg_no
    event_names: pd.DataFrame  # ev, mfr_n
    windows: pd.DataFrame  # ev, init, lo (init - 36 m), term (termination day or -1), hi (end of exposure)
    termination: dict[EventNumber, int]  # ev -> latest termination day of its products, -1 if none


@dataclass
class PairsSample:
    """Settings and results of the PAIRS_SAMPLE run."""

    fraction_of_year: dict[int, float]  # receipt year -> share of the reports drawn
    validation: dict[str, str]  # report key -> "echo" | "precursor" (hard-labelled reports, always kept)
    report_keys: list[pd.DataFrame]  # per shard: the picked reports
    pairs: list[pd.DataFrame]  # per shard: their identifier matches in both directions


# ---------------------------------------------------------------- events
def choose_events(
    keys: dict[EventNumber, EventKeys], coverage: pd.DataFrame, event_of_product: Mapping[str | None, str | None]
) -> dict[EventNumber, Stratum]:
    """The events of this run with their stratum: a sample per best tier plus the anchors, or all events."""
    if MODE == "sample":
        chosen: dict[Any, Stratum] = {
            event_of_product[anchor]: "anchor" for anchor in ANCHORS if anchor in event_of_product
        }
        for tier in ("T1", "T2", "T3", "T4", "T5"):
            pool = [
                event
                for event in coverage[coverage["36m_best_tier"] == tier].res_event_number
                if event not in chosen and event in keys
            ]
            for event in random.sample(pool, min(PER_TIER, len(pool))):
                chosen[event] = tier
        return chosen
    best = dict(zip(coverage.res_event_number, coverage["36m_best_tier"]))
    return {event: best.get(event, "") for event in keys}


# ---------------------------------------------------------------- key tables (exact merge keys)
def table(rows: list[tuple[Any, ...]], cols: list[str]) -> pd.DataFrame:
    """A table of distinct rows; with the columns also when there is no row."""
    frame = pd.DataFrame(rows, columns=cols).drop_duplicates()  # pyright: ignore[reportArgumentType]
    return frame if len(frame) else pd.DataFrame(columns=cols)  # pyright: ignore[reportArgumentType]


def code_value_table(events: dict[EventNumber, EventKeys], values: str, column: str) -> pd.DataFrame:
    """(product code, value, event) for one list of values of the event keys."""
    rows = [(code, value, ev) for ev, keys in events.items() for code in keys["codes"] for value in keys[values]]
    return table(rows, ["product_code", column, "ev"])


def termination_day(product_rows: list[Record]) -> int:
    """Latest termination day of the products of an event, -1 if none has a termination date."""
    days = [to_ord(row.get("event_date_terminated")) for row in product_rows if row.get("event_date_terminated")]
    return max(days or [-1])  # pyright: ignore[reportArgumentType, reportReturnType]


def build_key_tables(events: dict[EventNumber, EventKeys], by_event: Mapping[str | None, list[Record]]) -> KeyTables:
    """Turn the event keys into merge tables and the window of every event."""
    by_identifier = {
        "udi": table([(gtin, ev) for ev, keys in events.items() for gtin in keys["gtins"]], ["udi", "ev"]),
        "premarket": table([(number, ev) for ev, keys in events.items() for number in keys["ks"]], ["pma_pmn", "ev"]),
        "cat": code_value_table(events, "cats", "catalog"),
        "model": code_value_table(events, "models", "model"),
        "brand": code_value_table(events, "brands", "brand"),
        "fei": code_value_table(events, "feis", "reg_no"),
        "gs1": code_value_table(events, "gs1", "gs1"),
        "name": code_value_table(events, "names", "mfr_n"),
    }
    # v7: catalog/model values without the product code in the key; the code check happens after the merge against
    # the recall's SIBLING codes (same FDA review panel, not its own), then the firm guard -> sub-tier xcatmodel (T4).
    # event_keys.json.gz from 02 v7 carries `sib_codes`; older key files get them computed here.
    for keys in events.values():
        if "sib_codes" not in keys:
            keys["sib_codes"] = sorted(sibling_codes(set(keys["codes"])))
    by_identifier["xcat"] = table(
        [(value, ev) for ev, keys in events.items() if keys["sib_codes"] for value in keys["cats"]], ["catalog", "ev"]
    )
    by_identifier["xmodel"] = table(
        [(value, ev) for ev, keys in events.items() if keys["sib_codes"] for value in keys["models"]], ["model", "ev"]
    )
    event_sibling_codes = table(
        [(ev, code) for ev, keys in events.items() for code in keys["sib_codes"]], ["ev", "product_code"]
    )
    if MODE == "sample":
        by_identifier["code"] = table(
            [(code, ev) for ev, keys in events.items() for code in keys["codes"]], ["product_code", "ev"]
        )
    # lot/serial tokens: some recalls list ~900k serials, so (code, lot, ev) would be 100M+ rows.
    # Keep a sorted (lot -> ev) series (22.7M rows), probe it with the shard's lot values, and
    # apply the code check afterwards via the event codes.
    lots = pd.Series(
        [ev for ev, keys in events.items() for _ in keys["lots"]],
        index=[token for keys in events.values() for token in keys["lots"]],
        name="ev",
    ).sort_index()
    event_codes = table([(ev, code) for ev, keys in events.items() for code in keys["codes"]], ["ev", "product_code"])
    event_feis = table([(ev, fei) for ev, keys in events.items() for fei in keys["feis"]], ["ev", "reg_no"])
    event_names = table([(ev, name) for ev, keys in events.items() for name in keys["names"]], ["ev", "mfr_n"])

    windows = pd.DataFrame({"ev": list(events), "init": [events[ev]["init"] for ev in events]})
    windows["lo"] = windows.init - WINDOW
    # termination = latest event_date_terminated over the event's products (-1 if none); exposure window ends at
    # the later of termination and initiation + BACK
    termination = {ev: termination_day(by_event.get(ev, [])) for ev in events}
    windows["term"] = windows.ev.map(termination)
    windows["hi"] = np.maximum(windows.term, windows.init + BACK)
    return KeyTables(
        events=events,
        by_identifier=by_identifier,
        lots=lots,
        event_codes=event_codes,
        sibling_codes=event_sibling_codes,
        event_feis=event_feis,
        event_names=event_names,
        windows=windows,
        termination=termination,
    )


def guard(matches: pd.DataFrame, tables: KeyTables) -> pd.DataFrame:
    """Keep rows whose report belongs to the event's firm (reg_no == FEI or mfr name matched)."""
    by_site = matches.merge(tables.event_feis, on=["ev", "reg_no"])
    by_name = matches.merge(tables.event_names, on=["ev", "mfr_n"])
    return pd.concat([by_site, by_name]).drop_duplicates(["ev", "mdr_report_key"])


def trim(frame: pd.DataFrame) -> pd.DataFrame:
    """Uniform sample of at most CAP rows per (event, sub-tier): keep the smallest random keys."""
    if not len(frame):
        return frame
    frame = frame.sort_values("u", kind="stable")
    rank = frame.groupby(["ev", "sub"]).cumcount().to_numpy()
    cap = np.array([CAP_BY_SUB.get(subtier, CAP) for subtier in SUBTIERS])[frame["sub"].to_numpy()]
    return frame[rank < cap]


# ---------------------------------------------------------------- one shard of the report index
def read_shard(shard_file: str) -> pd.DataFrame:
    """The reports of one index shard with a valid day of receipt, the normalised firm name and the GS1 prefix."""
    shard = pd.read_csv(shard_file, dtype=str, keep_default_na=False, usecols=SHARD_COLUMNS)
    received = pd.to_datetime(shard.date_received, format="%Y%m%d", errors="coerce")
    shard["day"] = received.map(lambda day: day.toordinal() if pd.notna(day) else -1).astype(np.int64)
    shard = shard[shard.day > 0]
    shard["mfr_n"] = shard.mfr.map({name: norm_firm(name) for name in shard.mfr.unique()})
    shard["gs1"] = np.where(shard.udi.str.len() == 14, shard.udi.str[:GS1_LEN], "")
    return shard


def shard_matches(shard: pd.DataFrame, tables: KeyTables) -> list[pd.DataFrame]:
    """Every identifier match of the shard's reports, one table per identifier: mdr_report_key, ev, day, sub.

    No window is applied here.
    """
    found: list[pd.DataFrame] = []
    lot_values = shard.lot[shard.lot != ""].unique()
    if len(lot_values) and len(tables.lots):
        hits = tables.lots[tables.lots.index.isin(lot_values)]
        if len(hits):
            matches = shard.merge(hits.reset_index().rename(columns={"index": "lot"}), on="lot").merge(
                tables.event_codes, on=["ev", "product_code"]
            )
            matches = guard(matches, tables)[["mdr_report_key", "ev", "day"]].copy()
            matches["sub"] = SUB_ID["token"]
            found.append(matches)
    for identifier, key_table in tables.by_identifier.items():
        if not len(key_table):
            continue
        matches = shard.merge(key_table, on=[column for column in key_table.columns if column != "ev"])
        if identifier in XCODE and len(matches):
            matches = matches.merge(tables.sibling_codes, on=["ev", "product_code"])
        if not len(matches):
            continue
        if identifier in GUARDED:
            matches = guard(matches, tables)
        matches = matches[["mdr_report_key", "ev", "day"]].copy()
        matches["sub"] = SUB_ID[SUB_OF.get(identifier, identifier)]
        found.append(matches)
    return found


# ---------------------------------------------------------------- report side (DIRECTION=report)
def initiation_days_by_code(events: dict[EventNumber, EventKeys]) -> dict[str, np.ndarray]:
    """Per product code the sorted initiation days of all events (category-only "T5" flag per report)."""
    days: dict[str, list[int]] = {}
    for keys in events.values():
        for code in keys["codes"]:
            days.setdefault(code, []).append(keys["init"])
    return {code: np.sort(np.array(values)) for code, values in days.items()}


def load_pairs_sample(rng: np.random.Generator) -> PairsSample:
    """Sampling fractions per receipt year and the hard-labelled validation reports of the PAIRS_SAMPLE run.

    Fraction per receipt year from the year totals of the last full report-mode run; a report is drawn by a stable
    hash of its key, so the sample is reproducible and independent of shard order.
    """
    with open(OUT_DIR / "report_coverage_summary.json") as handle:
        reports_of_year = {int(year): block["reports"] for year, block in json.load(handle)["by_year"].items()}
    fraction_of_year = {year: min(1.0, PAIRS_SAMPLE / reports) for year, reports in reports_of_year.items()}
    links = pd.read_parquet(
        LINK / "report_recall_links.parquet", columns=["mdr_report_key", "res_event_number", "relation"]
    )
    echo_keys = links[links.relation == "echo"].mdr_report_key.unique()
    validation = {
        key: "echo" for key in rng.choice(echo_keys, size=min(VALIDATION_ECHO_REPORTS, len(echo_keys)), replace=False)
    }
    labelled = links[links.relation == "precursor_label"]
    top_event = labelled.res_event_number.value_counts().index[0]  # one Medtronic event holds 84% of the labels: cap it
    precursor_keys = np.concatenate(
        [
            labelled[labelled.res_event_number != top_event].mdr_report_key.unique(),
            rng.choice(
                labelled[labelled.res_event_number == top_event].mdr_report_key.unique(),
                size=VALIDATION_TOP_EVENT_REPORTS,
                replace=False,
            ),
        ]
    )
    validation.update({key: "precursor" for key in precursor_keys})
    print(
        f"pairs sample: {PAIRS_SAMPLE:,} reports per year (fraction {min(fraction_of_year.values()):.3f}-"
        f"{max(fraction_of_year.values()):.3f}) "
        f"+ {sum(value == 'echo' for value in validation.values()):,} hard-echo and "
        f"{sum(value == 'precursor' for value in validation.values()):,} precursor-label reports",
        flush=True,
    )
    return PairsSample(fraction_of_year=fraction_of_year, validation=validation, report_keys=[], pairs=[])


def sample_pairs_of_shard(
    shard: pd.DataFrame, found: list[pd.DataFrame], tables: KeyTables, sample: PairsSample
) -> None:
    """Pick the shard's sampled and validation reports and keep their matches to recalls before and after receipt."""
    year = shard.date_received.str[:4].astype(int)
    uniform = pd.util.hash_pandas_object(shard.mdr_report_key, index=False).to_numpy() / np.float64(2**64)
    in_population = uniform < year.map(sample.fraction_of_year).fillna(0).to_numpy()
    validation = shard.mdr_report_key.map(sample.validation).fillna("")
    pick = in_population | (validation != "")
    sample.report_keys.append(
        pd.DataFrame(
            {
                "mdr_report_key": shard.mdr_report_key[pick].to_numpy(),
                "day": shard.day[pick].to_numpy(),
                "year": year[pick].to_numpy().astype(np.int16),
                "in_pop": in_population[pick],
                "val": validation[pick].to_numpy(),
            }
        )
    )
    if found:
        matches = pd.concat(found).merge(tables.windows[["ev", "init"]], on="ev")
        matches = matches[matches.mdr_report_key.isin(shard.mdr_report_key[pick])]
        matches = matches[(matches.init > matches.day - BACK) & (matches.init <= matches.day + WINDOW)].copy()
        matches["direction"] = np.where(matches.init <= matches.day, "prior", "forward")
        sample.pairs.append(
            matches.drop_duplicates(["mdr_report_key", "ev", "sub"])[
                ["mdr_report_key", "day", "ev", "init", "sub", "direction"]
            ]
        )


def report_rows_of_shard(
    shard: pd.DataFrame, found: list[pd.DataFrame], tables: KeyTables, code_inits: dict[str, np.ndarray]
) -> pd.DataFrame:
    """One row per report of the shard: links forward and back, the category flag and censoring (REPORT_COLUMNS).

    Per report: best sub-tier to any recall initiated within (day, day + WINDOW], number of such recalls,
    shortest lead; category-only flag; censoring (follow-up window not complete at the freeze).
    """
    reports = shard[["mdr_report_key", "day", "product_code"]].copy()
    if found:
        matches = pd.concat(found).merge(tables.windows[["ev", "init"]], on="ev")
        # forward: recalls of the device initiated in the 36 months AFTER receipt (the link the pipeline looks for)
        forward = matches[(matches.init > matches.day) & (matches.init <= matches.day + WINDOW)]
        forward_summary = forward.groupby("mdr_report_key").agg(
            best_sub=("sub", "min"), n_events=("ev", "nunique"), min_lead=("init", "min")
        )
        reports = reports.merge(forward_summary, left_on="mdr_report_key", right_index=True, how="left")
        reports["min_lead"] = reports.min_lead - reports.day
        # exposure: recalls of the device initiated in the 60 months BEFORE (or on) receipt -> the report may be echo
        prior = matches[(matches.init <= matches.day) & (matches.init > matches.day - BACK)]
        prior_summary = prior.groupby("mdr_report_key").agg(
            prior_sub=("sub", "min"), n_prior=("ev", "nunique"), last_prior=("init", "max")
        )
        reports = reports.merge(prior_summary, left_on="mdr_report_key", right_index=True, how="left")
        reports["days_since_prior"] = reports.day - reports.last_prior
    else:
        reports["best_sub"], reports["n_events"], reports["min_lead"] = np.nan, np.nan, np.nan
        reports["prior_sub"], reports["n_prior"], reports["days_since_prior"] = np.nan, np.nan, np.nan
    recall_ahead_in_code = np.zeros(len(reports), dtype=bool)
    for code, positions in reports.groupby("product_code").indices.items():
        inits = code_inits.get(str(code))
        if inits is None:
            continue
        days = reports.day.to_numpy()[positions]
        recall_ahead_in_code[positions] = np.searchsorted(inits, days + WINDOW, side="right") > np.searchsorted(
            inits, days, side="right"
        )
    reports["t5_any"] = recall_ahead_in_code
    reports["best_sub"] = reports.best_sub.fillna(NO_LINK).astype(np.int8)
    reports["n_events"] = reports.n_events.fillna(0).astype(np.int16)
    reports["min_lead"] = reports.min_lead.fillna(-1).astype(np.int16)
    reports["prior_sub"] = reports.prior_sub.fillna(NO_LINK).astype(np.int8)
    reports["n_prior"] = reports.n_prior.fillna(0).astype(np.int16)
    reports["days_since_prior"] = reports.days_since_prior.fillna(-1).astype(np.int16)
    reports["censored"] = reports.day + WINDOW > FREEZE_DAY
    return reports[REPORT_COLUMNS]


def write_pairs_sample(sample: PairsSample) -> None:
    """Write the sampled reports and their pairs (PAIRS_SAMPLE run)."""
    report_keys = pd.concat(sample.report_keys, ignore_index=True)
    pairs = pd.concat(sample.pairs, ignore_index=True)
    pairs["subtier"] = pairs["sub"].map(subtier_name)
    pairs["tier"] = pairs.subtier.map(SUB2TIER)
    pairs = pairs.rename(columns={"ev": "res_event_number"}).drop(columns=["sub"])
    report_keys.to_parquet(OUT_DIR / "report_sample_keys.parquet", index=False)
    pairs.to_parquet(OUT_DIR / "report_pairs_sample.parquet", index=False)
    print(
        f"DONE: {len(report_keys):,} sampled reports ({int(report_keys.in_pop.sum()):,} population, "
        f"{int((report_keys.val != '').sum()):,} validation), "
        f"{len(pairs):,} pairs ({(pairs.direction == 'prior').mean():.0%} prior) -> "
        f"{OUT_DIR / 'report_pairs_sample.parquet'}",
        flush=True,
    )


def subtier_name(sub: int) -> str:
    """Name of a sub-tier id."""
    return SUBTIERS[sub]


def timestamp_of_day(day: int) -> pd.Timestamp:
    """An ordinal day as a timestamp."""
    return pd.Timestamp.fromordinal(int(day))


def tier_of(sub: int) -> str:
    """Tier of a sub-tier id; "none" for the value that means no identifier link."""
    return SUB2TIER[SUBTIERS[sub]] if sub < len(SUBTIERS) else "none"


def classify_reports(reports: pd.DataFrame) -> pd.DataFrame:
    """Add tiers, exposure, the hard-echo mark, the receipt year and the echo-aware class to the report rows."""
    reports["best_tier"] = reports.best_sub.map(tier_of)
    reports.loc[(reports.best_tier == "none") & reports.t5_any, "best_tier"] = "T5"
    # tier of the closest identifier match to an EARLIER recall
    reports["prior_tier"] = reports.prior_sub.map(tier_of)
    # a recall of the device was initiated in the 60 months before receipt
    reports["exposed"] = reports.prior_sub < len(SUBTIERS)
    # hard echo: the report itself names an earlier recall (11 section F, relation 'echo')
    links_file = LINK / "report_recall_links.parquet"
    if links_file.exists():
        links = pd.read_parquet(links_file, columns=["mdr_report_key", "relation"])
        echo_keys = set(links.query("relation == 'echo'").mdr_report_key)
        reports["hard_echo"] = reports.mdr_report_key.isin(echo_keys)
    else:
        reports["hard_echo"] = False
    receipt = pd.to_datetime(reports.day.map(timestamp_of_day))
    reports["year"] = receipt.dt.year.astype(np.int16)
    # report class, echo-aware. Exposure is graded by the tier of the earlier recall: a prior at T1-T3 (same product,
    # family or device line) carries 14-28% hard-marked echo; a prior at T4 only (same firm and category) carries 2.7%,
    # barely above the unexposed 1.1%, so it is reported separately and not treated as echo.
    reports["cls"] = np.select(
        [
            reports.exposed & reports.hard_echo,
            reports.prior_tier.isin(["T1", "T2", "T3"]),
            reports.prior_tier == "T4",
            reports.best_tier.isin(LINKED),
            reports.best_tier == "T5",
        ],
        ["exposed_hard_echo", "exposed_product", "exposed_firm", "clean_linked", "category_only"],
        default="none",
    )
    return reports


def coverage_block(group: pd.DataFrame) -> dict[str, Any]:
    """Report-side coverage numbers of one group of reports (a receipt year, or all with complete follow-up)."""
    clean = group[~group.exposed]
    clean_tiers = clean.best_tier.value_counts()
    clean_linked = clean.best_tier.isin(LINKED)
    return {
        "reports": int(len(group)),
        "censored_pct": round(100 * float(group.censored.mean()), 1),
        "exposed": int(group.exposed.sum()),
        "exposed_hard_echo": int((group.exposed & group.hard_echo).sum()),
        "exposed_product": int((group.cls == "exposed_product").sum()),
        "exposed_firm": int((group.cls == "exposed_firm").sum()),
        "exposed_by_prior_tier_pct": {
            tier: round(100 * float((group.prior_tier == tier).mean()), 2) for tier in ["T1", "T2", "T3", "T4"]
        },
        "hard_echo_pct_by_prior_tier": {
            tier: round(100 * float(group.loc[group.prior_tier == tier, "hard_echo"].mean()), 1)
            for tier in ["T1", "T2", "T3", "T4", "none"]
            if (group.prior_tier == tier).any()
        },
        "exposed_pct": round(100 * float(group.exposed.mean()), 2),
        "exposed_also_linked_forward_pct": round(
            100 * float(group.loc[group.exposed, "best_tier"].isin(LINKED).mean()), 1
        )
        if group.exposed.any()
        else None,
        **{f"clean_{tier}": int(clean_tiers.get(tier, 0)) for tier in ["T1", "T2", "T3", "T4", "T5", "none"]},
        "clean_T1_pct": round(100 * float((clean.best_tier == "T1").sum() / len(group)), 2),
        "clean_T1_T2_pct": round(100 * float(clean.best_tier.isin(["T1", "T2"]).sum() / len(group)), 2),
        "clean_T1_T3_pct": round(100 * float(clean.best_tier.isin(["T1", "T2", "T3"]).sum() / len(group)), 2),
        "clean_T1_T4_pct": round(100 * float(clean_linked.sum() / len(group)), 2),
        "any_T1_T4_pct_ignoring_exposure": round(100 * float(group.best_tier.isin(LINKED).mean()), 2),
        "median_n_recalls_clean_linked": float(clean.loc[clean_linked, "n_events"].median())
        if clean_linked.any()
        else None,
        "median_lead_days_clean_linked": float(clean.loc[clean.min_lead >= 0, "min_lead"].median())
        if (clean.min_lead >= 0).any()
        else None,
    }


def write_report_coverage(report_rows: list[pd.DataFrame]) -> None:
    """Classify every report, write report_coverage.parquet and its summary per receipt year, and print both."""
    if report_rows:
        reports = pd.concat(report_rows, ignore_index=True)
    else:
        reports = pd.read_parquet(OUT_DIR / "report_coverage.parquet", columns=REPORT_COLUMNS)
    reports = classify_reports(reports)
    reports.to_parquet(OUT_DIR / "report_coverage.parquet", index=False)

    by_year = {int(year): coverage_block(group) for year, group in reports.groupby("year")}  # pyright: ignore[reportArgumentType]
    full = reports[~reports.censored]
    clean_linked = ~full.exposed & full.best_tier.isin(LINKED)
    summary = {
        "mode": MODE,
        "direction": DIRECTION,
        "window_days": WINDOW,
        "freeze": "2026-08-31",
        "n_reports": int(len(reports)),
        "reports_with_complete_followup": int(len(full)),
        "reports_censored": int(reports.censored.sum()),
        "complete_followup": coverage_block(full),
        "complete_followup_class_pct": {
            name: round(100 * float((full.cls == name).mean()), 2) for name in REPORT_CLASSES
        },
        "forward_T1_T4_pct_by_prior_tier": {
            tier: round(100 * float(full.loc[full.prior_tier == tier, "best_tier"].isin(LINKED).mean()), 1)
            for tier in ["T1", "T2", "T3", "T4", "none"]
        },
        "exposed_days_since_last_prior_quantiles": {
            q: int(full.loc[full.exposed, "days_since_prior"].quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
        }
        if full.exposed.any()
        else None,
        "clean_linked_n_recalls_quantiles": {
            q: int(full.loc[clean_linked, "n_events"].quantile(q)) for q in (0.5, 0.75, 0.9, 0.99)
        },
        "clean_linked_min_lead_days_quantiles": {
            q: int(full.loc[~full.exposed & (full.min_lead >= 0), "min_lead"].quantile(q))
            for q in (0.1, 0.25, 0.5, 0.75, 0.9)
        },
        "by_year": by_year,
    }
    with open(OUT_DIR / "report_coverage_summary.json", "w") as handle:
        json.dump(summary, handle, indent=1)
    print(json.dumps({name: value for name, value in summary.items() if name != "by_year"}, indent=1))
    shown = [
        "reports",
        "censored_pct",
        "exposed_pct",
        "clean_T1_pct",
        "clean_T1_T2_pct",
        "clean_T1_T4_pct",
        "any_T1_T4_pct_ignoring_exposure",
        "clean_T5",
        "clean_none",
    ]
    print(pd.DataFrame(by_year).T[shown].to_string())
    print(f"DONE -> {OUT_DIR / 'report_coverage.parquet'}", flush=True)


# ---------------------------------------------------------------- recall side (pre / post)
def rows_in_window(found: list[pd.DataFrame], tables: KeyTables, rng: np.random.Generator) -> pd.DataFrame:
    """The matches inside the window of their event, one row per (event, report, sub-tier), with a random key u."""
    matches = pd.concat(found).merge(tables.windows, on="ev")
    if DIRECTION == "post":
        matches = matches[(matches.day >= matches.init) & (matches.day < matches.hi)]
    else:
        matches = matches[(matches.day >= matches.lo) & (matches.day < matches.init)]
    matches = matches.drop(columns=["lo", "init", "term", "hi"]).drop_duplicates(["ev", "mdr_report_key", "sub"])
    matches["u"] = rng.random(len(matches))
    return matches


def labelled_rows(kept: pd.DataFrame, events: dict[EventNumber, EventKeys]) -> pd.DataFrame:
    """The kept rows with tier, sub-tier and days before the recall; `ev` becomes res_event_number."""
    rows = kept.drop(columns=["u"]).copy()
    rows["subtier"] = rows["sub"].map(subtier_name)
    rows["tier"] = rows.subtier.map(SUB2TIER)
    rows["init"] = rows.ev.map(lambda event: events[event]["init"])  # pyright: ignore[reportArgumentType]
    rows["days_before_recall"] = rows.init - rows.day
    return rows.rename(columns={"ev": "res_event_number"}).drop(columns=["sub", "init"])


def write_exposure_table(rows: pd.DataFrame, tables: KeyTables, class_of_event: dict[str, str]) -> None:
    """DIRECTION=post: write the exposure table and its summary with the echo diagnostic per event."""
    rows["class"] = rows.res_event_number.map(class_of_event)
    rows["days_after_recall"] = -rows.days_before_recall
    rows["before_termination"] = rows.day <= rows.res_event_number.map(tables.termination)
    rows = rows[
        [
            "res_event_number",
            "class",
            "tier",
            "subtier",
            "mdr_report_key",
            "day",
            "days_after_recall",
            "before_termination",
        ]
    ]
    rows.to_parquet(OUT_DIR / "exposure_table.parquet", index=False)
    exposed_reports = rows.groupby("res_event_number").mdr_report_key.nunique()
    # echo diagnostic per event: identifier-matched reports in the 12 months after vs before initiation
    # (before side from the candidate table, same rules and cap)
    candidates = pd.read_parquet(
        OUT_DIR / "candidate_table.parquet", columns=["res_event_number", "mdr_report_key", "days_before_recall"]
    )
    before = (
        candidates[candidates.days_before_recall <= ECHO_MONTHS_DAYS]
        .groupby("res_event_number")
        .mdr_report_key.nunique()
    )
    after = rows[rows.days_after_recall < ECHO_MONTHS_DAYS].groupby("res_event_number").mdr_report_key.nunique()
    both = pd.concat([before.rename("pre"), after.rename("post")], axis=1).fillna(0)
    both = both[(both.pre + both.post) >= ECHO_MIN_REPORTS]
    ratio = (both.post + 1) / (both.pre + 1)
    summary = {
        "mode": MODE,
        "direction": DIRECTION,
        "cap_per_event_subtier": CAP,
        "window_days": WINDOW,
        "n_events_in": len(tables.events),
        "events_with_termination_date_pct": round(100 * float((tables.windows.term > 0).mean()), 1),
        "n_events_with_exposed_reports": int(exposed_reports.shape[0]),
        "rows": int(len(rows)),
        "unique_reports": int(rows.mdr_report_key.nunique()),
        "rows_per_tier": rows.tier.value_counts().to_dict(),
        "rows_per_subtier": rows.subtier.value_counts().to_dict(),
        "rows_before_termination_pct": round(100 * float(rows.before_termination.mean()), 1),
        "exposed_reports_per_event_quantiles": {
            q: int(exposed_reports.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
        },
        "days_after_quantiles": {q: int(rows.days_after_recall.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "echo_12m_after_vs_before": {
            "events_with_ge20_reports": int(len(both)),
            "ratio_quantiles": {q: round(float(ratio.quantile(q)), 2) for q in (0.25, 0.5, 0.75, 0.9)},
            "share_gt_2x_pct": round(100 * float((ratio > 2).mean()), 1),
            "share_gt_5x_pct": round(100 * float((ratio > 5).mean()), 1),
            "share_lt_0_5x_pct": round(100 * float((ratio < 0.5).mean()), 1),
        },
    }
    with open(OUT_DIR / "exposure_table_summary.json", "w") as handle:
        json.dump(summary, handle, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"DONE -> {OUT_DIR / 'exposure_table.parquet'}", flush=True)


def write_events_meta(
    tables: KeyTables,
    chosen: dict[EventNumber, Stratum],
    by_event: Mapping[str | None, list[Record]],
    class_of_event: dict[str, str],
) -> None:
    """Write stratum, firm, codes, initiation day, class and the longest reason text of every event."""
    meta = {}
    for event, keys in tables.events.items():
        product_rows = by_event.get(event, [])
        meta[event] = {
            "stratum": chosen[event],
            "firm": keys["firm"],
            "codes": keys["codes"],
            "init_ord": keys["init"],
            "class": class_of_event.get(event, ""),
            "reason": max((row.get("reason_for_recall") or "" for row in product_rows), key=len)
            if product_rows
            else "",
        }
    with open(OUT_DIR / "events_meta.json", "w") as handle:
        json.dump(meta, handle, indent=1)


def write_sample_pools(rows: pd.DataFrame, chosen: dict[EventNumber, Stratum]) -> None:
    """Mode sample: write the pool members and the report numbers of the hand-graded pairs."""
    rows["stratum"] = rows.res_event_number.map(lambda event: chosen[event])  # pyright: ignore[reportArgumentType]
    # a report can satisfy several sub-tiers of one event; the semantic step keeps one row per (event, tier, report)
    rows = rows.drop_duplicates(["res_event_number", "tier", "mdr_report_key"])
    rows = rows[["res_event_number", "stratum", "tier", "subtier", "mdr_report_key", "day", "days_before_recall"]]
    rows.to_csv(OUT_DIR / "pool_members.csv.gz", index=False)
    graded = pd.read_csv(GRADED_PAIRS, dtype=str, keep_default_na=False)
    with open(OUT_DIR / "graded_report_numbers.json", "w") as handle:
        json.dump(sorted(set(graded.report_number)), handle)
    print(
        f"DONE: {len(rows):,} (event, tier, report) rows over {rows.res_event_number.nunique()} events; "
        f"per tier: {rows.tier.value_counts().to_dict()}",
        flush=True,
    )


def write_candidate_table(
    rows: pd.DataFrame, tables: KeyTables, coverage: pd.DataFrame, class_of_event: dict[str, str]
) -> None:
    """Mode all, direction pre: write the candidate table and its summary."""
    rows["class"] = rows.res_event_number.map(class_of_event)
    rows = rows[["res_event_number", "class", "tier", "subtier", "mdr_report_key", "day", "days_before_recall"]]
    rows.to_parquet(OUT_DIR / "candidate_table.parquet", index=False)
    # summary: per event, best tier reached and number of distinct candidate reports (capped)
    best_tier = rows.groupby("res_event_number").tier.min()
    candidates = rows.groupby("res_event_number").mdr_report_key.nunique()
    exact_pools = {
        column: pd.to_numeric(coverage.set_index("res_event_number")[f"36m_{column}"]) for column in EXACT_POOL_COLUMNS
    }
    capped = {
        column: int((pool > CAP_BY_SUB.get(column.split("_")[1], CAP)).sum()) for column, pool in exact_pools.items()
    }
    summary = {
        "mode": MODE,
        "cap_per_event_subtier": CAP,
        "window_days": WINDOW,
        "n_events_in": len(tables.events),
        "n_events_with_T1_T4_candidates": int(candidates.shape[0]),
        "rows": int(len(rows)),
        "unique_reports": int(rows.mdr_report_key.nunique()),
        "rows_per_tier": rows.tier.value_counts().to_dict(),
        "rows_per_subtier": rows.subtier.value_counts().to_dict(),
        "events_by_best_tier_in_table": best_tier.value_counts().to_dict(),
        "distinct_candidates_per_event_quantiles": {
            q: int(candidates.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
        },
        "events_hitting_cap_per_subtier": capped,
        "lead_days_quantiles": {q: int(rows.days_before_recall.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
    }
    with open(OUT_DIR / "candidate_table_summary.json", "w") as handle:
        json.dump(summary, handle, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"DONE -> {OUT_DIR / 'candidate_table.parquet'}", flush=True)


def main() -> None:
    """Match every shard of the report index against the chosen recall events and write the tables of the mode."""
    if DIRECTION in ("post", "report") and MODE != "all":
        sys.exit(f"DIRECTION={DIRECTION} needs EVENTS=all")
    if PAIRS_SAMPLE and DIRECTION != "report":
        sys.exit("PAIRS_SAMPLE needs DIRECTION=report")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    rng = np.random.default_rng(SEED)

    with gzip.open(LINK / "event_keys.json.gz", "rt", encoding="utf-8") as handle:
        all_keys = json.load(handle)
    coverage = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
    by_event, event_of_product = load_recalls()
    chosen = choose_events(all_keys, coverage, event_of_product)
    events = {event: all_keys[event] for event in chosen if event in all_keys}
    print(f"mode={MODE} events={len(events)} cap={CAP}", flush=True)

    tables = build_key_tables(events, by_event)
    if DIRECTION == "post":
        print(
            f"exposure window: initiation -> max(termination, +{BACK} d); "
            f"events with termination date: {(tables.windows.term > 0).mean():.1%}",
            flush=True,
        )
    print(
        "key rows: "
        + " ".join(f"{identifier}={len(key_table):,}" for identifier, key_table in tables.by_identifier.items())
        + f" lot={len(tables.lots):,}",
        flush=True,
    )

    code_inits = initiation_days_by_code(events) if DIRECTION == "report" else {}
    sample = load_pairs_sample(rng) if PAIRS_SAMPLE else None
    shards = sorted(glob.glob(str(IDX / "*.csv.gz")))
    if SHARDS is not None:
        shards = shards[:SHARDS]
    if DIRECTION == "report" and SUMMARY_ONLY:
        shards = []

    report_rows: list[pd.DataFrame] = []
    new_rows: list[pd.DataFrame] = []  # rows in the window since the last trim
    kept: pd.DataFrame | None = None  # rows kept so far, at most CAP per (event, sub-tier)
    for position, shard_file in enumerate(shards):
        shard = read_shard(shard_file)
        found = shard_matches(shard, tables)
        at_progress_step = (position + 1) % PROGRESS_EVERY_SHARDS == 0 or position == len(shards) - 1
        if sample is not None:
            sample_pairs_of_shard(shard, found, tables, sample)
            if at_progress_step:
                print(
                    f"  [{position + 1}/{len(shards)}] sampled reports {sum(len(r) for r in sample.report_keys):,}, "
                    f"pairs {sum(len(p) for p in sample.pairs):,}",
                    flush=True,
                )
            continue
        if DIRECTION == "report":
            report_rows.append(report_rows_of_shard(shard, found, tables, code_inits))
            if at_progress_step:
                print(f"  [{position + 1}/{len(shards)}] reports {sum(len(r) for r in report_rows):,}", flush=True)
            continue
        if found:
            new_rows.append(rows_in_window(found, tables, rng))
        if at_progress_step:
            if new_rows:
                kept = trim(pd.concat([kept, *new_rows]) if kept is not None else pd.concat(new_rows))
            new_rows = []
            print(f"  [{position + 1}/{len(shards)}] rows kept {0 if kept is None else len(kept):,}", flush=True)

    if sample is not None:
        write_pairs_sample(sample)
        sys.exit(0)
    if DIRECTION == "report":
        write_report_coverage(report_rows)
        sys.exit(0)

    assert kept is not None, "no shard was read"
    rows = labelled_rows(kept, events)
    class_of_event = dict(zip(coverage.res_event_number, coverage["class"]))
    if DIRECTION == "post":
        write_exposure_table(rows, tables, class_of_event)
        sys.exit(0)
    write_events_meta(tables, chosen, by_event, class_of_event)
    if MODE == "sample":
        write_sample_pools(rows, chosen)
    else:
        write_candidate_table(rows, tables, coverage, class_of_event)


if __name__ == "__main__":
    main()
