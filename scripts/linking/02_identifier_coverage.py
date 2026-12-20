#!/usr/bin/env python3
"""Identifier coverage of recall events by deterministic device identifiers (v6, 2026-09-14).

For every recall event initiated 2013+, count MAUDE reports in the pre-recall
window that share an identifier, per tier (see README for the full table and history):

  T1 exact product  T1_udi: recall GTIN-14 == report udi (globally unique -> no guard)
                    T1_token: recall lot/serial/part token == report lot, same product
                    code AND SAME FIRM (report reg_no == recall FEI, or IDF-matched
                    manufacturer name) -- firm guard against token collisions
  T2 product family same product code AND same firm AND (catalog/model common prefix
                    [T2_catmodel] OR non-generic brand in recall description [T2_brand])
  T3 device line    recall k_numbers/pma_numbers (OWN fields) == report pma_pmn_number
                    (globally unique -> no guard; a clearance spans catalog numbers and codes)
  T4 firm+category  same code AND (reg_no == FEI [T4_fei] OR same 9-digit GS1 prefix of the
                    GTIN [T4_gs1] OR IDF firm-name score >= calibrated cutoff [T4_name])
  T5 category       same product code
  T0 none

History: v4 (2026-09-02) firm guard on token sub-tiers at REPORT level (unguarded counts kept as
*_raw columns); v5 (2026-09-06) gs1 T3 -> T4, IDF firm matcher replaces token_set_ratio;
v6 (2026-09-14) premarket and catalog/model+brand swapped (judge: catalog/model+brand identifies
the device better). Labels only; the counts per sub-tier never changed.
v7 (2026-09-21) new T4 sub-tier xcatmodel: firm-guarded catalog/model match on a SIBLING product code
(same FDA review panel, not in the recall's own code list; panel map from openFDA
device/classification in data/linking/product_code_classification.csv). Recovers the 18% of
manufacturer-labelled true pairs the code guard dropped (98% of them share the panel; the 21 CFR
regulation number is unusable: missing for Class III codes). Event keys carry `sib_codes` for 03.

Windows 24/36 months before event_date_initiated; clock = date_received.
Unit: recall EVENT. Outputs: data/linking/identifier_coverage_events.csv,
identifier_coverage_summary.json.  SMOKE=N -> first N shards only.
Run: .venv/bin/python scripts/linking/02_identifier_coverage.py
"""

import bisect
import csv
import glob
import gzip
import io
import json
import os
import re
import sys
import zipfile
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import (  # noqa: E402
    GS1_LEN,
    GTIN14,
    MIN_PREFIX,
    NAME_CUTOFF_DEFAULT,
    NAME_DECAY_DEFAULT,
    NAME_MODE_DEFAULT,
    PREFIX_RATIO,
    IdfFirmMatcher,
    MatchMode,
    id_tokens,
    load_classification,
    lot_tokens,
    norm_firm,
    norm_id,
    norm_pma,
    norm_text,
    sibling_codes,
)

type Day = int  # a date as its proleptic ordinal
type WindowName = str  # e.g. "36m"
type PoolCounts = dict[str, int]  # sub-tier column -> number of reports in the window
type TierShares = dict[str, dict[str, float | int]]  # best tier -> {"n": events, "pct": share of the events}

ROOT = Path(__file__).resolve().parents[2]
IDX = ROOT / "data" / "linking" / "report_index"
FREEZE = ROOT / "data" / "freeze" / "2026-08-31"
OUT_DIR = ROOT / "data" / "linking"
JUDGED_PAIRS = ROOT / "data" / "linking" / "semantic" / "judge_results_joined.csv"

# WINDOWS="12m:365,24m:730,36m:1095,48m:1460,60m:1825" replaces the two default windows
WINDOWS: dict[WindowName, int] = (
    {name: int(days) for name, days in (part.split(":") for part in os.environ["WINDOWS"].split(","))}
    if os.environ.get("WINDOWS")
    else {"24m": 730, "36m": 1095}
)
OUT_SUFFIX = os.environ.get("OUT_SUFFIX", "")  # keeps the reference outputs untouched
# v5 firm-name matching: IDF-weighted soft token overlap (rules.IdfFirmMatcher), cutoff calibrated
# from data (CALIBRATE=1 prints the sweep and exits). FIRM_CUTOFF (token_set_ratio 85) is v4, kept
# only for the calibration comparison.
NAME_CUTOFF = float(os.environ.get("NAME_CUTOFF", NAME_CUTOFF_DEFAULT))
NAME_MODE = cast(MatchMode, os.environ.get("NAME_MODE", NAME_MODE_DEFAULT))
NAME_DECAY = float(os.environ.get("NAME_DECAY", NAME_DECAY_DEFAULT))
CALIBRATE = bool(os.environ.get("CALIBRATE"))
SMOKE = int(os.environ["SMOKE"]) if os.environ.get("SMOKE") else None  # first N shards only, output to smoke/
FIRM_CUTOFF = 85
GENERIC_BRAND_MFRS = 3  # a brand reported by more manufacturers than this in one product code is generic
MIN_BRAND_LEN = 5
MAX_FAMILY_CANDIDATES = 2000  # catalog / model values looked at per identifier token
FIRST_EVENT_YEAR = 2013
EPOCH_ORD = date(1970, 1, 1).toordinal()

# report index column of each identifier ("gs1" is derived from the udi)
SOURCE_COLUMNS = {
    "code": "product_code",
    "pma": "pma_pmn",
    "udi": "udi",
    "reg": "reg_no",
    "mfr": "mfr",
    "brand": "brand",
    "model": "model",
    "cat": "catalog",
    "lot": "lot",
}
KEYED_IDENTIFIERS = ("pma", "udi", "gs1", "reg", "mfr", "brand", "model", "cat", "lot")
RAW_TOKEN_INDEXES = ("lot_code_raw", "brand_code_raw", "model_code_raw", "cat_code_raw")
# firm-guarded token pools: (column, token identifier, event ids of the tokens, event ids of the product codes)
# v7: the same catalog/model tokens counted over the recall's SIBLING codes (same regulation, not its own codes)
# -> T4_xcat / T4_xmodel; the composite key is identical, only the code ids differ
GUARDED = [
    ("T1_token", "lot", "lot_ids", "code_ids"),
    ("T2_cat", "cat", "cat_ids", "code_ids"),
    ("T2_model", "model", "model_ids", "code_ids"),
    ("T2_brand", "brand", "brand_ids", "code_ids"),
    ("T4_xcat", "cat", "cat_ids", "sib_ids"),
    ("T4_xmodel", "model", "model_ids", "sib_ids"),
]
FIRM_GUARDS = (("reg", "reg_ids"), ("mfr", "mfr_ids"))  # (firm identifier, event ids of the firm)
SUB = [
    "T1_udi",
    "T1_token",
    "T3_premarket",
    "T2_catmodel",
    "T2_brand",
    "T4_xcatmodel",
    "T4_fei",
    "T4_gs1",
    "T4_name",
    "T5_code",
]
RAW = ["T1_token_raw", "T2_catmodel_raw", "T2_brand_raw"]
MIN_EVENTS_PER_ROOT_CAUSE = 100
SWEEP_CUTOFFS = np.arange(0.20, 0.96, 0.05)
SHOWN_POSITIVES = 40


class Vocab:
    """Running dictionary of the distinct values of one identifier: value -> id, across all shards."""

    def __init__(self, normalizer: Callable[[str], str] | None = None) -> None:
        """Start empty; `normalizer` is applied to every value before it gets an id."""
        self.ids: dict[str, int] = {}
        self.names: list[str] = []
        self.norm = normalizer

    def encode(self, series: pd.Series) -> np.ndarray:
        """The ids of the values of one column (new values get new ids); -1 for a missing value."""
        categorical = pd.Categorical(series)
        ids_of_categories = []
        for category in categorical.categories:
            value = self.norm(category) if self.norm else category
            value_id = self.ids.get(value)
            if value_id is None:
                value_id = len(self.names)
                self.ids[value] = value_id
                self.names.append(value)
            ids_of_categories.append(value_id)
        category_ids = np.asarray(ids_of_categories, dtype=np.int64)
        codes = categorical.codes.astype(np.int64)
        encoded = category_ids[np.where(codes >= 0, codes, 0)]
        encoded[codes < 0] = -1
        return encoded


class SortedIndex:
    """Reports sorted by key and day, to count the reports of a key inside a window of days."""

    def __init__(self, keys: np.ndarray, days: np.ndarray) -> None:
        """Sort the reports with a key (>= 0) and remember where each key starts and ends."""
        keep = keys >= 0
        keys, days = keys[keep], days[keep]
        order = np.lexsort((days, keys))
        self.keys, self.days = keys[order], days[order]
        unique_keys, starts = np.unique(self.keys, return_index=True)
        ends = np.append(starts[1:], len(self.keys))
        self.bounds = dict(zip(unique_keys.tolist(), zip(starts.tolist(), ends.tolist())))

    def count(self, key: int, lo: Day, hi: Day) -> int:
        """Number of reports with this key received on a day in [lo, hi)."""
        bounds = self.bounds.get(key)
        if bounds is None:
            return 0
        days = self.days[bounds[0] : bounds[1]]
        return int(np.searchsorted(days, hi, "left") - np.searchsorted(days, lo, "left"))


@dataclass
class ReportIndex:
    """The report index in memory: one id per identifier value, and the reports sorted for window counts."""

    vocab: dict[str, Vocab]  # identifier -> its value dictionary
    day: np.ndarray  # day of receipt of every report
    code: np.ndarray  # product code id of every report
    keys: dict[str, np.ndarray]  # identifier -> value id of every report, -1 if empty
    sorted: dict[str, SortedIndex]  # index name -> reports sorted by that key
    manufacturers_by_code: dict[int, list[int]]  # product code id -> manufacturer name ids reported with it
    brands_by_code: dict[int, list[tuple[str, int]]]  # product code id -> non-generic brands (name, brand id)
    sorted_catalogs: list[str]
    sorted_models: list[str]
    matcher: IdfFirmMatcher  # over the manufacturer names of the index

    @property
    def n_code(self) -> int:
        """Number of distinct product codes."""
        return len(self.vocab["code"].names)

    def ids(self, identifier: str, values: set[str]) -> list[int]:
        """The ids of those values that occur in the report index."""
        known = self.vocab[identifier].ids
        return [known[value] for value in values if value in known]


@dataclass
class Event:
    """One recall event: its identifiers, then their ids in the report index and the pool counts."""

    event: str  # res_event_number
    init: Day
    recall_class: str
    year: str
    firm: str
    firm_n: str  # normalised firm name
    root: str  # root causes, ';'-joined
    ks: set[str]  # K / PMA numbers
    gtins: set[str]
    gs1: set[str]  # GS1 company prefixes of the GTINs
    toks: set[str]  # identifier tokens of code_info + product_description
    lots: set[str]  # lot tokens of code_info
    feis: set[str]
    desc: str  # product descriptions, normalised and joined with " | "
    codes: set[str]  # product codes
    # resolved against the report index (resolve_keys)
    code_ids: list[int] = field(default_factory=list)
    mfr_ids: set[int] = field(default_factory=set)  # manufacturer names matched to the firm
    firm_matches: str = ""  # those names, sorted and ';'-joined
    reg_ids: list[int] = field(default_factory=list)
    cat_ids: set[int] = field(default_factory=set)
    model_ids: set[int] = field(default_factory=set)
    brand_ids: set[int] = field(default_factory=set)
    sib_codes: set[str] = field(default_factory=set)  # product codes of the same review panel (v7)
    sib_ids: list[int] = field(default_factory=list)
    udi_ids: list[int] = field(default_factory=list)
    gs1_ids: list[int] = field(default_factory=list)
    pma_ids: list[int] = field(default_factory=list)
    lot_ids: list[int] = field(default_factory=list)
    res: dict[WindowName, PoolCounts] = field(default_factory=dict)  # pool counts per window


def to_ordinal(yyyymmdd: object) -> Day | None:
    """A date written as eight digits as its ordinal day; None if it is not a date."""
    text = str(yyyymmdd)
    if len(text) != 8 or not text.isdigit():
        return None
    try:
        return date(int(text[:4]), int(text[4:6]), int(text[6:8])).toordinal()
    except ValueError:
        return None


# ------------------------------------------------------------ 1. report index
def read_shards(shards: list[str]) -> tuple[dict[str, Vocab], dict[str, np.ndarray]]:
    """Read the index shards: per identifier a value dictionary and the value id of every report with a valid day."""
    vocab = {
        "code": Vocab(),
        "pma": Vocab(),
        "udi": Vocab(),
        "gs1": Vocab(),
        "reg": Vocab(),
        "mfr": Vocab(norm_firm),
        "brand": Vocab(),
        "model": Vocab(),
        "cat": Vocab(),
        "lot": Vocab(),
    }
    columns: defaultdict[str, list[np.ndarray]] = defaultdict(list)
    for shard_file in shards:
        shard = pd.read_csv(
            shard_file, dtype=str, keep_default_na=False, usecols=["date_received", *SOURCE_COLUMNS.values()]
        )
        received = pd.to_datetime(shard["date_received"], format="%Y%m%d", errors="coerce")
        days = ((received - pd.Timestamp("1970-01-01")).dt.days + EPOCH_ORD).fillna(-1).astype(np.int64).to_numpy()
        columns["day"].append(days)
        for identifier, column in SOURCE_COLUMNS.items():
            columns[identifier].append(vocab[identifier].encode(shard[column]))
        columns["gs1"].append(vocab["gs1"].encode(shard["udi"].str[:GS1_LEN].where(shard["udi"].str.len() == 14, "")))
    arrays = {name: np.concatenate(parts) for name, parts in columns.items()}
    del columns
    valid = arrays["day"] > 0
    return vocab, {name: values[valid] for name, values in arrays.items()}


def load_report_index(shards: list[str]) -> ReportIndex:
    """Read the report index and build the sorted indexes and the lookups per product code."""
    vocab, arrays = read_shards(shards)
    day, code = arrays["day"], arrays["code"]
    print(
        f"  {len(day):,} reports; vocab " + " ".join(f"{name}={len(v.names):,}" for name, v in vocab.items()),
        flush=True,
    )
    n_code = len(vocab["code"].names)
    keys: dict[str, np.ndarray] = {}
    for identifier in KEYED_IDENTIFIERS:
        empty = vocab[identifier].ids.get("", -1)
        keys[identifier] = np.where(arrays[identifier] == empty, -1, arrays[identifier])

    def with_code(key: np.ndarray) -> np.ndarray:
        return np.where(key >= 0, key * n_code + code, -1)

    sorted_indexes = {
        "udi": SortedIndex(keys["udi"], day),
        "pma": SortedIndex(keys["pma"], day),
        "code": SortedIndex(code, day),
        "gs1_code": SortedIndex(with_code(keys["gs1"]), day),
        "reg_code": SortedIndex(with_code(keys["reg"]), day),
        "mfr_code": SortedIndex(with_code(keys["mfr"]), day),
        "lot_code_raw": SortedIndex(with_code(keys["lot"]), day),
        "brand_code_raw": SortedIndex(with_code(keys["brand"]), day),
        "model_code_raw": SortedIndex(with_code(keys["model"]), day),
        "cat_code_raw": SortedIndex(with_code(keys["cat"]), day),
    }
    manufacturers_of_code: defaultdict[int, set[int]] = defaultdict(set)
    for manufacturer_id, code_id in np.unique(np.stack([keys["mfr"], code], 1)[keys["mfr"] >= 0], axis=0):
        manufacturers_of_code[int(code_id)].add(int(manufacturer_id))
    manufacturers_by_code = {code_id: list(ids) for code_id, ids in manufacturers_of_code.items()}

    manufacturers_of_brand: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
    has_both = (keys["brand"] >= 0) & (keys["mfr"] >= 0)
    for brand_id, code_id, manufacturer_id in np.unique(
        np.stack([keys["brand"], code, keys["mfr"]], 1)[has_both], axis=0
    ):
        manufacturers_of_brand[(int(brand_id), int(code_id))].add(int(manufacturer_id))
    brands_by_code: defaultdict[int, list[tuple[str, int]]] = defaultdict(list)
    for (brand_id, code_id), manufacturer_ids in manufacturers_of_brand.items():
        brand = vocab["brand"].names[brand_id]
        if len(brand) >= MIN_BRAND_LEN and len(manufacturer_ids) <= GENERIC_BRAND_MFRS:
            brands_by_code[code_id].append((brand, brand_id))
    del manufacturers_of_brand

    index = ReportIndex(
        vocab=vocab,
        day=day,
        code=code,
        keys=keys,
        sorted=sorted_indexes,
        manufacturers_by_code=manufacturers_by_code,
        brands_by_code=brands_by_code,
        sorted_catalogs=sorted(vocab["cat"].ids),
        sorted_models=sorted(vocab["model"].ids),
        matcher=IdfFirmMatcher(vocab["mfr"].names, mode=NAME_MODE, decay=NAME_DECAY),
    )
    print("  base indexes built", flush=True)
    return index


def family_ids(tok: str, sorted_names: list[str], vocab: Vocab) -> set[int]:
    """Ids of the catalog / model values that share a prefix with an identifier token of the recall.

    The prefix must be at least 5 characters and cover 60% of the longer of the two.
    """
    found = set()
    stem = tok[:MIN_PREFIX]
    lo = bisect.bisect_left(sorted_names, stem)
    hi = bisect.bisect_left(sorted_names, stem + "\uffff")
    for name in sorted_names[lo : min(hi, lo + MAX_FAMILY_CANDIDATES)]:
        shared = 0
        for character_a, character_b in zip(tok, name):
            if character_a != character_b:
                break
            shared += 1
        if shared >= MIN_PREFIX and shared >= PREFIX_RATIO * max(len(tok), len(name)):
            found.add(vocab.ids[name])
    return found


# ------------------------------------------------------------ 2. recall events (2013+)
def load_events() -> list[Event]:
    """The recall events initiated 2013+ with the identifiers of all their product rows."""
    with (
        zipfile.ZipFile(FREEZE / "raw_bulk" / "device-recall.json.zip") as archive,
        archive.open(archive.namelist()[0]) as handle,
    ):
        recalls = json.load(io.TextIOWrapper(handle, encoding="utf-8"))["results"]
    rows_of_event: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in recalls:
        rows_of_event[row.get("res_event_number") or f"NOEVENT::{row.get('product_res_number')}"].append(row)
    with open(FREEZE / "recall_events.csv") as handle:
        labels = {row["res_event_number"]: row for row in csv.DictReader(handle)}

    events = []
    for event_number, rows in rows_of_event.items():
        label = labels.get(event_number)
        if not label or not label["event_date_initiated"]:
            continue
        if int(label["event_date_initiated"][:4]) < FIRST_EVENT_YEAR:
            continue
        init = to_ordinal(label["event_date_initiated"].replace("-", "")[:8])
        if not init:
            continue
        ks: set[str] = set()
        gtins: set[str] = set()
        toks: set[str] = set()
        lots: set[str] = set()
        feis: set[str] = set()
        descriptions = []
        for row in rows:
            for number in (row.get("k_numbers") or []) + (row.get("pma_numbers") or []):  # own fields only
                ks.add(norm_pma(number))
            text = (row.get("code_info") or "") + " " + (row.get("product_description") or "")
            gtins |= set(GTIN14.findall(text))
            toks |= id_tokens(text)
            lots |= lot_tokens(row.get("code_info"))
            fei = re.sub(r"\D", "", row.get("firm_fei_number") or "")
            if fei:
                feis.add(fei)
            descriptions.append(norm_text(row.get("product_description")))
        ks.discard("")
        events.append(
            Event(
                event=event_number,
                init=init,
                recall_class=label["classification"],
                year=label["event_date_initiated"][:4],
                firm=label["recalling_firm"],
                firm_n=norm_firm(label["recalling_firm"]),
                root=label["root_causes"],
                ks=ks,
                gtins=gtins,
                gs1={gtin[:GS1_LEN] for gtin in gtins},
                toks=toks,
                lots=lots,
                feis=feis,
                desc=" | ".join(descriptions),
                codes={norm_id(row.get("product_code")) for row in rows} - {""},
            )
        )
    return events


# ------------------------------------------------------------ 2b. NAME_CUTOFF calibration (CALIBRATE=1)
def fei_confirmed_names(events: list[Event], index: ReportIndex) -> pd.DataFrame:
    """One row per (event, manufacturer name on reports whose registration number is the recall's FEI).

    Same product code required: the firm's own reporting names incl. corporate variants and typos. Columns: event,
    recall_firm, name, n_reports, old (v4 token_set_ratio) and the score of every matcher mode.
    """
    keys, vocab = index.keys, index.vocab
    has_both = (keys["reg"] >= 0) & (keys["mfr"] >= 0)
    triples, counts = np.unique(
        np.stack([keys["reg"][has_both], index.code[has_both], keys["mfr"][has_both]], 1), axis=0, return_counts=True
    )
    names_of_site: defaultdict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for (reg_id, code_id, manufacturer_id), n_reports in zip(triples.tolist(), counts.tolist()):
        names_of_site[(reg_id, code_id)].append((manufacturer_id, n_reports))
    del triples, counts, has_both

    positives = []
    for event in events:
        code_ids = index.ids("code", event.codes)
        reg_ids = index.ids("reg", event.feis)
        seen = set()
        for code_id in code_ids:
            for reg_id in reg_ids:
                for manufacturer_id, n_reports in names_of_site.get((reg_id, code_id), ()):
                    if manufacturer_id in seen:
                        continue
                    seen.add(manufacturer_id)
                    name = vocab["mfr"].names[manufacturer_id]
                    row = {
                        "event": event.event,
                        "recall_firm": event.firm_n,
                        "name": name,
                        "n_reports": n_reports,
                        "old": fuzz.token_set_ratio(event.firm_n, name),
                    }
                    for mode in IdfFirmMatcher.MODES:
                        row[mode] = index.matcher.score_names(event.firm_n, name, mode)
                    positives.append(row)
    return pd.DataFrame(positives)


def judged_pairs(matcher: IdfFirmMatcher) -> pd.DataFrame:
    """The LLM-judged pairs with a clear device verdict, scored by every matcher mode; neg = DIFFERENT_FIRM."""
    judged = pd.read_csv(JUDGED_PAIRS, dtype=str, keep_default_na=False)
    judged = judged[judged.device_match != "UNCLEAR"].copy()
    firm_pairs = list(zip(judged.recall_firm, judged.report_mfr))
    for mode in IdfFirmMatcher.MODES:
        judged[mode] = [matcher.score_names(norm_firm(a), norm_firm(b), mode) for a, b in firm_pairs]
    judged["old"] = [fuzz.token_set_ratio(norm_firm(a), norm_firm(b)) for a, b in firm_pairs]
    judged["neg"] = judged.device_match == "DIFFERENT_FIRM"
    return judged


def evaluate_cutoff(positives: pd.DataFrame, judged: pd.DataFrame, column: str, cutoff: float) -> dict[str, Any]:
    """What a cutoff on one score keeps: of the FEI-confirmed names and of the judged pairs."""
    kept = judged[judged[column] >= cutoff]
    above = positives[column] >= cutoff
    return {
        "mode": column,
        "cutoff": cutoff,
        "fei_pos_names_recall_pct": round(100 * above.mean(), 1),
        "fei_pos_reports_recall_pct": round(100 * positives.n_reports[above].sum() / positives.n_reports.sum(), 1),
        "judged_kept": int(len(kept)),
        "judged_neg_kept": int(kept.neg.sum()),
        "judged_precision_pct": round(100 * (1 - kept.neg.mean()), 1) if len(kept) else None,
        "judged_pos_recall_pct": round(100 * (~kept.neg).sum() / (~judged.neg).sum(), 1),
    }


def calibrate(events: list[Event], index: ReportIndex, out_dir: Path) -> None:
    """Sweep the name cutoff for every matcher mode, write the calibration files and print the tables.

    Positives at scale: manufacturer names on reports whose registration number IS the recall's
    FEI, same product code. Labelled negatives/positives: the LLM-judged pairs (device_match
    DIFFERENT_FIRM vs same firm).
    """
    print("calibrating NAME_CUTOFF ...", flush=True)
    modes = list(IdfFirmMatcher.MODES)
    positives = fei_confirmed_names(events, index)
    judged = judged_pairs(index.matcher)
    out_dir.mkdir(parents=True, exist_ok=True)

    sweep = [evaluate_cutoff(positives, judged, mode, round(cutoff, 2)) for mode in modes for cutoff in SWEEP_CUTOFFS]
    reference = evaluate_cutoff(positives, judged, "old", FIRM_CUTOFF)
    reference["mode"] = "v4 token_set_ratio"
    # data-driven choice: per mode, the lowest cutoff that keeps no judged cross-firm pair; report its recall
    choice = []
    for mode in modes:
        without_negatives = [row for row in sweep if row["mode"] == mode and row["judged_neg_kept"] == 0]
        choice.append(without_negatives[0] if without_negatives else {"mode": mode, "cutoff": None})

    judged_columns = ["recall_firm", "report_mfr", "old", *modes]
    positive_columns = ["recall_firm", "name", "n_reports", "old", *modes]
    judged_negatives = judged[judged.neg][judged_columns].sort_values("max", ascending=False).round(3)
    lowest_positives = positives.sort_values("max").head(SHOWN_POSITIVES)[positive_columns].round(3)
    heaviest_low_positives = (
        positives[positives["max"] < 0.5]
        .sort_values("n_reports", ascending=False)
        .head(SHOWN_POSITIVES)[positive_columns]
        .round(3)
    )
    out = {
        "decay": NAME_DECAY,
        "n_fei_positive_names": int(len(positives)),
        "n_fei_positive_reports": int(positives.n_reports.sum()),
        "n_judged_pairs": int(len(judged)),
        "n_judged_negatives": int(judged.neg.sum()),
        "sweep": sweep,
        "reference_v4": reference,
        "lowest_cutoff_with_zero_judged_negatives": choice,
        "judged_negatives": judged_negatives.to_dict("records"),
        "fei_positives_low_max_top40": lowest_positives.to_dict("records"),
        "fei_positives_by_report_mass_below_0.5_max": heaviest_low_positives.to_dict("records"),
    }
    (out_dir / "name_cutoff_calibration.json").write_text(json.dumps(out, indent=1, default=str))
    # raw material for offline re-scoring (new modes / cutoffs without reloading the index)
    positives.to_csv(out_dir / "name_calibration_fei_positives.csv.gz", index=False)
    judged[["pair_id", "recall_firm", "report_mfr", "device_match", "neg", "old", *modes]].to_csv(
        out_dir / "name_calibration_judged.csv", index=False
    )
    with open(out_dir / "firm_token_idf.json", "w") as handle:
        json.dump({"n_names": len(index.matcher.names), "idf": index.matcher.idf}, handle)

    pd.set_option("display.width", 220)
    print(pd.DataFrame(sweep).to_string(index=False))
    print("\nreference v4:", reference)
    print("\nlowest cutoff per mode with zero judged cross-firm pairs kept:")
    print(pd.DataFrame(choice).to_string(index=False))
    print("\njudged DIFFERENT_FIRM pairs:")
    print(judged_negatives.to_string(index=False))
    print("\nFEI-anchored positives with the lowest 'max' score:")
    print(lowest_positives.to_string(index=False))
    print("\nFEI-anchored positives below 0.5 (max), largest report mass first:")
    print(heaviest_low_positives.to_string(index=False))


# ------------------------------------------------------------ 3a. per-event keys + unguarded pools
def unguarded_counts(event: Event, index: ReportIndex, lo: Day, hi: Day) -> PoolCounts:
    """Reports in [lo, hi) per sub-tier that needs no report-level firm guard, and the raw token pools."""
    n_code = index.n_code

    def count(name: str, key: int) -> int:
        return index.sorted[name].count(key, lo, hi)

    def count_with_code(name: str, ids: list[int] | set[int]) -> int:
        return sum(count(name, value * n_code + code_id) for code_id in event.code_ids for value in ids)

    return {
        "T1_udi": sum(count("udi", udi_id) for udi_id in event.udi_ids),
        "T3_premarket": sum(count("pma", pma_id) for pma_id in event.pma_ids),
        "T4_gs1": count_with_code("gs1_code", event.gs1_ids),  # v5: firm key
        "T4_fei": count_with_code("reg_code", event.reg_ids),
        "T4_name": count_with_code("mfr_code", event.mfr_ids),
        "T5_code": sum(count("code", code_id) for code_id in event.code_ids),
        "T1_token_raw": count_with_code("lot_code_raw", event.lot_ids),
        "T2_catmodel_raw": count_with_code("cat_code_raw", event.cat_ids)
        + count_with_code("model_code_raw", event.model_ids),
        "T2_brand_raw": count_with_code("brand_code_raw", event.brand_ids),
    }


def resolve_keys(events: list[Event], index: ReportIndex, panel: dict[str, str]) -> None:
    """Fill every event with the ids of its identifiers in the report index and the unguarded pool counts."""
    vocab = index.vocab
    matched_names: dict[tuple[str, int], tuple[list[int], list[str]]] = {}  # (firm, code id) -> (ids, names)
    for event in events:
        event.code_ids = index.ids("code", event.codes)
        names: set[str] = set()
        for code_id in event.code_ids:
            key = (event.firm_n, code_id)
            if key not in matched_names:
                candidates = index.manufacturers_by_code.get(code_id, [])
                hits = (
                    index.matcher.match(event.firm_n, code_id, candidates, NAME_CUTOFF)
                    if event.firm_n and candidates
                    else []
                )
                matched_names[key] = ([hit[0] for hit in hits], [hit[1] for hit in hits])
            event.mfr_ids.update(matched_names[key][0])
            names.update(matched_names[key][1])
        # full list, no cap: 03/07/08 rebuild the report-level firm guard from this column
        # (a 200-char cap here silently dropped name variants for 2,604 events - found 2026-09-06)
        event.firm_matches = ";".join(sorted(names))
        event.reg_ids = index.ids("reg", event.feis)
        for tok in event.toks:
            event.cat_ids |= family_ids(tok, index.sorted_catalogs, vocab["cat"])
            event.model_ids |= family_ids(tok, index.sorted_models, vocab["model"])
        event.brand_ids = {
            brand_id
            for code_id in event.code_ids
            for brand, brand_id in index.brands_by_code.get(code_id, ())
            if brand in event.desc
        }
        # v7: sibling product codes (same FDA review panel, not in the recall's own list) for the cross-code
        # catalog/model sub-tier; only codes that occur in the report index get an id
        event.sib_codes = sibling_codes(event.codes, panel)
        event.sib_ids = index.ids("code", event.sib_codes)
        event.udi_ids = index.ids("udi", event.gtins)
        event.gs1_ids = index.ids("gs1", event.gs1)
        event.pma_ids = index.ids("pma", event.ks)
        event.lot_ids = index.ids("lot", event.lots)
        event.res = {}
        for window, days in WINDOWS.items():
            event.res[window] = unguarded_counts(event, index, event.init - days, event.init)


def write_event_keys(events: list[Event], index: ReportIndex, out_dir: Path) -> None:
    """Write the resolved keys of every event for 03_pool_members.py.

    03 materialises report-level pairs from these: exact values as they appear in the report index, so pairs are
    plain merges.
    """
    vocab = index.vocab
    event_keys = {}
    for event in events:
        event_keys[event.event] = {
            "init": event.init,
            "class": event.recall_class,
            "year": event.year,
            "firm": event.firm,
            "codes": sorted(event.codes),
            "gtins": sorted(event.gtins),
            "ks": sorted(event.ks),
            "lots": sorted(event.lots),
            "brands": sorted(vocab["brand"].names[brand_id] for brand_id in event.brand_ids),
            "cats": sorted(vocab["cat"].names[catalog_id] for catalog_id in event.cat_ids),
            "models": sorted(vocab["model"].names[model_id] for model_id in event.model_ids),
            "feis": sorted(event.feis),
            "names": sorted(filter(None, event.firm_matches.split(";"))),
            "gs1": sorted(event.gs1),
            "sib_codes": sorted(event.sib_codes),
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / f"event_keys{OUT_SUFFIX}.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(event_keys, handle)
    print(f"  event keys -> event_keys{OUT_SUFFIX}.json.gz", flush=True)


# ------------------------------------------------------------ 3b. firm-guarded token pools
def count_guarded_pools(events: list[Event], index: ReportIndex) -> None:
    """Count the token pools in which the same report also matches the firm, per firm key (site, name).

    composite key = ((token_id * N_CODE) + code) * N_FIRM + firm_id, built per (token field, firm field)
    """
    n_code = index.n_code
    for column, token_field, token_ids, code_ids in GUARDED:
        for firm_field, firm_ids in FIRM_GUARDS:
            print(f"  guarded pass {column} x {firm_field} ...", flush=True)
            n_firm = len(index.vocab[firm_field].names)
            token_key, firm_key = index.keys[token_field], index.keys[firm_field]
            key = np.where(
                (token_key >= 0) & (firm_key >= 0), (token_key * n_code + index.code) * n_firm + firm_key, -1
            )
            guarded_index = SortedIndex(key, index.day)
            del key
            for event in events:
                for window, days in WINDOWS.items():
                    lo, hi = event.init - days, event.init
                    total = 0
                    for code_id in getattr(event, code_ids):
                        for token_id in getattr(event, token_ids):
                            base = (token_id * n_code + code_id) * n_firm
                            for firm_id in getattr(event, firm_ids):
                                total += guarded_index.count(base + firm_id, lo, hi)
                    event.res[window][f"{column}_{firm_field}"] = total
            del guarded_index


# ------------------------------------------------------------ 4. assemble
def coverage_row(event: Event) -> dict[str, Any]:
    """The line of one event in identifier_coverage_events.csv: pool sizes and best tier per window."""
    row: dict[str, Any] = {
        "res_event_number": event.event,
        "class": event.recall_class,
        "year": event.year,
        "firm": event.firm,
        "codes": ";".join(sorted(event.codes)),
        "n_gtins": len(event.gtins),
        "n_premarket_ids": len(event.ks),
        "n_lot_tokens": len(event.lots),
        "n_id_tokens": len(event.toks),
        "has_fei": int(bool(event.feis)),
        "firm_matches": event.firm_matches,
        "root_causes": event.root,
    }
    for window in WINDOWS:
        counts = event.res[window]
        # guarded = report-level conjunction of token AND firm; max over firm keys avoids double counting
        token = max(counts["T1_token_reg"], counts["T1_token_mfr"])
        catmodel = max(counts["T2_cat_reg"], counts["T2_cat_mfr"]) + max(counts["T2_model_reg"], counts["T2_model_mfr"])
        brand = max(counts["T2_brand_reg"], counts["T2_brand_mfr"])
        # v7 cross-code
        xcatmodel = max(counts["T4_xcat_reg"], counts["T4_xcat_mfr"]) + max(
            counts["T4_xmodel_reg"], counts["T4_xmodel_mfr"]
        )
        # v6 order: T1 exact product > T2 product family (catalog/model, brand) > T3 device line (premarket) > T4 firm
        if counts["T1_udi"] or token:
            best = "T1"
        elif catmodel or brand:
            best = "T2"
        elif counts["T3_premarket"]:
            best = "T3"
        elif xcatmodel or counts["T4_fei"] or counts["T4_gs1"] or counts["T4_name"]:
            best = "T4"
        elif counts["T5_code"]:
            best = "T5"
        else:
            best = "T0"
        row.update(
            {
                f"{window}_T1_udi": counts["T1_udi"],
                f"{window}_T1_token": token,
                f"{window}_T3_premarket": counts["T3_premarket"],
                f"{window}_T2_catmodel": catmodel,
                f"{window}_T2_brand": brand,
                f"{window}_T4_xcatmodel": xcatmodel,
                f"{window}_T4_gs1": counts["T4_gs1"],
                f"{window}_T4_fei": counts["T4_fei"],
                f"{window}_T4_name": counts["T4_name"],
                f"{window}_T5_code": counts["T5_code"],
                f"{window}_T1_token_raw": counts["T1_token_raw"],
                f"{window}_T2_catmodel_raw": counts["T2_catmodel_raw"],
                f"{window}_T2_brand_raw": counts["T2_brand_raw"],
                f"{window}_best_tier": best,
            }
        )
    return row


# ------------------------------------------------------------ 5. summary
def share(frame: pd.DataFrame, column: str) -> TierShares:
    """Number and share of the rows per value of a column."""
    counts = frame[column].value_counts()
    return {
        str(value): {"n": int(count), "pct": round(100 * count / len(frame), 1)}
        for value, count in sorted(counts.items())
    }


def median_pool(coverage: pd.DataFrame, column: str) -> int | None:
    """Median pool size over the events whose pool is not empty."""
    pools = coverage.loc[coverage[column] > 0, column]
    return int(pools.median()) if len(pools) else None


def reachable_pct(coverage: pd.DataFrame, column: str, tiers: list[str]) -> float:
    """Share of the events whose best tier is one of the given tiers."""
    return round(100 * coverage[column].isin(tiers).mean(), 1)


def summarise(coverage: pd.DataFrame) -> dict[str, Any]:
    """Coverage summary: shares of the best tier per window, by class, year and root cause."""
    summary: dict[str, Any] = {
        "n_events": len(coverage),
        "name_cutoff": NAME_CUTOFF,
        "name_mode": NAME_MODE,
        "name_decay": NAME_DECAY,
        "name_matcher": "idf-weighted, position-decayed soft token overlap",
        "windows_days": WINDOWS,
        "version": "v7: v6 + T4 xcatmodel (firm-guarded catalog/model on sibling product codes, same FDA review panel)",
        "events_with_gtin_pct": round(100 * (coverage["n_gtins"] > 0).mean(), 1),
        "events_with_premarket_pct": round(100 * (coverage["n_premarket_ids"] > 0).mean(), 1),
        "events_with_lot_tokens_pct": round(100 * (coverage["n_lot_tokens"] > 0).mean(), 1),
        "events_with_fei_pct": round(100 * coverage["has_fei"].mean(), 1),
    }
    for window in WINDOWS:
        best = f"{window}_best_tier"
        summary[window] = {
            "best_tier_all": share(coverage, best),
            "best_tier_by_class": {name: share(group, best) for name, group in coverage.groupby("class")},
            "best_tier_by_year": {name: share(group, best) for name, group in coverage.groupby("year")},
            "reachable_T1_pct": reachable_pct(coverage, best, ["T1"]),
            "reachable_T1_T2_pct": reachable_pct(coverage, best, ["T1", "T2"]),
            "reachable_T1_T3_pct": reachable_pct(coverage, best, ["T1", "T2", "T3"]),
            "reachable_T1_T4_pct": reachable_pct(coverage, best, ["T1", "T2", "T3", "T4"]),
            "T0_none_pct": round(100 * (coverage[best] == "T0").mean(), 1),
            "subtier_fires_pct": {
                name: round(100 * float((coverage[f"{window}_{name}"] > 0).mean()), 1) for name in SUB + RAW
            },
            "median_pool": {name: median_pool(coverage, f"{window}_{name}") for name in SUB + RAW},
        }
    by_root_cause = []
    first_root_cause = coverage.assign(rc=coverage["root_causes"].str.split(";").str[0])
    for cause, group in first_root_cause.groupby("rc"):
        if len(group) >= MIN_EVENTS_PER_ROOT_CAUSE:
            by_root_cause.append(
                {
                    "root_cause": cause,
                    "n": len(group),
                    "T1_T2_pct": reachable_pct(group, "36m_best_tier", ["T1", "T2"]),
                    "T1_T4_pct": reachable_pct(group, "36m_best_tier", ["T1", "T2", "T3", "T4"]),
                    "T0_pct": round(100 * (group["36m_best_tier"] == "T0").mean(), 1),
                }
            )
    summary["by_root_cause_36m"] = sorted(by_root_cause, key=lambda row: -row["n"])
    return summary


def main() -> None:
    """Count the identifier pools of every recall event and write the coverage table and its summary."""
    out_dir = OUT_DIR / "smoke" if SMOKE is not None else OUT_DIR
    panel = load_classification()  # v7: product code -> FDA review panel (sibling codes for the cross-code sub-tier)

    print("loading report index ...", flush=True)
    shards = sorted(glob.glob(str(IDX / "*.csv.gz")))
    if SMOKE is not None:
        shards = shards[:SMOKE]
    index = load_report_index(shards)

    print("loading recall events ...", flush=True)
    events = load_events()
    print(f"  {len(events):,} recall events 2013+", flush=True)

    if CALIBRATE:
        calibrate(events, index, out_dir)
        sys.exit(0)

    print("resolving per-event keys ...", flush=True)
    resolve_keys(events, index, panel)
    write_event_keys(events, index, out_dir)
    for name in RAW_TOKEN_INDEXES:
        del index.sorted[name]
    count_guarded_pools(events, index)

    coverage = pd.DataFrame([coverage_row(event) for event in events])
    out_dir.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(out_dir / f"identifier_coverage_events{OUT_SUFFIX}.csv", index=False)
    summary = summarise(coverage)
    (out_dir / f"identifier_coverage_summary{OUT_SUFFIX}.json").write_text(json.dumps(summary, indent=1))

    print("\n=== best tier, 36-month window, recall events 2013+ (v6) ===")
    for tier, counts in summary["36m"]["best_tier_all"].items():
        print(f"  {tier}: {counts['n']:,} ({counts['pct']}%)")
    print("fires%:", summary["36m"]["subtier_fires_pct"])
    print("median:", summary["36m"]["median_pool"])
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
