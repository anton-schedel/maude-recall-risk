"""Shared linking rules (v6 tiers; normalisers, tokenizers, recall-event loader, firm matcher, recall-id parser).

Single source of the matching definitions: 03, 05, 06-12 import them; 02 still carries an inline
copy of the normalisers/tokenizers (historical, identical) and imports the firm matcher from here.
Contents: tier map (SUBTIERS, SUB2TIER, TIER_ORDER), normalisers and tokenizers, recall-event
loader (load_recalls, build_event), pair_subtiers/best_tier, IdfFirmMatcher, prior_recalls /
first_recall_events, parse_recall_ids (Z / RES / 806 correction numbers), load_env.
"""

import csv
import functools
import io
import json
import math
import os
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping
from datetime import date
from pathlib import Path
from typing import Any, Literal, TypedDict

import pandas as pd
from rapidfuzz import fuzz, process

type Day = int  # a date as its proleptic ordinal (date.toordinal())
type Record = dict[str, Any]  # one product row of the openFDA recall file
type ReportRow = Mapping[str, Any]  # one row of the report index (columns of 01_build_report_index.py)
type Tokens = list[str]  # a normalised firm name, split at blanks
type SubTier = str  # one of SUBTIERS
type Tier = str  # one of TIER_ORDER
type MatchMode = Literal["min", "max", "jaccard", "top"]  # how the paired idf mass of two names becomes a score
type PanelMap = Mapping[str, str]  # product code -> FDA review panel ('' if none)
type NameMatch = tuple[int, str, float]  # (id of the name in the matcher, name, score)
type Form806Id = tuple[str, Day | None, str, str]  # (registration number, report day, sequence, "C" | "R" | "")

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / "data" / "freeze" / "2026-08-31"
LINK = ROOT / "data" / "linking"
SEM = LINK / "semantic"
IDX = LINK / "report_index"

NON_ALNUM = re.compile(r"[^A-Z0-9]")
LEGAL = re.compile(
    r"\b(INC|INCORPORATED|LLC|LTD|LIMITED|CORP|CORPORATION|CO|COMPANY|GMBH|AG|SA|BV|PLC|LP|SRL|SPA|PTY|KK|NV|DIV|DIVISION|OF)\b\.?"
)
SPLIT = re.compile(r"[\s,;:/\\|()\[\]{}<>\"']+")
GTIN14 = re.compile(r"(?<!\d)(\d{14})(?!\d)")
PMA_SUPP = re.compile(r"^(P\d{6})S\d+$")
WS = re.compile(r"\s+")
MIN_PREFIX, PREFIX_RATIO, GS1_LEN, MAX_TOKEN_LEN = 5, 0.6, 9, 20
MIN_BRAND_LEN = 5  # a shorter brand name is too generic to count as a match

# v5 (2026-09-06): gs1 moved T3 -> T4 (LLM judge: 0% exact product, it is a firm key)
# v6 (2026-09-14): premarket and catalog/model+brand swapped. On 30k / 7k judged pairs (two models) the
# firm-guarded catalog/model + brand match identifies the device better than the premarket number
# (device precision 98.7 vs 86.6%, same product 71 vs 50%, cross-firm 0 vs 3.1%, same problem 26 vs 16%):
# a K/PMA number clears a device LINE spanning many catalog numbers and drifts over the device's life.
#   T1 exact product (udi, token) > T2 product family (catmodel, brand) > T3 device line (premarket) > T4 firm
# v7 (2026-09-21): sub-tier `xcatmodel` in T4 = firm-guarded catalog/model match where the report's product code is
# NOT in the recall's code list but belongs to the same FDA REVIEW PANEL (medical specialty) as one of them, a
# "sibling code": OYC / OZO / OZP (insulin pumps, panel CH), FRN / MEA (Alaris pump and PCA module, panel HO).
# Data: of 19,007 manufacturer-labelled true pairs inside the window, 18.4% were blocked only by the product-code
# guard; 3,483 of those 3,501 pairs are catalog/model matches (brand-only: 18 -> brand stays code-guarded), and
# 97.8% of them share the review panel (echo-labelled cross-code pairs: 99.9%). The 21 CFR regulation number is NOT
# usable as the criterion: Class III / PMA codes carry none, and where both sides have one, true pairs share it only
# 6% of the time (PCU vs KNS: both GU, different regulations). Ranked in T4 above fei/gs1/name until the judge has
# measured its device precision (may be promoted like T2/T3 in v6).
SUBTIERS = ["udi", "token", "catmodel", "brand", "premarket", "xcatmodel", "fei", "gs1", "name", "code"]
SUB2TIER = {
    "udi": "T1",
    "token": "T1",
    "catmodel": "T2",
    "brand": "T2",
    "premarket": "T3",
    "xcatmodel": "T4",
    "fei": "T4",
    "gs1": "T4",
    "name": "T4",
    "code": "T5",
}
TIER_ORDER = ["T1", "T2", "T3", "T4", "T5", "T0"]
# Windows. FORWARD (report -> recall initiated after receipt; candidate pairs): 36 months, the early-warning horizon.
# BACK (earlier recalls of the device at receipt: exposure, known-recall lists, "first recall" definition): 60 months,
# decided 2026-09-21 on the 1.82 M reports that name an earlier recall: 36 months after initiation contains 47.7% of
# them, initiation->termination 40.7% (52% of recalls have no termination date), max(termination, 36 m) 72.1%,
# 60 months 96.4%; median arrival 38 months after initiation, p90 54. Echo attributed by the reader to UNMARKED
# reports shows no decay with the age of the earlier recall (4-8% at every age up to 60+ months).
FORWARD_WINDOW = 1095
BACK_WINDOW = 1826

# Calibrated 2026-09-06 (CALIBRATE=1 on script 02; data/linking/name_cutoff_calibration.json):
# mode "max", position decay 0.5. Highest-scoring judged cross-firm pair = 0.279 (BAXTER HEALTHCARE
# vs GE HEALTHCARE); the band 0.28-0.45 holds no judged positive and <0.1% of FEI-anchored report
# mass, so the cutoff sits in the middle of that empty band. At 0.40: 0 of 63 judged cross-firm
# pairs kept, 92.8% of judged same-firm pairs kept (v4 token_set_ratio>=85: 6 kept / 83.1%),
# 64.3% of FEI-anchored name variants matched (v4: 47.6%), 92.3% of their report mass (v4: 93.8%).
NAME_CUTOFF_DEFAULT = 0.40
NAME_MODE_DEFAULT: MatchMode = "max"
NAME_DECAY_DEFAULT = 0.5

# ---------------------------------------------------------------- recall ids in report fields (echo design E1)
# Form 3500A block H9 holds either an FDA recall number (Z-1768-2019; several may be joined "Z-1749/1816-2011",
# "Z-2718-2020, Z-2822-2020"; 2-digit years occur: Z-2112-10), an FDA recall EVENT number ("RES 88058"), or the firm's
# 21 CFR 806 correction/removal report number: registration number, report date, 3-digit sequence, C/R
# ("2032227-060322-002-C", "2954323-11/22/25-001-C", "1627487/09/12/2017/001-C", "3004753838-02/29/16-001C").
_Z_FULL = re.compile(r"\bZ\s*-?\s*(\d{4})((?:\s*/\s*\d{4})*)\s*-\s*(\d{4}|\d{2})\b", re.I)
_RES = re.compile(r"\bRES\s*-?\s*#?\s*(\d{4,7})\b", re.I)
_F806 = re.compile(
    r"(?<!\d)(\d{7,10})\s*[-/]\s*(\d{8}|\d{6}|\d{1,2}[/-]\d{1,2}[/-](?:\d{4}|\d{2})|\d{1,2}[/-]\d{1,2}[/-]?\d{2})\s*[-/]\s*(\d{3})\s*-?\s*([CR])?\b",
    re.I,
)


class RecallEvent(TypedDict):
    """Matching profile of one recall event (all its product rows together)."""

    init: Day | None  # earliest initiation date of the product rows
    firm: str  # recalling firm as written
    firm_n: str  # recalling firm, normalised
    desc: str  # code_info + product_description of all rows, normalised
    codes: set[str]  # product codes
    ks: set[str]  # K / PMA numbers (supplement suffix stripped)
    gtins: set[str]  # 14-digit GTINs found in the text
    gs1: set[str]  # GS1 company prefixes: the first 9 digits of the GTINs
    toks: set[str]  # identifier tokens of the text (catalog / model / lot / serial)
    lots: set[str]  # lot tokens of the text
    fei: str  # FEI number of the recalling firm, digits only
    names: set[str]  # report manufacturer names matched to the recalling firm (column firm_matches of 02)
    reason: str  # longest reason_for_recall
    product_description: str  # longest product_description
    code_info: str  # code_info of the rows, each cut to 300 characters, joined and cut to 600
    sib_codes: set[str]  # product codes of the same FDA review panel that are not codes of the recall


class RecallIds(TypedDict):
    """Recall identifiers found in a report field."""

    z: list[str]  # FDA recall numbers, written like openFDA product_res_number ("Z-1749-2011")
    res: list[str]  # FDA recall event numbers, written like res_event_number ("88058")
    f806: list[Form806Id]  # correction / removal report numbers of the firm


class IdfFirmMatcher:
    """Firm-name matching WITHOUT a stop-word list.

    Every token is weighted by its inverse document frequency over the manufacturer-name
    vocabulary of the report index, so words that appear in thousands of firm names
    (HEALTHCARE, MEDICAL, SYSTEMS, INTERNATIONAL ...) carry almost no weight and the
    distinctive part (BAXTER, CAREFUSION, 303) carries nearly all of it. Tokens pair
    fuzzily (rapidfuzz ratio >= TOKEN_FUZZ) so typos still match (BONSTON ~ BOSTON).

    score(A, B) = min( paired idf mass of A / idf mass of A , paired idf mass of B / idf mass of B )
                = idf mass shared / idf mass of the heavier name, in [0, 1].
    GE HEALTHCARE vs BAXTER HEALTHCARE ~ 0.15 (only the generic word pairs);
    BONSTON SCIENTIFIC vs BOSTON SCIENTIFIC ~ 1.0. The cutoff is chosen from data
    (judged pairs + FEI-anchored names), not by hand.
    """

    TOKEN_FUZZ = 80
    MODES = ("min", "max", "jaccard", "top")  # aggregation of the paired idf mass; chosen by calibration

    def __init__(self, names: Iterable[str], mode: MatchMode = "max", decay: float = 0.5) -> None:
        """Weigh every token by its rarity over the given vocabulary of normalised firm names."""
        self.names = list(names)
        self.toks: list[Tokens] = [name.split() for name in self.names]
        name_count = len(self.names)
        names_with_token = Counter(token for tokens in self.toks for token in set(tokens))
        # plain idf = log(N/df): a token in every name weighs ~0, a unique token weighs log N
        self.idf = {token: math.log((name_count + 1) / (count + 1)) for token, count in names_with_token.items()}
        self.default_idf = math.log(name_count + 1)
        self.mode: MatchMode = mode
        # position decay: token i of a name weighs idf * decay**i. Firm identity leads a name
        # (BAXTER HEALTHCARE, CAREFUSION 303, PHILIPS NORTH AMERICA); division / site / legal
        # tokens trail it. Rarity alone cannot tell "303" or "NORTH AMERICA" (harmless if
        # unshared) from "BAXTER" or "GE" (fatal if unshared) - position can. Calibration
        # 2026-09-06: decay 1.0 (none) max-neg 0.52 / judged-pos recall 85.8%; decay 0.5:
        # max-neg 0.28 / 92.8%, FEI-anchored name recall 47.6% (v4) -> 64.9%.
        self.decay = decay
        # candidate set key -> (its tokens, token -> ids of the candidate names that contain it)
        self._code_cache: dict[object, tuple[list[str], dict[str, set[int]]]] = {}

    def w(self, token: str) -> float:
        """Weight of a token: its idf, or the idf of a token seen in no name."""
        return self.idf.get(token, self.default_idf)

    def masses(self, a_toks: Tokens, b_toks: Tokens) -> tuple[float, float, float, float, float]:
        """Idf mass of two names and of the tokens they share; tokens pair fuzzily, each at most once.

        -> (paired mass on A's weights, paired mass on B's weights, mass of A, mass of B,
        idf of the most distinctive paired token)
        """
        decay = self.decay
        used_b: set[int] = set()
        paired_a, paired_b, top = 0.0, 0.0, 0.0
        for position_a, token_a in enumerate(a_toks):
            best_ratio, best_position_b = 0, None
            for position_b, token_b in enumerate(b_toks):
                if position_b in used_b:
                    continue
                ratio = 100 if token_a == token_b else fuzz.ratio(token_a, token_b)
                if ratio >= self.TOKEN_FUZZ and ratio > best_ratio:
                    best_ratio, best_position_b = ratio, position_b
            if best_position_b is not None:
                used_b.add(best_position_b)
                # a fuzzily paired token counts with the LOWER idf of the two: a rare typo of a
                # generic word (MEDICA ~ MEDICAL) must not be credited as a distinctive match
                weight = min(self.w(token_a), self.w(b_toks[best_position_b]))
                paired_a += weight * decay**position_a
                paired_b += weight * decay**best_position_b
                top = max(top, weight)
        mass_a = sum(self.w(token) * decay**position for position, token in enumerate(a_toks))
        mass_b = sum(self.w(token) * decay**position for position, token in enumerate(b_toks))
        return paired_a, paired_b, mass_a, mass_b, top

    def score(self, a_toks: Tokens, b_toks: Tokens, mode: MatchMode | None = None) -> float:
        """Similarity of two tokenised names in [0, 1], aggregated by `mode` (default: the matcher's mode)."""
        if not a_toks or not b_toks:
            return 0.0
        paired_a, paired_b, mass_a, mass_b, top = self.masses(a_toks, b_toks)
        if mass_a <= 0 or mass_b <= 0:
            return 0.0
        mode = mode or self.mode
        explained_a, explained_b = paired_a / mass_a, paired_b / mass_b  # share of A / of B the shared tokens explain
        if mode == "min":  # both names must be mostly explained
            return min(explained_a, explained_b)
        if mode == "max":  # one name contained in the other (parent prefix, site suffix)
            return min(1.0, max(explained_a, explained_b))
        if mode == "top":  # rarity of the most distinctive shared token (0 = in every name, 1 = unique)
            return top / self.default_idf
        return (paired_a + paired_b) / 2 / (mass_a + mass_b - (paired_a + paired_b) / 2)  # weighted Jaccard

    def score_names(self, a: str, b: str, mode: MatchMode | None = None) -> float:
        """Similarity of two normalised names."""
        return self.score(a.split(), b.split(), mode)

    def _code_tokens(self, key: object, cand_ids: Iterable[int]) -> tuple[list[str], dict[str, set[int]]]:
        """Tokens of a candidate set and, per token, the candidate names that contain it (cached by key)."""
        if key not in self._code_cache:
            names_with_token: defaultdict[str, set[int]] = defaultdict(set)
            for name_id in cand_ids:
                for token in set(self.toks[name_id]):
                    names_with_token[token].add(name_id)
            self._code_cache[key] = (list(names_with_token), names_with_token)
        return self._code_cache[key]

    def match(self, firm_n: str, key: object, cand_ids: Collection[int], cutoff: float) -> list[NameMatch]:
        """Candidate names that score at least `cutoff` against a firm name, best first.

        -> [(name_id, name, score)] for candidate names (ids into self.names) scoring >= cutoff.
        key = cache key for the candidate set (e.g. the product-code id).
        """
        firm_tokens = firm_n.split()
        if not firm_tokens or not cand_ids:
            return []
        candidate_tokens, names_with_token = self._code_tokens(key, cand_ids)
        candidates: set[int] = set()
        for firm_token in firm_tokens:
            for token, _, _ in process.extract(
                firm_token, candidate_tokens, scorer=fuzz.ratio, score_cutoff=self.TOKEN_FUZZ, limit=None
            ):
                candidates |= names_with_token[token]
        matches: list[NameMatch] = []
        for name_id in candidates:
            score = self.score(firm_tokens, self.toks[name_id])
            if score >= cutoff:
                matches.append((name_id, self.names[name_id], round(score, 3)))
        return sorted(matches, key=lambda match: -match[2])


@functools.cache
def load_classification() -> dict[str, str]:
    """Product code -> FDA review panel; read once, {} if the file is missing.

    Medical specialty of openFDA device/classification, fetched 2026-09-21 into
    data/linking/product_code_classification.csv. Codes without a panel map to ''.
    """
    path = LINK / "product_code_classification.csv"
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as handle:
        return {row["product_code"]: row.get("review_panel", "") for row in csv.DictReader(handle)}


def sibling_codes(codes: Iterable[str], panel: PanelMap | None = None) -> set[str]:
    """Product codes in the same FDA review panel as one of `codes`, excluding `codes` themselves (v7 xcatmodel)."""
    panel = load_classification() if panel is None else panel
    panels = {panel.get(code, "") for code in codes} - {""}
    if not panels:
        return set()
    return {code for code, code_panel in panel.items() if code_panel in panels} - set(codes)


def norm_id(text: str | None) -> str:
    """Upper case, letters and digits only."""
    return NON_ALNUM.sub("", (text or "").upper())


def norm_pma(text: str | None) -> str:
    """A K / PMA number as an identifier; the supplement suffix of a PMA number (S001) is dropped."""
    number = norm_id(text)
    supplement = PMA_SUPP.match(number)
    return supplement.group(1) if supplement else number


def norm_text(text: str | None) -> str:
    """Upper case with single blanks."""
    return WS.sub(" ", (text or "").upper().strip())


def norm_firm(name: str | None) -> str:
    """A firm name in upper case without punctuation and legal forms (INC, LLC, GMBH ...)."""
    name = (name or "").upper().replace("&", " AND ")
    name = re.sub(r"[^A-Z0-9 ]", " ", name)
    return WS.sub(" ", LEGAL.sub(" ", name)).strip()


def id_tokens(*texts: str | None) -> set[str]:
    """Identifier tokens of free text: 5-20 characters, with a digit, not all digits and no 14-digit run (GTIN)."""
    tokens = set()
    for text in texts:
        for raw in SPLIT.split((text or "").upper()):
            token = NON_ALNUM.sub("", raw)
            if (
                MIN_PREFIX <= len(token) <= MAX_TOKEN_LEN
                and any(character.isdigit() for character in token)
                and not token.isdigit()
                and not re.search(r"\d{14}", token)
            ):
                tokens.add(token)
    return tokens


def lot_tokens(code_info: str | None) -> set[str]:
    """Lot tokens of a recall's code_info: 5-20 characters, with a digit, no 14-digit run and not a date (YYYYMMDD)."""
    tokens = set()
    for raw in SPLIT.split((code_info or "").upper()):
        token = NON_ALNUM.sub("", raw)
        if (
            MIN_PREFIX <= len(token) <= MAX_TOKEN_LEN
            and any(character.isdigit() for character in token)
            and not re.search(r"\d{14}", token)
            and not re.fullmatch(r"(19|20)\d{6}", token)
        ):
            tokens.add(token)
    return tokens


def to_ord(value: object) -> Day | None:
    """A date written as YYYYMMDD or YYYY-MM-DD as its ordinal day; None if it is not a date."""
    digits = str(value or "").replace("-", "")[:8]
    try:
        return date(int(digits[:4]), int(digits[4:6]), int(digits[6:8])).toordinal() if len(digits) == 8 else None
    except ValueError:
        return None


def lcp_ok(a: str, b: str) -> bool:
    """Whether two identifiers share a prefix of at least 5 characters that covers 60% of the longer one."""
    shared = 0
    for character_a, character_b in zip(a, b):
        if character_a != character_b:
            break
        shared += 1
    return shared >= MIN_PREFIX and shared >= PREFIX_RATIO * max(len(a), len(b))


def load_recalls() -> tuple[defaultdict[str | None, list[Record]], dict[str | None, str | None]]:
    """The frozen recall file, grouped by event.

    -> (by_event: res_event_number -> [product rows], res2ev: product_res_number -> res_event_number)
    """
    with (
        zipfile.ZipFile(FREEZE / "raw_bulk" / "device-recall.json.zip") as archive,
        archive.open(archive.namelist()[0]) as handle,
    ):
        recalls = json.load(io.TextIOWrapper(handle, encoding="utf-8"))["results"]
    by_event: defaultdict[str | None, list[Record]] = defaultdict(list)
    event_of_product: dict[str | None, str | None] = {}
    for record in recalls:
        by_event[record.get("res_event_number")].append(record)
        event_of_product[record.get("product_res_number")] = record.get("res_event_number")
    return by_event, event_of_product


def build_event(rs: list[Record], firm_matches: str = "") -> RecallEvent:
    """Recall-event matching profile (same fields as 03_pool_members.py).

    rs = the product rows of the event; firm_matches = ';'-joined report manufacturer names of the event (02).
    """
    first = rs[0]
    text = " ".join((row.get("code_info") or "") + " " + (row.get("product_description") or "") for row in rs)
    gtins = set(GTIN14.findall(text))
    codes = {norm_id(row.get("product_code")) for row in rs} - {""}
    premarket_numbers = {
        norm_pma(number) for row in rs for number in (row.get("k_numbers") or []) + (row.get("pma_numbers") or [])
    }
    return {
        "init": to_ord(min((row.get("event_date_initiated") or "9") for row in rs)),
        "firm": first.get("recalling_firm", ""),
        "firm_n": norm_firm(first.get("recalling_firm")),
        "desc": norm_text(text),
        "codes": codes,
        "ks": premarket_numbers - {""},
        "gtins": gtins,
        "gs1": {gtin[:GS1_LEN] for gtin in gtins},
        "toks": id_tokens(text),
        "lots": lot_tokens(text),
        "fei": re.sub(r"\D", "", first.get("firm_fei_number") or ""),
        "names": set(filter(None, (firm_matches or "").split(";"))),
        "reason": max((row.get("reason_for_recall") or "" for row in rs), key=len),
        "product_description": max((row.get("product_description") or "" for row in rs), key=len),
        "code_info": " | ".join(sorted({(row.get("code_info") or "")[:300] for row in rs}))[:600],
        "sib_codes": sibling_codes(codes, load_classification()),
    }


def _matches_identifier_token(event: Mapping[str, Any], report: ReportRow) -> bool:
    """Whether the catalog or the model number of the report shares a prefix with an identifier token of the recall."""
    for value in (report.get("catalog", ""), report.get("model", "")):
        if value and any(lcp_ok(token, value) for token in event["toks"]):
            return True
    return False


def pair_subtiers(e: Mapping[str, Any], r: ReportRow) -> set[SubTier]:
    """All sub-tiers a single report row (index columns) satisfies for event e (no window check)."""
    subtiers: set[SubTier] = set()
    code = r.get("product_code", "")
    same_site = bool(e["fei"] and r.get("reg_no") == e["fei"])
    same_firm = same_site or norm_firm(r.get("mfr")) in e["names"]
    if r.get("udi") and r["udi"] in e["gtins"]:
        subtiers.add("udi")
    if r.get("pma_pmn") and norm_pma(r["pma_pmn"]) in e["ks"]:
        subtiers.add("premarket")
    in_sibling_code = code and code not in e["codes"] and code in e.get("sib_codes", ())  # v7
    if in_sibling_code and same_firm and _matches_identifier_token(e, r):
        subtiers.add("xcatmodel")
    if code and code in e["codes"]:
        subtiers.add("code")
        if same_firm and r.get("lot") and r["lot"] in e["lots"]:
            subtiers.add("token")
        if len(r.get("udi", "")) == 14 and r["udi"][:GS1_LEN] in e["gs1"]:
            subtiers.add("gs1")
        if same_site:
            subtiers.add("fei")
        if norm_firm(r.get("mfr")) in e["names"]:
            subtiers.add("name")
        if same_firm and len(r.get("brand", "")) >= MIN_BRAND_LEN and r["brand"] in e["desc"]:
            subtiers.add("brand")
        if same_firm and _matches_identifier_token(e, r):
            subtiers.add("catmodel")
    return subtiers


def best_tier(subs: Iterable[SubTier]) -> Tier:
    """The most specific tier among the given sub-tiers, T0 if there is none."""
    tiers = [SUB2TIER[subtier] for subtier in subs]
    return next((tier for tier in TIER_ORDER if tier in tiers), "T0")


def prior_recalls(keys: Mapping[str, Mapping[str, Any]], window: int = BACK_WINDOW) -> pd.DataFrame:
    """Earlier recalls of the same firm and product code.

    Earlier recalls of the same firm (FEI or matched name) AND product code within `window`
    days before initiation (default BACK_WINDOW = 60 months, v7). keys = event_keys.json.gz content.
    -> DataFrame [ev, init, ev_p, init_p] (one row per (event, prior) pair)
    """
    firm_codes = pd.DataFrame(
        [
            (event, code, firm)
            for event, event_keys in keys.items()
            for code in event_keys["codes"]
            for firm in (set(event_keys["feis"]) | set(event_keys["names"]))
        ],
        columns=["ev", "code", "firm"],
    )
    firm_codes["init"] = firm_codes.ev.map(lambda event: keys[event]["init"])  # pyright: ignore[reportArgumentType]
    pairs = firm_codes.merge(firm_codes, on=["code", "firm"], suffixes=("", "_p"))
    pairs = pairs[(pairs.ev_p != pairs.ev) & (pairs.init_p < pairs.init) & (pairs.init_p >= pairs.init - window)]
    return pairs[["ev", "init", "ev_p", "init_p"]].drop_duplicates()


def first_recall_events(keys: Mapping[str, Mapping[str, Any]], window: int = BACK_WINDOW) -> set[str]:
    """Events without an earlier recall: the clean early-warning benchmark (no echo).

    Events with NO earlier recall of the same firm and product code within `window` days (default 60 months, v7)
    before initiation. -> set of res_event_numbers
    """
    return set(keys) - set(prior_recalls(keys, window).ev)


def _f806_date(text: str) -> Day | None:
    """'060322' | '07262012' | '11/22/25' | '09/12/2017' | '07-23-2024' -> ordinal day or None (MM DD YY[YY])."""
    digits = re.findall(r"\d+", text)
    if len(digits) == 1 and len(digits[0]) in (6, 8):
        month, day, year = digits[0][:2], digits[0][2:4], digits[0][4:]
    elif len(digits) == 3:
        month, day, year = digits
    else:
        return None
    try:
        full_year = int(year) + (2000 if len(year) == 2 else 0)
        return date(full_year, int(month), int(day)).toordinal()
    except ValueError:
        return None


def parse_recall_ids(text: str | None) -> RecallIds:
    """Recall numbers, recall event numbers and 806 report numbers found in a report field.

    -> {'z': ['Z-1749-2011', 'Z-1816-2011', ...], 'res': ['88058', ...],
        'f806': [(reg_no, day_ordinal|None, seq, type)]}
    Normalised so that 'z' values equal openFDA product_res_number and 'res' values equal res_event_number.
    """
    found: RecallIds = {"z": [], "res": [], "f806": []}
    if not text:
        return found
    for match in _Z_FULL.finditer(text):
        numbers = [match.group(1)] + re.findall(r"\d{4}", match.group(2))
        year = match.group(3)
        year = ("20" + year) if len(year) == 2 else year
        for number in numbers:
            recall_number = f"Z-{number}-{year}"
            if recall_number not in found["z"]:
                found["z"].append(recall_number)
    for match in _RES.finditer(text):
        if match.group(1) not in found["res"]:
            found["res"].append(match.group(1))
    for match in _F806.finditer(text):
        found["f806"].append(
            (match.group(1), _f806_date(match.group(2)), match.group(3), (match.group(4) or "").upper())
        )
    return found


def load_env(path: str | os.PathLike[str] | None = None) -> None:
    """Read KEY=VALUE lines of the project .env into os.environ (no dotenv dependency)."""
    env_file = Path(path) if path else ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                name, value = line.split("=", 1)
                os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))
