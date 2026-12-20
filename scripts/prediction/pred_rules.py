"""Shared definitions of the prediction study (design: docs/prediction-design-2026-10-14.md).

Conventions used by every script of the study:
  - A day is a date ordinal (`date.toordinal`), named `day` as in the linking tables (type `Day`).
  - A month is the index year * 12 + month - 1, named `mi` (type `MonthIndex`).
  - Rule D (spec S3) decides when each piece of a report becomes visible in the replay. `Mode` "D" is that rule;
    its bounds are "A" (the whole report is visible at receipt) and "B" (the whole report is visible at its last
    follow-up).
  - A firm key is "F:<registration number>" for a manufacturer name anchored on a registration site and
    "N:<normalised name>" for a name that stays its own key (spec S2).
"""

import contextlib
import json
import os
import re
import sys
from collections.abc import Collection, Iterable, Mapping
from datetime import date
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "linking"))
from rules import IdfFirmMatcher, norm_firm  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------------------------------------------------

type Day = int  # date ordinal
type MonthIndex = int  # year * 12 + month - 1
type Mode = Literal["D", "A", "B"]  # visibility rule D and its two bounds
type Record = dict[str, Any]  # one MAUDE report as stored in the frozen bulk files
type TextKind = Literal["desc", "mfr"]  # event description / manufacturer narrative
type PublicDaySource = Literal["report_date", "center_classification_date", "event_date_posted", "init_plus_median_lag"]


# ---------------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / "data" / "freeze" / "2026-08-31"
CAND = ROOT / "data" / "linking" / "candidates"
PRED = ROOT / "data" / "prediction"
FEAT_CACHE_DIR = PRED / "exploratory" / "feat_cache"  # one table per feature family (52_feat_cache.py)
BENCH_DIR = PRED / "exploratory" / "bench"  # scores, lists and owner tables of the recall list
EXTERNAL_DIR = ROOT / "data" / "external"  # downloads that are not part of the freeze
NAME_CUTOFF_CALIBRATION = ROOT / "data" / "linking" / "name_cutoff_calibration.json"

# values of `text_type_code` in the `mdr_text` entries of a report
DESC = "Description of Event or Problem"
MFR = "Additional Manufacturer Narrative"
MDY = re.compile(r"(\d{2})/(\d{2})/(\d{4})")

END_DAY: Day = date(2026, 6, 30).toordinal()  # last complete report quarter; outcomes censored after
VAL_START_MI: MonthIndex = 2018 * 12  # validation years: 2018-01 .. 2020-12
VAL_END_MI: MonthIndex = 2020 * 12 + 11
TEST_START_MI: MonthIndex = 2021 * 12  # test years start 2021-01 (spec S6)

MEDIAN_PUBLIC_LAG = 51  # days, enforcement report_date - initiation, median over 13,879 events (spec S3)

SITE_KEY_PREFIX = "F:"  # key anchored on a registration number
NAME_KEY_PREFIX = "N:"  # key of a name without such an anchor


# ---------------------------------------------------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------------------------------------------------


class ReportDays(TypedDict):
    """The days that decide when a report counts."""

    receipt: Day | None  # day the FDA received the report; None if the date is missing or invalid
    last: Day | None  # day of the last follow-up; the receipt day if the report has none
    codes_day: Day | None  # day from which the problem codes count


class TextVersion(TypedDict):
    """One text entry of a report with the day it became visible."""

    kind: TextKind
    seq: int  # position among the entries of the same kind, ordered by mdr_text_key
    day: Day | None
    text: str


class _KeyGroups:
    """Groups of keys that belong together (union-find). The smallest key of a group represents it."""

    def __init__(self, keys: Iterable[str]) -> None:
        self._parent = {key: key for key in keys}

    def find(self, key: str) -> str:
        """Representative of the group of `key`."""
        parent = self._parent
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(self, keys: Iterable[str]) -> None:
        """Merge the groups of `keys`. Keys outside the universe are ignored."""
        representatives = [self.find(key) for key in keys if key in self._parent]
        if len(representatives) > 1:
            smallest = min(representatives)
            for key in representatives:
                self._parent[key] = smallest


# ---------------------------------------------------------------------------------------------------------------------
# Days and months
# ---------------------------------------------------------------------------------------------------------------------


def ymd_to_day(value: object) -> Day | None:
    """Day of a date written YYYYMMDD or YYYY-MM-DD; None if the value is missing or no valid date."""
    digits = str(value or "").replace("-", "")[:8]
    if len(digits) != 8 or not digits.isdigit():
        return None
    try:
        return date(int(digits[:4]), int(digits[4:6]), int(digits[6:8])).toordinal()
    except ValueError:
        return None


def mdy_dates(value: object) -> list[Day]:
    """All valid MM/DD/YYYY dates found in a text, as sorted days."""
    days = []
    for month, day_of_month, year in MDY.findall(str(value or "")):
        with contextlib.suppress(ValueError):  # skip dates that do not exist, such as 02/31
            days.append(date(int(year), int(month), int(day_of_month)).toordinal())
    return sorted(days)


def day_to_mi(day: Day) -> MonthIndex:
    """Month index of a day."""
    as_date = date.fromordinal(int(day))
    return as_date.year * 12 + as_date.month - 1


def mi_to_day(mi: MonthIndex) -> Day:
    """First day of a month index."""
    return date(int(mi) // 12, int(mi) % 12 + 1, 1).toordinal()


def assert_not_test(mi_max: MonthIndex) -> None:
    """Refuse to touch the test years unless the environment variable TEST_REPLAY is set to 1."""
    if mi_max >= TEST_START_MI and os.environ.get("TEST_REPLAY") != "1":
        raise RuntimeError(
            "months >= 2021-01 are the test years (spec S6): set TEST_REPLAY=1 only for the single test run"
        )


# ---------------------------------------------------------------------------------------------------------------------
# Rule D: when a report and its texts become visible
# ---------------------------------------------------------------------------------------------------------------------


def _receipt_and_followup_days(record: Record) -> tuple[Day | None, list[Day]]:
    """Receipt day of a report and the sorted days of its follow-ups (follow-ups dated before receipt are dropped)."""
    receipt = ymd_to_day(record.get("date_received"))
    followups = mdy_dates(record.get("suppl_dates_fda_received"))
    followups = [day for day in followups if receipt is None or day >= receipt]
    return receipt, followups


def report_days(record: Record, mode: Mode = "D") -> ReportDays:
    """Receipt day, last follow-up day and the day the problem codes of a report count.

    The problem codes are taken from the latest version of the report, so under rule D (and bound B) they count from
    the last follow-up; under bound A, or without a follow-up, from receipt.
    """
    receipt, followups = _receipt_and_followup_days(record)
    last = followups[-1] if followups else receipt
    codes_day = receipt if mode == "A" or not followups else last
    return {"receipt": receipt, "last": last, "codes_day": codes_day}


def version_texts(record: Record, mode: Mode = "D") -> list[TextVersion]:
    """Rule D: each text entry with the day it became visible. Entries ordered by mdr_text_key."""
    receipt, followups = _receipt_and_followup_days(record)
    last = followups[-1] if followups else receipt
    versions: list[TextVersion] = []
    kinds: tuple[tuple[TextKind, str], ...] = (("desc", DESC), ("mfr", MFR))
    for kind, type_code in kinds:
        entries = sorted(
            (
                entry
                for entry in (record.get("mdr_text") or [])
                if entry.get("text_type_code") == type_code and (entry.get("text") or "").strip()
            ),
            key=lambda entry: int(entry.get("mdr_text_key") or 0),
        )
        for seq, entry in enumerate(entries):
            if mode == "A" or not followups:
                day = receipt
            elif mode == "B":
                day = last
            elif kind == "desc":
                # the first description came with the report; a later one is dated by its own follow-up when the
                # entries and follow-ups line up one to one, otherwise by the last follow-up
                if seq == 0:
                    day = receipt
                elif len(entries) == len(followups) + 1:
                    day = followups[seq - 1]
                else:
                    day = last
            else:
                day = last
            versions.append({"kind": kind, "seq": seq, "day": day, "text": entry["text"].strip()})
    return versions


# ---------------------------------------------------------------------------------------------------------------------
# Firm keys: manufacturer name -> registration site -> company (spec S2)
# ---------------------------------------------------------------------------------------------------------------------


def firm_key_table(reports: pd.DataFrame, min_share: float = 0.5, min_reports: int = 3) -> pd.DataFrame:
    """Manufacturer name -> firm key, anchored on the name's majority registration number (spec S2).

    A name is anchored on the registration number (report_number prefix) that carries the majority of its
    MANUFACTURER reports; otherwise it stays its own key. No hand lists.

    Args:
        reports: columns mfr_n, reg_no, source and optionally a count column n (default 1 per row).
        min_share: smallest share of the name's manufacturer reports the registration number must carry.
        min_reports: smallest number of such reports.

    Returns:
        One row per non-empty name: mfr_n, firm_key ("F:<reg_no>" if anchored, else "N:<mfr_n>").
    """
    names = pd.DataFrame({"mfr_n": reports.mfr_n[reports.mfr_n != ""].unique()})
    mfr_reports = reports[
        (reports.source == "Manufacturer report") & (reports.reg_no.str.fullmatch(r"\d+")) & (reports.mfr_n != "")
    ]
    mfr_reports = mfr_reports.assign(n=mfr_reports["n"] if "n" in mfr_reports.columns else 1)
    pair_counts = mfr_reports.groupby(["mfr_n", "reg_no"]).n.sum().reset_index()
    name_total = pair_counts.groupby("mfr_n").n.transform("sum")
    anchors = (
        pair_counts[(pair_counts.n >= min_reports) & (pair_counts.n / name_total >= min_share)]
        .sort_values("n", ascending=False)
        .drop_duplicates("mfr_n")
    )
    names = names.merge(anchors[["mfr_n", "reg_no"]], on="mfr_n", how="left")
    names["firm_key"] = [
        SITE_KEY_PREFIX + reg_no if isinstance(reg_no, str) else NAME_KEY_PREFIX + name
        for name, reg_no in zip(names.mfr_n, names.reg_no)
    ]
    return names[["mfr_n", "firm_key"]]


def calibrated_cutoff(mode: str = "min") -> float:
    """Lowest firm-name cutoff with zero judged negatives for `mode` (data/linking/name_cutoff_calibration.json)."""
    calibration = json.loads(NAME_CUTOFF_CALIBRATION.read_text())
    return next(row["cutoff"] for row in calibration["lowest_cutoff_with_zero_judged_negatives"] if row["mode"] == mode)


def attach_name_keys(
    box_names: pd.DataFrame, matcher: IdfFirmMatcher, cutoff: float, eligible: Collection[str]
) -> dict[str, str]:
    """Attach unanchored names to the anchored firm key they match best within the same product code (spec S2).

    Only names without evidence of their own are attached (`eligible`: fewer manufacturer reports than the anchoring
    rule needs). The matcher should score in mode "min" (both names mostly explained), so a generic anchored name such
    as HEALTHCARE cannot absorb other firms; names whose evidence is split over registration numbers are never
    attached.

    Args:
        box_names: columns product_code, mfr_n, firm_key.
        matcher: firm-name matcher built over the names of `box_names`.
        cutoff: smallest score that counts as a match.
        eligible: the names that may be attached.

    Returns:
        {mfr_n: firm_key} for the names to re-key.
    """
    name_id = {name: i for i, name in enumerate(matcher.names)}
    best: dict[str, tuple[str, float]] = {}  # name -> (anchored firm key, score) of its best match over all codes
    for code, code_rows in box_names.groupby("product_code"):
        anchored = code_rows[code_rows.firm_key.str.startswith(SITE_KEY_PREFIX)]
        if anchored.empty:
            continue
        anchored_ids = [name_id[name] for name in anchored.mfr_n.unique() if name in name_id]
        key_of = dict(zip(anchored.mfr_n, anchored.firm_key))
        is_candidate = code_rows.firm_key.str.startswith(NAME_KEY_PREFIX) & code_rows.mfr_n.isin(eligible)
        for name in code_rows.mfr_n[is_candidate].unique():
            matches = matcher.match(name, ("anchored", code), anchored_ids, cutoff)
            if not matches:
                continue
            _, anchored_name, score = matches[0]  # matches are sorted, best first
            if score > best.get(name, ("", -1.0))[1]:
                best[name] = (key_of[anchored_name], score)
    return {name: firm_key for name, (firm_key, _) in best.items()}


def _join_equal_registration_numbers(groups: _KeyGroups, site_keys: Iterable[str]) -> None:
    """Link (0): registration numbers equal up to leading zeros are one site."""
    same_site: dict[str, list[str]] = {}
    for key in site_keys:
        if key.startswith(SITE_KEY_PREFIX):
            same_site.setdefault(key.removeprefix(SITE_KEY_PREFIX).lstrip("0"), []).append(key)
    for keys in same_site.values():
        groups.union(keys)


def _join_names_with_their_sites(
    groups: _KeyGroups,
    name_reg: pd.DataFrame,
    firm_keys: pd.DataFrame,
    min_reports: int,
    min_share: float,
    min_site_share: float,
    site_matcher: IdfFirmMatcher | None,
    site_cutoff: float,
) -> None:
    """Link (1): a manufacturer name joins the sites it files under, plus its own key if that is a name key."""
    if not len(name_reg):
        return
    name_total = name_reg.groupby("mfr_n").n.transform("sum")
    site_total = name_reg.groupby("reg_no").n.transform("sum")
    joining = name_reg[
        (name_reg.n >= min_reports)
        & (name_reg.n / name_total >= min_share)
        & (name_reg.n / site_total >= min_site_share)
    ]
    if site_matcher is not None:
        # a site files reports on partners' devices under the partner's name; such a name joins nothing: it must be
        # the site's main name (most manufacturer reports) or resemble it at the calibrated cutoff
        main_name = name_reg.sort_values("n", ascending=False).drop_duplicates("reg_no").set_index("reg_no").mfr_n
        joining = joining[
            [
                name == main_name[reg_no] or site_matcher.score_names(name, main_name[reg_no]) >= site_cutoff
                for name, reg_no in zip(joining.mfr_n, joining.reg_no)
            ]
        ]
    own_key = dict(zip(firm_keys.mfr_n, firm_keys.firm_key))
    for name, reg_nos in joining.groupby("mfr_n").reg_no:
        keys = [SITE_KEY_PREFIX + str(reg_no) for reg_no in reg_nos]
        if own_key.get(name, "").startswith(NAME_KEY_PREFIX):  # an anchored own key joins only through its own row
            keys.append(own_key[name])
        groups.union(keys)


def _join_sites_of_recalling_firms(groups: _KeyGroups, recalls: pd.DataFrame) -> None:
    """Link (2): a recalling firm with several FEIs joins those sites, each site only via its main recalling name."""

    def site_number(value: object) -> str:
        return str(value or "").strip().lstrip("0")

    # a site whose recalls carry several firm names changed owner (takeover, sold product line); it joins only via its
    # main recalling name (most recall records), so it cannot chain two companies' histories together
    names_of_site: dict[str, dict[str, int]] = {}  # site key -> {normalised recalling firm: recall records}
    for firm, fei in zip(recalls.firm, recalls.fei):
        if site_number(fei):
            counts = names_of_site.setdefault(SITE_KEY_PREFIX + site_number(fei), {})
            counts[norm_firm(firm)] = counts.get(norm_firm(firm), 0) + 1
    sites_of_firm: dict[str, set[str]] = {}  # main recalling name -> its sites
    for site, counts in names_of_site.items():
        main_name = max(sorted(counts), key=lambda name: counts[name])
        sites_of_firm.setdefault(main_name, set()).add(site)
    for sites in sites_of_firm.values():
        groups.union(sorted(sites))


def company_keys(
    name_reg: pd.DataFrame,
    firm_keys: pd.DataFrame,
    recalls: pd.DataFrame,
    site_keys: Collection[str],
    min_reports: int = 3,
    min_share: float = 0.1,
    min_site_share: float = 0.1,
    site_matcher: IdfFirmMatcher | None = None,
    site_cutoff: float = 0.3,
) -> dict[str, str]:
    """Site keys -> company keys (spec S2 amendment 2026-10-18).

    A firm key is a registration site; one company files under many sites, and recalls are often filed under another
    site than the reports. Links, no hand lists:
      (0) registration numbers equal up to leading zeros are one site;
      (1) a manufacturer name joins the sites it files under with >= min_reports reports, >= min_share of the name's
          reports AND >= min_site_share of the site's reports (two-sided, so a contract manufacturer filing for many
          firms joins none of them), plus the name's own key;
      (2) a recalling firm (normalised name) with several FEIs joins those sites, each site only via its main
          recalling name (most recall records), so a site that changed owner bridges nothing.
    With site_matcher, a name joins a site only if it is the site's main name or resembles it (score >= site_cutoff),
    so partner filings join nothing. Links are transitive (union-find); the smallest member key represents the company.

    Args:
        name_reg: manufacturer reports per name and registration number, columns mfr_n, reg_no, n.
        firm_keys: mfr_n -> firm_key (output of `firm_key_table`).
        recalls: recall records, columns firm, fei.
        site_keys: every key that needs a company.

    Returns:
        {site_key: company_key} for every key in site_keys.
    """
    groups = _KeyGroups(site_keys)
    _join_equal_registration_numbers(groups, site_keys)
    _join_names_with_their_sites(
        groups, name_reg, firm_keys, min_reports, min_share, min_site_share, site_matcher, site_cutoff
    )
    _join_sites_of_recalling_firms(groups, recalls)
    return {key: groups.find(key) for key in site_keys}


# ---------------------------------------------------------------------------------------------------------------------
# Recalls: public day and mapping onto device boxes
# ---------------------------------------------------------------------------------------------------------------------


def public_day(
    report_dates: Iterable[Day | None], class_dates: Iterable[Day | None], posted: Day | None, init: Day
) -> tuple[Day, PublicDaySource]:
    """Day a recall became public and the field it comes from (spec S3); never before its initiation.

    Order of preference: earliest enforcement report date, earliest classification date, the posting date, and last
    the initiation day plus the median lag.
    """
    dated_sources: tuple[tuple[Iterable[Day | None], PublicDaySource], ...] = (
        (report_dates, "report_date"),
        (class_dates, "center_classification_date"),
    )
    for dates, source in dated_sources:
        known = [day for day in dates if day]
        if known:
            return max(min(known), init), source
    if posted:
        return max(posted, init), "event_date_posted"
    return init + MEDIAN_PUBLIC_LAG, "init_plus_median_lag"


def map_recall_boxes(
    recalls: pd.DataFrame,
    box_names: pd.DataFrame,
    matcher: IdfFirmMatcher,
    cutoff: float,
    site_company: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Recall events -> (firm_key, product_code) boxes (spec S2, review C2).

    Per event and code: the boxes whose dominant registration number equals the recall's FEI (leading zeros ignored),
    or, with company keys, the box of the company the FEI site belongs to; if none, the single best name match under
    the matcher's mode ("min") at >= cutoff. No spreading onto every box sharing a generic word.

    Args:
        recalls: one row per event, columns res_event_number, codes (product codes joined by ";"), fei, firm.
        box_names: columns product_code, mfr_n, firm_key, reg_no_dom.
        matcher: firm-name matcher built over the names of `box_names`.
        cutoff: smallest score that counts as a name match.
        site_company: {site_key: company_key}, used when no box carries the FEI itself.

    Returns:
        res_event_number, firm_key, product_code, via ("fei" or "name").
    """

    def without_leading_zeros(value: object) -> str:
        return str(value or "").lstrip("0")

    name_id = {name: i for i, name in enumerate(matcher.names)}
    boxes_of_code = {code: code_rows for code, code_rows in box_names.groupby("product_code")}
    links = []
    for event, codes, recall_fei, firm in zip(
        recalls["res_event_number"], recalls["codes"], recalls["fei"], recalls["firm"]
    ):
        for code in str(codes).split(";"):
            boxes = boxes_of_code.get(code)
            if boxes is None:
                continue
            fei = without_leading_zeros(recall_fei)
            fei_boxes = boxes[boxes.reg_no_dom.map(without_leading_zeros) == fei] if fei else boxes.iloc[0:0]
            if fei and not len(fei_boxes) and site_company:
                fei_boxes = boxes[boxes.firm_key == site_company.get(SITE_KEY_PREFIX + fei, "")]
            if len(fei_boxes):
                links += [(event, firm_key, code, "fei") for firm_key in fei_boxes.firm_key.unique()]
                continue
            candidate_ids = [name_id[name] for name in boxes.mfr_n.unique() if name in name_id]
            matches = matcher.match(norm_firm(firm), ("recall", code), candidate_ids, cutoff)
            if matches:
                best_score = matches[0][2]
                best_names = {name for _, name, score in matches if score == best_score}
                matched_keys = boxes[boxes.mfr_n.isin(best_names)].firm_key.unique()[:1]
                links += [(event, firm_key, code, "name") for firm_key in matched_keys]
    return pd.DataFrame(links, columns=["res_event_number", "firm_key", "product_code", "via"])


# ---------------------------------------------------------------------------------------------------------------------
# Counts per box and month, and labels of the precursor model
# ---------------------------------------------------------------------------------------------------------------------


def box_rows(reports: pd.DataFrame, firm_keys: pd.DataFrame, mode: Mode) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Device and problem counts per box and month; visibility per rule D / bounds A, B (spec S3).

    A problem code counts once per report even if the report lists it several times.

    Args:
        reports: rows of the report stream (01_report_stream.py): mdr_report_key, day_received, day_last, n_suppl,
            product_code, mfr_n, event_type, problems (codes joined by "|").
        firm_keys: mfr_n -> firm_key.
        mode: visibility rule.

    Returns:
        (device counts: firm_key, product_code, mi, n, n_death, n_injury;
         problem counts: firm_key, product_code, problem, mi, n)
    """
    in_boxes = reports.merge(firm_keys, on="mfr_n", how="inner")
    in_boxes = in_boxes[in_boxes.product_code != ""]
    to_mi = np.vectorize(day_to_mi, otypes=[int])

    report_day = (
        in_boxes.day_last if mode == "B" else in_boxes.day_received
    )  # B: the whole report at its last follow-up
    in_boxes = in_boxes.assign(
        mi=to_mi(report_day) if len(in_boxes) else [],
        death=(in_boxes.event_type == "Death").astype(int),
        injury=(in_boxes.event_type == "Injury").astype(int),
    )
    device_counts = (
        in_boxes.groupby(["firm_key", "product_code", "mi"])
        .agg(n=("mdr_report_key", "size"), n_death=("death", "sum"), n_injury=("injury", "sum"))
        .reset_index()
    )

    if mode == "A":
        codes_day = in_boxes.day_received
    elif mode == "B":
        codes_day = in_boxes.day_last
    else:  # rule D: at receipt if the report has no follow-up, else at its last follow-up
        codes_day = in_boxes.day_received.where(in_boxes.n_suppl == 0, in_boxes.day_last)
    problems = in_boxes.assign(
        cmi=to_mi(codes_day) if len(in_boxes) else [], problem=in_boxes.problems.str.split("|")
    ).explode("problem")
    problems = problems[problems.problem.fillna("") != ""].drop_duplicates(["mdr_report_key", "problem"])
    problem_counts = (
        problems.groupby(["firm_key", "product_code", "problem", "cmi"])
        .size()
        .rename("n")
        .reset_index()
        .rename(columns={"cmi": "mi"})
    )
    return device_counts, problem_counts


def precursor_labels(pairs: pd.DataFrame, t4_only: Collection[str], cutoff_day: Day, window_days: int) -> pd.DataFrame:
    """Report labels for the precursor model as known at cutoff_day (spec S3 'past labels', S4.1).

    One horizon H = window_days for both classes. Only reports whose window is closed (day_received + H <= cutoff)
    are labelled.
      Positive: a strict pair whose recall was initiated within H after receipt and public by the cutoff.
      Negative: no strict pair public by the cutoff (later ones are invisible at the cutoff), not T4-only.
    Reports with a known strict pair at a lead > H are unresolved and dropped.

    Args:
        pairs: report-recall pairs, columns mdr_report_key, day_received, day_init, day_public, strict, repeat.
        t4_only: keys of the reports that have candidate recalls, but none of tier T1 to T3.
        cutoff_day: the day the labels are known.
        window_days: the horizon H.

    Returns:
        mdr_report_key, label (1 or 0), repeat.
    """
    closed = pairs[pairs.day_received + window_days <= cutoff_day]
    known = closed[closed.strict & (closed.day_public <= cutoff_day)]
    lead = known.day_init - known.day_received
    in_window = known[(lead >= 0) & (lead <= window_days)]
    positives = in_window.groupby("mdr_report_key").repeat.any().rename("repeat").reset_index().assign(label=1)
    without_known_pair = closed[
        ~closed.mdr_report_key.isin(set(known.mdr_report_key)) & ~closed.mdr_report_key.isin(t4_only)
    ]
    negatives = pd.DataFrame({"mdr_report_key": without_known_pair.mdr_report_key.unique()}).assign(
        label=0, repeat=False
    )
    return pd.concat([positives, negatives], ignore_index=True)[["mdr_report_key", "label", "repeat"]]
