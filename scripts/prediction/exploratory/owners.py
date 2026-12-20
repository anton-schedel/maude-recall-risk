"""Owner of every device box (company key x product code), for a list with one entry per owner x product code
(baselines sections 68, 73, 74).

Why per box and not per key: a box on a name-only key can hold reports with a wrong firm name but the right
registration number; such a box is a second copy of a real device and must fall to the real owner.
Rules, in this order (`via` names the one that applied):
  key_number   the key is a registration number that a listing ties to an owner
  box_number   the most frequent registration number of the box's reports does
  key_name     the key's report names equal (normalised) the names of exactly one owner
  number       no listing knows the number: the registration number itself is the owner ("R:<number>"), so the
               boxes that share it fall together
  name_match   scored name match against the names of owners that list the box's product code, score at least
               NAME_MIN; only a single best owner is taken. NAME_MIN = 0.75: in a read sample of 40 recall-linked
               matches at the calibrated cutoff of the linking study (0.3) 5 were wrong, all with a score below 0.72
               (section 74). A wrong match would hide a real device, a missed one leaves a possible duplicate.
  self         nothing found: the key stays its own owner
Listings: openFDA 2026-10-27 (`reglist`) and FDA's download files of February 2013 (Internet Archive capture of
2013-02-01, data/external/fda_reglist_2013-02/). A 2013 owner is renamed to today's owner number when all its sites
that are still registered belong to one owner today. Limit: ownership is that of the listings, not of the list date.
Everything used is on the reports or in the listings; no recall is used.
Output: data/prediction/exploratory/bench/box_owner.parquet (firm_key, product_code, owner, via, owner13, reg).

Which boxes are ONE list entry is decided by `entries()`, not by the owner alone (sections 75, 77, 85). Today's owner
projects later take-overs back (Wright Medical and Stryker, merged in 2020, would be one entry in 2017). Two boxes of
a product code are one entry on one of these grounds, the first that applies:
  report number          the same most frequent registration number on their reports received before the list year;
                         for a box that starts during the list year, the number on its first report (it is on no list
                         before that)
  owner + names          the same owner (today's listing or that of February 2013) AND a name of one box resembles
                         one of the other (score >= 0.5), names used before the list year or on the first report
  model judgment         `93_owner_pairs_llm.py` and web research found one firm, or a take-over whose first full year
                         is not after the list year (bench/owner_pairs_research.csv, a source per row; used when the
                         research verified it, or the model was sure and the research did not contradict it)
  site number            a box without a numbered report has the registration number its key is
  owner 2013 and today   both numbers had one owner in February 2013 and have one owner today
  owner 2013, closed     both had one owner in 2013, one site is no longer registered, and no research found that it
                         left
Except for the same report number, no ground joins two boxes the research found apart for the list year, also not
through a third box: proven different firms, a take-over after the list date, a sale before it (`same_group_until` =
last list year together; "S:<number>" = one plant sold to another firm, valid only for boxes whose reports carry that
number). An unproven "different" counts only where the registry of 2013 does not name one owner for both.
Boxes under one owner that no ground joins are written to bench/box_entries_open_<year>.csv.

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/owners.py   (rebuilds and prints the shares)
"""

import sys
from pathlib import Path
from typing import NamedTuple, cast

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "linking"))
import reglist  # noqa: E402
from pred_rules import (  # noqa: E402
    BENCH_DIR,
    EXTERNAL_DIR,
    PRED,
    SITE_KEY_PREFIX,
    calibrated_cutoff,
    mi_to_day,
)
from rules import NAME_DECAY_DEFAULT, IdfFirmMatcher, norm_firm  # noqa: E402

type NumberOwner = dict[str, str]  # registration or FEI number without leading zeros -> owner number
type NameOwner = dict[str, str]  # normalised firm name -> owner number, only names of exactly one owner
type BoxKey = tuple[str, str]  # (firm_key, product_code)

REGLIST_2013 = EXTERNAL_DIR / "fda_reglist_2013-02"
BOX_OWNER = BENCH_DIR / "box_owner.parquet"
NUMBER_COUNTS = BENCH_DIR / "box_number_counts.parquet"
NAME_YEARS = BENCH_DIR / "box_name_years.parquet"
FIRST_REPORT = BENCH_DIR / "box_first_report.parquet"
RESEARCH = BENCH_DIR / "owner_pairs_research.csv"
BOX = ["firm_key", "product_code"]
OWNER_COLUMNS = [*BOX, "owner", "via", "owner13", "reg"]
MANUFACTURER_REPORT = "Manufacturer report"  # value of `source` for a report filed by the manufacturer
NAME_MIN = 0.75  # smallest score of a name match that gives a box its owner (rule name_match)
NAME_EVIDENCE = 0.5  # smallest score at which the names of two boxes of one owner count as alike
MAX_NAMES_PER_BOX = 8  # names of a box that are compared with those of another box
SOLD_PLANT_PREFIX = "S:"  # research verdict on one plant that was sold to another firm
UNLISTED_NUMBER_PREFIX = "R:"  # owner of a box whose registration number no listing knows
SELF_OWNER_PREFIX = "self:"  # owner of a key for which nothing is found
YEAR_CUT_FIRST, YEAR_CUT_LAST = 2010, 2027  # receipt years are told apart from 2010 to 2026
ENTRY_YEARS = (2017, 2018, 2019)  # list years whose entries the script writes


class Lookups(NamedTuple):
    """The owner listings of today (openFDA 2026-10-27) and of February 2013."""

    by_number: NumberOwner  # today's owner where a 2013 owner can be renamed to it; today's listing wins
    by_name: NameOwner  # likewise
    owner_codes: pd.DataFrame  # owner, product_code: every product code an owner lists, in either listing
    by_number_2013: NumberOwner  # the owner numbers as they were in February 2013
    by_name_2013: NameOwner


class Research(NamedTuple):
    """The verdicts of `93_owner_pairs_llm.py` and the web research on open pairs, as they hold for one list year."""

    one_firm: set[tuple[str, ...]]  # sorted pairs of keys that are one firm in the list year
    apart: dict[str, set[str]]  # key -> the keys it was found apart from
    left_group: set[str]  # sites found outside the group of their owner of 2013 (sold or spun off)


class EntryContext(NamedTuple):
    """Everything `entries` knows that is the same for all product codes of a list year."""

    owner_2013: NumberOwner
    owner_today: NumberOwner
    names: dict[BoxKey, list[str]]  # names used on a box before the list year or on its first report
    matcher: IdfFirmMatcher
    research: Research
    verdict_key: dict[str, str]  # number -> the key ("F:" or "S:") under which the research judged it


class CodeEntries:
    """The boxes of one product code, grouped into list entries.

    Boxes are joined step by step (union-find). A join is refused when it would put two boxes into one entry that the
    research found apart, unless the join is `hard` (the same registration number on the reports).
    """

    def __init__(self, code: str, boxes: pd.DataFrame, context: EntryContext) -> None:
        """Start with every box (columns firm_key, reg) of the product code as its own entry."""
        self.code = code
        self.context = context
        self.keys = list(boxes.firm_key)
        # the number on the reports; without one, the registration number the key itself is
        self.number = {
            key: reg
            if isinstance(reg, str) and reg
            else (site_number(key[2:]) if key.startswith(SITE_KEY_PREFIX) else "")
            for key, reg in zip(boxes.firm_key, boxes.reg)
        }
        self.reported = dict(zip(boxes.firm_key, boxes.reg))  # the number on the reports, missing if there is none
        self.parent = {key: key for key in self.keys}
        self.members = {key: [key] for key in self.keys}  # representative -> the keys of its entry
        self.evidence: dict[str, str] = {}  # key -> the ground on which it was joined to another box
        self.open_pairs: list[tuple[str, str, str, str]] = []  # (code, key a, key b, kind of the shared owner)

    def find(self, key: str) -> str:
        """Representative of the entry of `key`."""
        parent = self.parent
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def verdict_sites(self, key: str) -> set[str]:
        """The keys whose research verdicts hold for the box.

        The site whose number its reports carry; without a verdict on that site the box's own key, unless the number
        belongs to another owner (then the typed name is wrong).
        """
        owner_2013, owner_today, verdict_key = (
            self.context.owner_2013,
            self.context.owner_today,
            self.context.verdict_key,
        )
        number = self.number[key]
        own_number = site_number(key[2:]) if key.startswith(SITE_KEY_PREFIX) else ""
        if (
            number in verdict_key
            and (number != own_number or verdict_key[number].startswith(SOLD_PLANT_PREFIX))
            and isinstance(self.reported.get(key), str)
        ):
            return {verdict_key[number]}
        listed = number in owner_2013 or number in owner_today
        if (
            not listed
            or number == own_number
            or (owner_2013.get(number) and owner_2013.get(number) == owner_2013.get(own_number))
        ):
            return {key}
        return set()

    def one_firm_keys(self, key: str) -> set[str]:
        """The keys whose "one firm" verdicts may join the box: its own key too, unless its plant was sold."""
        sites = self.verdict_sites(key)
        return sites if any(site.startswith(SOLD_PLANT_PREFIX) for site in sites) else sites | {key}

    def same_site_or_owner(self, a: str, b: str) -> str:
        """The ground on which the listings alone make a and b one entry, else "".

        The same number (one of them from the key), or both numbers had the same owner in February 2013 and have the
        same owner today, or one of the two sites is no longer registered today and no research found that it left the
        group.
        """
        owner_2013, owner_today = self.context.owner_2013, self.context.owner_today
        number_a, number_b = self.number[a], self.number[b]
        if number_a and number_a == number_b:
            return "site number"
        if not owner_2013.get(number_a) or owner_2013.get(number_a) != owner_2013.get(number_b):
            return ""
        if number_a in owner_today and number_b in owner_today:
            return "owner 2013 and today" if owner_today[number_a] == owner_today[number_b] else ""
        left_group = self.context.research.left_group
        return "" if a in left_group or b in left_group else "owner 2013, site closed since"

    def join(self, a: str, b: str, reason: str, hard: bool = False) -> bool:
        """Put the entries of a and b together, unless that would join two boxes the research found apart."""
        entry_a, entry_b = self.find(a), self.find(b)
        if entry_a == entry_b:
            return True
        apart = self.context.research.apart
        if not hard and any(
            site_b in apart.get(site_a, ())
            for member_a in self.members[entry_a]
            for site_a in self.verdict_sites(member_a)
            for member_b in self.members[entry_b]
            for site_b in self.verdict_sites(member_b)
        ):
            return False
        self.parent[entry_b] = entry_a
        self.members[entry_a] += self.members.pop(entry_b)
        self.evidence[b] = reason
        return True

    def names_alike(self, a: str, b: str) -> bool:
        """True if a name of box a resembles a name of box b."""
        names, matcher = self.context.names, self.context.matcher
        scores = [
            matcher.score_names(name_a, name_b)
            for name_a in names.get((a, self.code), [])
            for name_b in names.get((b, self.code), [])
        ]
        return max(scores or [0]) >= NAME_EVIDENCE

    def judged_one_firm(self, a: str, b: str) -> bool:
        """True if the research found one firm behind the boxes a and b."""
        one_firm = self.context.research.one_firm
        return any(
            key_a == key_b or tuple(sorted((key_a, key_b))) in one_firm
            for key_a in self.one_firm_keys(a)
            for key_b in self.one_firm_keys(b)
        )

    def group(self, boxes: pd.DataFrame) -> None:
        """Join the boxes: first by the number on their reports, then pairs under one owner by the other grounds."""
        with_number = boxes[boxes.reg.notna() & (boxes.reg != "")]
        for _, same_number in with_number.groupby("reg"):
            keys = list(same_number.firm_key)
            for key in keys[1:]:
                self.join(keys[0], key, "report number", hard=True)
        for column, label in (("owner", "owner today + names"), ("owner13", "owner 2013 + names")):
            owned = boxes[boxes[column].notna() & ~boxes[column].astype(str).str.startswith(SELF_OWNER_PREFIX)]
            for _, same_owner in owned.groupby(column):
                keys = list(same_owner.firm_key)
                for i, a in enumerate(keys):
                    for b in keys[i + 1 :]:
                        if self.find(a) == self.find(b):
                            continue
                        if self.names_alike(a, b):
                            reason = label
                        elif self.judged_one_firm(a, b):
                            reason = "model judgment"
                        else:
                            reason = self.same_site_or_owner(a, b)
                        if not reason or not self.join(a, b, reason):
                            self.open_pairs.append((self.code, a, b, label.split(" +")[0]))


def site_number(value: object) -> str:
    """A registration or FEI number as text without decimals and leading zeros; "" if it is missing.

    pandas 3 reads a missing number as NaN, not None.
    """
    return "" if cast(bool, pd.isna(value)) else str(value).split(".")[0].lstrip("0")


def _read_2013(name: str) -> pd.DataFrame:
    """One table of FDA's download files of February 2013, every column as text."""
    return pd.read_csv(
        REGLIST_2013 / f"{name}.zip", sep="|", dtype=str, encoding="latin-1", on_bad_lines="skip", quoting=3
    ).fillna("")


def _owner_of_unique_names(names: pd.DataFrame) -> NameOwner:
    """n -> o for the names (column n, already normalised) that belong to exactly one owner (column o)."""
    by_name = (
        names[names.n != ""]
        .drop_duplicates()
        .groupby("n")
        .o.agg(lambda owners: owners.iloc[0] if owners.nunique() == 1 else None)
        .dropna()
        .to_dict()
    )
    return cast(NameOwner, by_name)


def lookups() -> Lookups:
    """The owner lookups of both listings; today's listing (2026) first, then that of February 2013."""
    number_today, name_today = reglist.owner_lookups()
    products_today = reglist.products()
    owners_today = set(products_today.owner.astype(str)) | set(map(str, number_today.values()))
    sites_2013 = _read_2013("registration").merge(
        _read_2013("owner_operator")[["REG_KEY", "OWNER_OPERATOR_NUMBER", "FIRM_NAME"]].drop_duplicates("REG_KEY"),
        on="REG_KEY",
    )
    numbered_sites = [
        (number, owner)
        for reg, fei, owner in zip(
            sites_2013.REGISTRATION_NUMBER, sites_2013.FEI_NUMBER, sites_2013.OWNER_OPERATOR_NUMBER
        )
        for number in (site_number(reg), site_number(fei))
        if number
    ]
    # the owners of today that the still registered sites of a 2013 owner belong to
    owners_today_of: dict[str, set[str]] = {}
    for number, owner in numbered_sites:
        if number in number_today:
            owners_today_of.setdefault(owner, set()).add(str(number_today[number]))

    def renamed(owner: str) -> str:
        """Today's owner number of a 2013 owner, if all its sites that are still registered have one owner today."""
        if owner in owners_today:
            return owner
        return next(iter(owners_today_of[owner])) if len(owners_today_of.get(owner, ())) == 1 else owner

    by_number = {number: renamed(owner) for number, owner in numbered_sites}
    by_number_2013 = dict(numbered_sites)
    names_2013 = pd.concat(
        [
            sites_2013[["NAME", "OWNER_OPERATOR_NUMBER"]].set_axis(["n", "o"], axis=1),
            sites_2013[["FIRM_NAME", "OWNER_OPERATOR_NUMBER"]].set_axis(["n", "o"], axis=1),
        ]
    )
    names_2013["n"] = names_2013.n.map(norm_firm)
    by_name_2013 = _owner_of_unique_names(names_2013)
    by_number.update({number: str(owner) for number, owner in number_today.items()})
    by_name = _owner_of_unique_names(names_2013.assign(o=names_2013.o.map(renamed)))
    by_name.update({name: str(owner) for name, owner in name_today.items()})

    listing_2013 = _read_2013("listing_pcd")
    owner_codes = pd.concat(
        [
            products_today[["owner", "product_code"]].astype(str),
            pd.DataFrame(
                {"owner": listing_2013.OWNER_OPERATOR_NUMBER.map(renamed), "product_code": listing_2013.PRODUCT_CODE}
            ),
        ]
    ).drop_duplicates()
    owner_codes = owner_codes[(owner_codes.owner != "") & (owner_codes.product_code.str.len() == 3)]
    return Lookups(by_number, by_name, owner_codes, by_number_2013, by_name_2013)


def _normalised_names(names: pd.Series) -> list[str]:
    """The distinct normalised names of a group, sorted, without the empty name."""
    return sorted({norm_firm(name) for name in names} - {""})


def build(name_match: bool = True) -> pd.DataFrame:
    """Find the owner of every box by the rules of the module docstring and write box_owner.parquet.

    Returns:
        firm_key, product_code, owner, via (the rule that applied), owner13 (owner of February 2013, None if not
        found), reg (most frequent registration number of the box's reports).
    """
    listings = lookups()
    by_number, by_name = listings.by_number, listings.by_name
    by_number_2013, by_name_2013 = listings.by_number_2013, listings.by_name_2013
    box_names = pd.read_parquet(PRED / "box_names.parquet")
    names_of_key = pd.read_parquet(PRED / "firm_keys.parquet").groupby("firm_key").mfr_n.agg(_normalised_names)
    boxes = box_names.groupby(BOX, as_index=False).agg(reg=("reg_no_dom", "first"), names=("mfr_n", _normalised_names))

    names_of_owner: dict[str, list[str]] = {}
    for name, owner in by_name.items():
        names_of_owner.setdefault(owner, []).append(name)
    owner_names = sorted(by_name)
    name_id = {name: i for i, name in enumerate(owner_names)}
    # per product code: the names of the owners that list it
    candidates = {
        code: sorted({name_id[name] for owner in listed.owner for name in names_of_owner.get(owner, [])})
        for code, listed in listings.owner_codes.groupby("product_code")
    }
    matcher = IdfFirmMatcher(owner_names, mode="min", decay=NAME_DECAY_DEFAULT)
    cutoff = max(NAME_MIN, calibrated_cutoff("min"))

    owners: list[tuple[str, str]] = []  # (owner, rule that applied) per box
    owners_2013: list[str | None] = []
    for key, code, reg, box_name_list in zip(boxes.firm_key, boxes.product_code, boxes.reg, boxes.names):
        key_number = site_number(key[2:]) if key.startswith(SITE_KEY_PREFIX) else ""
        box_number = site_number(reg)
        key_names = names_of_key.get(key, [])
        found_2013 = {by_name_2013[name] for name in key_names if name in by_name_2013}
        owners_2013.append(
            by_number_2013.get(box_number)
            or by_number_2013.get(key_number)
            or (found_2013.pop() if len(found_2013) == 1 else None)
        )
        if key_number in by_number:
            owners.append((by_number[key_number], "key_number"))
            continue
        if box_number in by_number:
            owners.append((by_number[box_number], "box_number"))
            continue
        found = {by_name[name] for name in key_names if name in by_name}
        if len(found) == 1:
            owners.append((found.pop(), "key_name"))
            continue
        if key_number or box_number:
            owners.append((UNLISTED_NUMBER_PREFIX + (key_number or box_number), "number"))
            continue
        best_score: dict[str, float] = {}  # owner -> its best name score
        if name_match and code in candidates:
            for name in set(box_name_list) | set(key_names):
                for _, owner_name, score in matcher.match(name, code, candidates[code], cutoff):
                    owner = by_name[owner_name]
                    best_score[owner] = max(best_score.get(owner, 0), score)
        ranked = sorted(best_score.items(), key=lambda item: -item[1])
        if ranked and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]):  # only a single best owner is taken
            owners.append((ranked[0][0], "name_match"))
            continue
        owners.append((SELF_OWNER_PREFIX + key, "self"))

    boxes["owner"] = [owner for owner, _ in owners]
    boxes["via"] = [rule for _, rule in owners]
    boxes["owner13"] = owners_2013
    boxes["reg"] = boxes.reg.map(site_number)
    boxes[OWNER_COLUMNS].to_parquet(BOX_OWNER, index=False)
    return boxes[OWNER_COLUMNS]


def box_owner() -> pd.DataFrame:
    """The stored owner table; built first if it is missing."""
    return pd.read_parquet(BOX_OWNER) if BOX_OWNER.exists() else build()


def _year_received(days: pd.Series) -> pd.Series:
    """Year of receipt of each day, as float. Every year before 2010 counts as 2009; missing from 2027 on."""
    cuts = [mi_to_day(year * 12) for year in range(YEAR_CUT_FIRST, YEAR_CUT_LAST + 1)]
    years = [year - 1 for year in range(YEAR_CUT_FIRST, YEAR_CUT_LAST + 1)]
    return pd.cut(days, [-1, *cuts], labels=years, right=False).astype(float)


def _key_of_name() -> pd.DataFrame:
    """mfr_n -> firm_key, one row per name."""
    return pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]].drop_duplicates("mfr_n")


def number_counts() -> pd.DataFrame:
    """firm_key, product_code, num, year, n: manufacturer reports of a box by registration number and year received.

    Cached in bench/box_number_counts.parquet; building it also writes bench/box_name_years.parquet (the year a name
    first appears on a box).
    """
    if NUMBER_COUNTS.exists():
        return pd.read_parquet(NUMBER_COUNTS)
    reports = pd.concat(
        [
            pd.read_parquet(path, columns=["product_code", "reg_no", "mfr_n", "source", "day_received"])
            for path in sorted((PRED / "reports").glob("*.parquet"))
        ]
    )
    reports = reports[(reports.source == MANUFACTURER_REPORT) & (reports.product_code != "")]
    reports["num"] = reports.reg_no.map(site_number)
    reports["year"] = _year_received(reports.day_received)
    reports = reports.merge(_key_of_name(), on="mfr_n")
    counts = reports[reports.num != ""].groupby([*BOX, "num", "year"]).size().rename("n").reset_index()
    counts.to_parquet(NUMBER_COUNTS, index=False)
    name_years = reports.groupby([*BOX, "mfr_n"]).year.min().rename("first_year").reset_index()
    name_years.to_parquet(NAME_YEARS, index=False)
    return counts


def first_reports() -> pd.DataFrame:
    """firm_key, product_code, num, mfr_n, year: the first manufacturer report of a box that carries a registration
    number, and the year it was received.

    A box has no row on any list before its first report, so what this report says is known on every list the box can
    be on. Cached in bench/box_first_report.parquet.
    """
    if FIRST_REPORT.exists():
        return pd.read_parquet(FIRST_REPORT)
    key_of_name = _key_of_name()
    parts: list[pd.DataFrame] = []
    for path in sorted((PRED / "reports").glob("*.parquet")):
        reports = pd.read_parquet(
            path, columns=["mdr_report_key", "product_code", "reg_no", "mfr_n", "source", "day_received"]
        )
        reports = reports[(reports.source == MANUFACTURER_REPORT) & (reports.product_code != "")]
        reports["num"] = reports.reg_no.map(site_number)
        reports = (
            reports[reports.num != ""].merge(key_of_name, on="mfr_n").sort_values(["day_received", "mdr_report_key"])
        )
        parts.append(reports.drop_duplicates(BOX)[[*BOX, "num", "mfr_n", "day_received"]])
    first = pd.concat(parts).sort_values("day_received", kind="stable").drop_duplicates(BOX)
    first["year"] = _year_received(first.day_received)
    first[[*BOX, "num", "mfr_n", "year"]].to_parquet(FIRST_REPORT, index=False)
    return first[[*BOX, "num", "mfr_n", "year"]]


def _research(year: int, owner_2013: NumberOwner, owner_today: NumberOwner) -> Research:
    """The research verdicts (section 77) as they hold for the lists of `year`; empty if there is no research file."""
    if not RESEARCH.exists():
        return Research(set(), {}, set())
    # owner of 2013 -> the owner most of its sites have today
    todays_owners: dict[str, list[str]] = {}
    for number, owner in owner_2013.items():
        if number in owner_today:
            todays_owners.setdefault(owner, []).append(owner_today[number])
    main_owner: dict[str | None, str] = {
        owner: max(sorted(set(today)), key=today.count) for owner, today in todays_owners.items()
    }

    def owner_in_2013(key: str) -> str | None:
        return owner_2013.get(site_number(key[2:])) if key.startswith(SITE_KEY_PREFIX) else None

    def in_group(key: str) -> bool:
        """True if the site belongs today to the owner most sites of its 2013 owner have."""
        number = site_number(key[2:])
        return number in owner_today and str(owner_today[number]) == main_owner.get(owner_in_2013(key))

    verdicts = pd.read_csv(RESEARCH)
    plant_not_sold_yet = verdicts.a.str.startswith(SOLD_PLANT_PREFIX) & (verdicts.same_group_since_research > year)
    verdicts = verdicts[~plant_not_sold_yet].reset_index(drop=True)
    researched = verdicts.relation_research.notna()
    relation = verdicts.relation_research.where(researched, verdicts.relation_model)
    since = verdicts.same_group_since_research.where(researched, verdicts.same_group_since_model)
    # last list year before a sale
    if "same_group_until" in verdicts:
        until = verdicts.same_group_until
    else:
        until = pd.Series(float("nan"), index=verdicts.index)
    model_sure = ~researched & (verdicts.confidence == "high")
    proven = verdicts.certainty == "verified"
    sure = proven | ((verdicts.certainty == "likely") & (verdicts.confidence == "high")) | model_sure
    usable = proven | (verdicts.certainty == "likely") | model_sure
    one_owner_2013 = pd.Series(
        [bool(owner_in_2013(a)) and owner_in_2013(a) == owner_in_2013(b) for a, b in zip(verdicts.a, verdicts.b)],
        index=verdicts.index,
    )
    # found apart: a later take-over, a sale before the list year, a proven "different companies"; an unproven
    # "different" only where FDA's 2013 registry does not name one owner for both sites (the registry was right in
    # every such case)
    found_apart = (
        (usable & (relation == "same_group_after_takeover") & (since > year))
        | (usable & (until < year))
        | ((relation == "different_companies") & (proven | (usable & ~one_owner_2013)))
    )
    apart: dict[str, set[str]] = {}
    for a, b in verdicts.loc[found_apart, ["a", "b"]].values:
        apart.setdefault(a, set()).add(b)
        apart.setdefault(b, set()).add(a)
    # sites the research found outside the group of their owner of 2013 (sold or spun off): no rule joins them by that
    # owner
    left_group = {
        key
        for a, b in verdicts.loc[found_apart & one_owner_2013, ["a", "b"]].values
        for key, other in ((a, b), (b, a))
        if in_group(other) and not in_group(key)
    }
    together = (relation == "same_company") | ((relation == "same_group_after_takeover") & (since <= year))
    one_firm_rows = verdicts[sure & together & ~(until < year)]
    one_firm = {tuple(sorted((a, b))) for a, b in zip(one_firm_rows.a, one_firm_rows.b)}
    return Research(one_firm, apart, left_group)


def _boxes_with_number(year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(the owner table with the registration number of each box for the lists of `year`, boxes that start in `year`).

    The number is the most frequent one on the manufacturer reports received before 1 January of `year`; for a box
    whose first report arrives during `year`, the number on that first report.
    """
    boxes = box_owner().drop(columns="reg")
    counts = number_counts()
    dominant = (
        counts[counts.year < year]
        .groupby([*BOX, "num"])
        .n.sum()
        .reset_index()
        .sort_values("n", ascending=False)
        .drop_duplicates(BOX)
        .rename(columns={"num": "reg"})[[*BOX, "reg"]]
    )
    first = first_reports()
    starting = first[first.year == year].merge(dominant[BOX], on=BOX, how="left", indicator=True)
    starting = starting[starting._merge == "left_only"]  # boxes that start during the list year
    numbers = pd.concat([dominant, starting.rename(columns={"num": "reg"})[[*BOX, "reg"]]])
    return boxes.merge(numbers, on=BOX, how="left"), starting


def _names_of_boxes(year: int, starting: pd.DataFrame) -> tuple[dict[BoxKey, list[str]], IdfFirmMatcher]:
    """(names of each box known for the lists of `year`, a matcher over all box names)."""
    name_years = pd.read_parquet(NAME_YEARS)  # written by number_counts()
    name_years["n"] = name_years.mfr_n.map(norm_firm)
    # only names used on the box before the list year
    seen = name_years[(name_years.n != "") & (name_years.first_year < year)][[*BOX, "n"]]
    seen = pd.concat([seen, starting.assign(n=starting.mfr_n.map(norm_firm))[[*BOX, "n"]]])
    seen = seen[seen.n != ""]
    names = seen.groupby(BOX).n.agg(lambda box_names: sorted(set(box_names))[:MAX_NAMES_PER_BOX]).to_dict()
    matcher = IdfFirmMatcher(sorted(set(name_years.n) - {""}), mode="max", decay=NAME_DECAY_DEFAULT)
    return cast(dict[BoxKey, list[str]], names), matcher


def entries(year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Which boxes are one list entry on the lists of `year`, and the pairs left open.

    The registration number of a box is the most frequent one on its manufacturer reports received before 1 January of
    `year`; for a box whose first report arrives during `year`, the number on that first report.

    Returns:
        (entries: firm_key, product_code, entry (boxes with the same entry are one list entry), evidence (why the box
        was joined to another), owner, owner13, reg;
        open pairs: product_code, a, b, same: boxes under one owner that no ground joins)
    """
    boxes, starting = _boxes_with_number(year)
    owner_2013 = lookups().by_number_2013
    owner_today = {number: str(owner) for number, owner in reglist.owner_lookups()[0].items()}
    names, matcher = _names_of_boxes(year, starting)
    research = _research(year, owner_2013, owner_today)
    # number -> the name under which the research judged it; "S:<number>" is a verdict on one plant (sold to another
    # firm) and holds only for boxes whose reports carry that number, "F:<number>" one on the firm behind a key
    ruled_keys = sorted({*research.apart, *(key for pair in research.one_firm for key in pair)})
    verdict_key = {
        site_number(key[2:]): key
        for prefix in (SITE_KEY_PREFIX, SOLD_PLANT_PREFIX)
        for key in ruled_keys
        if key.startswith(prefix)
    }
    context = EntryContext(owner_2013, owner_today, names, matcher, research, verdict_key)

    entry: dict[BoxKey, str] = {}
    evidence: dict[BoxKey, str] = {}
    open_pairs: list[tuple[str, str, str, str]] = []
    for product_code, code_boxes in boxes.groupby("product_code"):
        code = cast(str, product_code)
        groups = CodeEntries(code, code_boxes, context)
        groups.group(code_boxes)
        for key in groups.keys:
            entry[(key, code)] = code + ":" + groups.find(key)
        for key, reason in groups.evidence.items():
            evidence[(key, code)] = reason
        open_pairs += groups.open_pairs
    boxes["entry"] = [entry[(key, code)] for key, code in zip(boxes.firm_key, boxes.product_code)]
    boxes["evidence"] = [evidence.get((key, code), "") for key, code in zip(boxes.firm_key, boxes.product_code)]
    open_table = pd.DataFrame(open_pairs, columns=["product_code", "a", "b", "same"]).drop_duplicates(
        ["product_code", "a", "b"]
    )
    return boxes[[*BOX, "entry", "evidence", "owner", "owner13", "reg"]], open_table


def main() -> None:
    """Rebuild the owner table and the entries of the list years, and print the shares."""
    owner_table = build()
    recall_linked = (
        pd.read_parquet(PRED / "recall_boxes.parquet")[BOX].drop_duplicates().merge(owner_table, on=BOX, how="left")
    )
    print("boxes", len(owner_table), "| owners", owner_table.owner.nunique())
    print("all boxes, share by rule:", owner_table.via.value_counts(normalize=True).round(3).to_dict())
    print(
        "recall-linked boxes, share by rule:",
        recall_linked.via.fillna("not in box_names").value_counts(normalize=True).round(3).to_dict(),
    )
    for year in ENTRY_YEARS:
        entry_table, open_table = entries(year)
        entry_table.to_parquet(BENCH_DIR / f"box_entries_{year}.parquet", index=False)
        open_table.to_csv(BENCH_DIR / f"box_entries_open_{year}.csv", index=False)
        print(
            year,
            "entries",
            entry_table.entry.nunique(),
            "for",
            len(entry_table),
            "boxes | boxes joined to another by:",
            entry_table[entry_table.evidence != ""].evidence.value_counts().to_dict(),
            "| same owner, unlike names, left separate:",
            len(open_table),
            "pairs",
        )


if __name__ == "__main__":
    main()
