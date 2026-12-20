"""EXPLORATORY (new information source, 2026-10-27): new market clearances per device box. openFDA bulk 510(k) and PMA
(data/external/openfda_2026-10-27/, export 2026-10-26). A clearance = a 510(k) decision (substantially equivalent) or a
PMA original / supplement approval, visible 30 days after the decision.

Link to a device box (company key, product code), in this order:
1. learned from IDs, time-correct: MAUDE reports cite the 510(k) / PMA number of their device (report index pma_pmn).
   For a clearance of applicant A in product code P, the company whose reports (received before the clearance is
   visible) cite A's clearances in P most often; for a PMA supplement this includes its own P number. This follows
   the applicant to the unit of the group that actually reports on its devices (e.g. MEDTRONIC -> HEARTWARE).
   (Tried and dropped: the same over the applicant's clearances in any code when it has none in P yet: 78.8% correct,
   below the name fallback's 83.2%.)
2. registration & listing (openFDA snapshot 2026-10-26): sites that list the clearance's number with the role
   complaint file establishment (21 CFR 820.198, the unit that files the MDRs), manufacturer or specification developer
   (not contract manufacturers / sterilizers, relabelers, exporters) -> company keys via site_company, kept if the
   company has a box in the code; one company with the complaint-file role, else exactly one company, else no link.
3. fallback, names: IDF firm matcher restricted to the names of the same product code (box_names), mode "min" with its
   calibrated cutoff (mode "max" linked wrong firms in a spot check).

Order chosen on the check below: learned before listing (where both exist and disagree, learned is right more often).
Check (uses future reports, evaluation only): agreement with the companies that cite the clearance's own number
(>= 3 reports). For PMA supplements the learned link and the check share the P number, so the independent figure is
the one for 510(k)s. The openFDA registration / FEI numbers were tried and dropped: they are attached per product
(median 7, up to 126 sites per clearance), not per clearance.

Writes data/prediction/exploratory/clearances.parquet (firm_key, product_code, day, kind, number, link, reason, ...).

Usage: .venv/bin/python scripts/prediction/exploratory/55_clearances_prep.py
"""

import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "linking"))
from pred_rules import EXTERNAL_DIR, PRED, ROOT, SITE_KEY_PREFIX, Day, calibrated_cutoff  # noqa: E402
from rules import NAME_DECAY_DEFAULT, IdfFirmMatcher, norm_firm  # noqa: E402

OPENFDA = EXTERNAL_DIR / "openfda_2026-10-27"
REPORT_INDEX = ROOT / "data" / "linking" / "report_index"
OUT = PRED / "exploratory" / "clearances.parquet"
VISIBLE_AFTER_DAYS = 30  # a clearance is visible this long after its decision
SUBSTANTIALLY_EQUIVALENT = "SE"  # start of the decision code of a cleared 510(k)
PMA_APPROVED = ("APPR", "APCB", "APRL", "APWD", "OK30")  # decision codes of an approved PMA or supplement
CLEARANCE_COLUMNS = ["kind", "number", "applicant", "product_code", "decision_date", "supplement_type", "reason"]
CLEARANCE_NUMBER = r"^[KP]\d{6}$"  # a 510(k) or PMA number as cited on a report
# establishment types of the listing that can stand for the company behind a clearance -> role
ROLE = {
    "Complaint File Establishment per 21 CFR 820.198": "complaint",
    "Manufacture Medical Device": "mfr",
    "Remanufacture Medical Device": "mfr",
    "Develop Specifications But Do Not Manufacture At This Facility": "spec",
}
MIN_CITATIONS = 3  # a company counts for the check if it cites the clearance's own number this often
LINK_COLUMNS = ("name_key", "learned_key", "list_key", "firm_key")
CHECK_FROM, CHECK_TO = date(2013, 1, 1).toordinal(), date(2021, 1, 1).toordinal()
OUTPUT_COLUMNS = [
    "firm_key",
    "product_code",
    "day",
    "kind",
    "number",
    "link",
    "app_n",
    "name_key",
    "list_key",
    "supplement_type",
    "reason",
]


def decision_day(text: str | None) -> Day | None:
    """Day of a date written YYYY-MM-DD; None if it is missing or too short."""
    return date(int(text[:4]), int(text[5:7]), int(text[8:10])).toordinal() if text and len(text) >= 10 else None


def load_json(path: Path) -> list[dict]:
    """The records of one openFDA JSON file."""
    with open(path) as raw:
        return json.load(raw)["results"]


def load_clearances() -> pd.DataFrame:
    """Cleared 510(k)s and approved PMAs and supplements, with the day they become visible and the normalised
    applicant (app_n)."""
    rows = []
    for record in load_json(OPENFDA / "device-510k-0001-of-0001.json"):
        if (record.get("decision_code") or "").startswith(SUBSTANTIALLY_EQUIVALENT):
            rows.append(
                (
                    "510k",
                    record.get("k_number"),
                    record.get("applicant") or "",
                    record.get("product_code") or "",
                    record.get("decision_date"),
                    record.get("clearance_type") or "",
                    "",
                )
            )
    for record in load_json(OPENFDA / "device-pma-0001-of-0001.json"):
        if (record.get("decision_code") or "") in PMA_APPROVED:
            kind = "pma_supp" if record.get("supplement_number") else "pma_orig"
            rows.append(
                (
                    kind,
                    record.get("pma_number"),
                    record.get("applicant") or "",
                    record.get("product_code") or "",
                    record.get("decision_date"),
                    record.get("supplement_type") or "",
                    record.get("supplement_reason") or "",
                )
            )
    clearances = pd.DataFrame(rows, columns=CLEARANCE_COLUMNS)
    clearances["day"] = clearances.decision_date.map(decision_day)
    clearances = clearances.dropna(subset=["day"]).reset_index(drop=True)
    clearances["day"] = clearances.day.astype(int) + VISIBLE_AFTER_DAYS
    clearances["app_n"] = clearances.applicant.map(norm_firm)
    return clearances


def name_links(clearances: pd.DataFrame, box_names: pd.DataFrame) -> list[str | None]:
    """Link 3 (fallback): per clearance the company whose report name in the same product code matches the applicant
    best, None without a match at the calibrated cutoff."""
    matcher = IdfFirmMatcher(sorted(box_names.mfr_n.unique()), mode="min", decay=NAME_DECAY_DEFAULT)
    name_id = {name: i for i, name in enumerate(matcher.names)}
    cutoff = calibrated_cutoff("min")
    key_of_applicant: dict[tuple[str, str], str] = {}
    for code, code_names in box_names.groupby("product_code"):
        applicants = clearances.app_n[clearances.product_code == code].unique()
        if not len(applicants):
            continue
        candidates = [name_id[name] for name in code_names.mfr_n.unique()]
        key_of_name = dict(zip(code_names.mfr_n, code_names.firm_key))
        for applicant in applicants:
            matches = matcher.match(applicant, ("box", code), candidates, cutoff)[:1]
            if matches:
                key_of_applicant[(str(code), applicant)] = key_of_name[matches[0][1]]
    return [
        key_of_applicant.get((code, applicant)) for code, applicant in zip(clearances.product_code, clearances.app_n)
    ]


def load_citations() -> pd.DataFrame:
    """Reports naming a 510(k) / PMA number: mdr_report_key, product_code, pma_pmn, firm_key, rday (day received)."""
    parts: list[pd.DataFrame] = []
    for path in sorted(REPORT_INDEX.glob("*.csv.gz")):
        index = pd.read_csv(
            path,
            usecols=["mdr_report_key", "date_received", "product_code", "pma_pmn"],
            dtype=str,
            keep_default_na=False,
        )
        parts.append(index[index.pma_pmn.str.match(CLEARANCE_NUMBER)])
    citations = pd.concat(parts)
    reports = pd.concat(
        [
            pd.read_parquet(path, columns=["mdr_report_key", "mfr_n"])
            for path in sorted((PRED / "reports").glob("*.parquet"))
        ]
    )
    reports["mdr_report_key"] = reports.mdr_report_key.astype(str)
    firm_keys = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]]
    citations = citations.merge(reports, on="mdr_report_key").merge(firm_keys, on="mfr_n")
    citations["rday"] = pd.to_datetime(citations.date_received, format="%Y%m%d", errors="coerce").map(
        lambda received: received.toordinal() if pd.notna(received) else np.nan
    )
    citations = citations.dropna(subset=["rday"])
    citations["rday"] = citations.rday.astype("int64")  # merge_asof needs the same integer type as the clearance day
    return citations


def learned_links(clearances: pd.DataFrame, citations: pd.DataFrame) -> pd.Series:
    """Link 1: per clearance, the company with the most citations of the applicant's numbers in the same code among
    the reports received before the clearance is visible. Indexed like `clearances`, missing without such a report."""
    own_numbers = clearances[["number", "app_n", "product_code"]].drop_duplicates()
    cited = citations.rename(columns={"pma_pmn": "number"}).merge(own_numbers, on=["number", "product_code"])
    cited = cited[["app_n", "product_code", "firm_key", "rday"]].sort_values("rday")
    by = ["app_n", "product_code", "firm_key"]
    cited["cum"] = cited.groupby(by).cumcount() + 1  # citations of the applicant by the company up to that day
    candidates = (
        clearances[["app_n", "product_code", "day"]]
        .reset_index()
        .merge(cited[by].drop_duplicates(), on=["app_n", "product_code"])
    )
    candidates = pd.merge_asof(
        candidates.sort_values("day"),
        cited,
        left_on="day",
        right_on="rday",
        by=by,
        direction="backward",
        allow_exact_matches=False,
    )
    best = (
        candidates.dropna(subset=["cum"])
        .sort_values(["index", "cum"], ascending=[True, False])
        .drop_duplicates("index")
    )
    return best.set_index("index").firm_key.reindex(clearances.index)


def listing_links(clearances: pd.DataFrame, box_names: pd.DataFrame) -> list[str | None]:
    """Link 2: per clearance the company whose site lists the clearance's number, from the registration and listing.

    One company with the complaint-file role, else exactly one company, else no link; only companies with a box in the
    clearance's product code count.
    """
    rows = []
    for path in sorted(OPENFDA.glob("device-registrationlisting-*.json")):
        for record in load_json(path):
            roles = {ROLE[kind] for kind in record.get("establishment_type") or [] if kind in ROLE}
            number = re.sub(r"S\d+$", "", (record.get("k_number") or record.get("pma_number") or "").strip().upper())
            registration = ((record.get("registration") or {}).get("registration_number") or "").lstrip("0")
            if roles and number and registration:
                rows.append((number, registration, "complaint" in roles))
    listed = pd.DataFrame(rows, columns=["number", "reg", "complaint"]).drop_duplicates()
    site_company = pd.read_parquet(PRED / "site_company.parquet")
    company_of_site = {
        site_key[2:].lstrip("0"): company_key
        for site_key, company_key in zip(site_company.site_key, site_company.company_key)
        if site_key.startswith(SITE_KEY_PREFIX)
    }
    listed["co"] = listed.reg.map(company_of_site)
    listed = listed.dropna(subset=["co"])
    boxes = set(zip(box_names.firm_key, box_names.product_code))
    # number -> (all companies that list it, those with the complaint-file role)
    companies_of_number = {
        number: (set(sites.co), set(sites.co[sites.complaint])) for number, sites in listed.groupby("number")
    }

    def listing_key(number: str, code: str) -> str | None:
        if number not in companies_of_number:
            return None
        every, with_complaint_file = companies_of_number[number]
        complaint_companies = sorted(company for company in with_complaint_file if (company, code) in boxes)
        all_companies = sorted(company for company in every if (company, code) in boxes)
        if len(complaint_companies) == 1:
            return complaint_companies[0]
        return all_companies[0] if len(all_companies) == 1 else None

    return [listing_key(number, code) for number, code in zip(clearances.number, clearances.product_code)]


def print_check(clearances: pd.DataFrame, citations: pd.DataFrame, box_names: pd.DataFrame) -> None:
    """Check the links against the companies citing the clearance's own number (future reports; evaluation only)."""
    n_citations = citations.groupby(["pma_pmn", "firm_key"]).size()
    citing_companies = n_citations[n_citations >= MIN_CITATIONS].reset_index().groupby("pma_pmn").firm_key.apply(set)
    checked = clearances[clearances.number.isin(citing_companies.index) & clearances.firm_key.notna()].copy()
    for column in LINK_COLUMNS:
        checked[column + "_ok"] = pd.Series(
            [
                key in citing_companies[number] if isinstance(key, str) else np.nan
                for key, number in zip(checked[column], checked.number)
            ],
            index=checked.index,
            dtype=float,
        )
    print(
        f"check against own-number citations (n={len(checked):,} clearances; "
        "correct share, all / 510(k) only = independent):"
    )
    for column in LINK_COLUMNS:
        print(
            f"  {column:12s} coverage {checked[column].notna().mean():.1%}  "
            f"correct {checked[column + '_ok'].mean():.1%} / "
            f"{checked[checked.kind == '510k'][column + '_ok'].mean():.1%}"
        )
    print("  final link by source:", checked.groupby("link").firm_key_ok.mean().round(3).to_dict())
    in_panel_years = (
        (clearances.day >= CHECK_FROM)
        & (clearances.day < CHECK_TO)
        & clearances.product_code.isin(set(box_names.product_code))
    )
    link_sources = clearances[in_panel_years].link.value_counts(dropna=False, normalize=True).round(3).to_dict()
    print(
        f"linked 2013-2020 (codes with MAUDE boxes): {clearances[in_panel_years].firm_key.notna().mean():.1%}; "
        f"link source {link_sources}"
    )


def main() -> None:
    """Link every clearance to a device box, print the check and write the linked clearances."""
    clearances = load_clearances()
    print("clearances:", clearances.kind.value_counts().to_dict(), flush=True)
    box_names = pd.read_parquet(PRED / "box_names.parquet")
    clearances["name_key"] = name_links(clearances, box_names)
    citations = load_citations()
    print(f"reports citing a 510(k) / PMA number: {len(citations):,}", flush=True)
    clearances["learned_key"] = learned_links(clearances, citations)
    clearances["list_key"] = listing_links(clearances, box_names)
    clearances["link"] = np.select(
        [clearances.learned_key.notna(), clearances.list_key.notna(), clearances.name_key.notna()],
        ["learned", "listing", "name"],
        cast(Any, None),  # no link: the type checker does not accept None as the default
    )
    clearances["firm_key"] = clearances.learned_key.fillna(clearances.list_key).fillna(clearances.name_key)
    print_check(clearances, citations, box_names)
    clearances = clearances.dropna(subset=["firm_key"])
    clearances[OUTPUT_COLUMNS].to_parquet(OUT, index=False)
    print(clearances.groupby("kind").size().to_dict())


if __name__ == "__main__":
    main()
