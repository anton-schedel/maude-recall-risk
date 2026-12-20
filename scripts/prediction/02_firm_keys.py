#!/usr/bin/env python3
"""Firm keys (spec S2): manufacturer name -> registration site -> company, and the names of every device box.

Manufacturer names are anchored on their majority registration number (site key), and sites are grouped into
companies (pred_rules.company_keys, amendment 2026-10-18). Outputs:
  - firm_keys.parquet: mfr_n, firm_key (= company), site_key
  - site_company.parquet: every site key incl. recall FEIs -> company
  - box_names.parquet: per box (company, product_code) its names and dominant registration number
"""

import io
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "linking"))
from pred_rules import (  # noqa: E402
    FREEZE,
    PRED,
    SITE_KEY_PREFIX,
    attach_name_keys,
    calibrated_cutoff,
    company_keys,
    firm_key_table,
)
from rules import NAME_DECAY_DEFAULT, IdfFirmMatcher  # noqa: E402

RECALLS_ZIP = FREEZE / "raw_bulk" / "device-recall.json.zip"
COUNT_KEY = ["mfr_n", "reg_no", "source", "product_code"]
BOX = ["firm_key", "product_code"]
MANUFACTURER_REPORT = "Manufacturer report"  # value of `source` for a report filed by the manufacturer
# a name with at least this many manufacturer reports has evidence of its own and is never attached to another key
OWN_EVIDENCE_MIN_REPORTS = 3
# thresholds of the links between a name and a site (pred_rules.company_keys)
LINK_MIN_REPORTS = 3
LINK_MIN_SHARE = 0.1
LINK_MIN_SITE_SHARE = 0.1


def load_report_counts() -> pd.DataFrame:
    """Number of reports per manufacturer name, registration number, source and product code (column n)."""
    parts = [pd.read_parquet(path, columns=COUNT_KEY) for path in sorted((PRED / "reports").glob("*.parquet"))]
    counts = pd.concat([part.groupby(COUNT_KEY).size().rename("n").reset_index() for part in parts])
    return counts.groupby(COUNT_KEY).n.sum().reset_index()


def attach_unanchored_names(firm_keys: pd.DataFrame, counts: pd.DataFrame) -> None:
    """Second pass (spec S2): re-key unanchored names to the best anchored key in the same code, in place.

    Unanchored names are mostly misspellings from user-facility reports. Only names without evidence of their own
    (fewer than 3 manufacturer reports) may be attached; mode "min" so a generic anchored name cannot absorb other
    firms (final review C1).
    """
    names_per_box = (
        counts[counts.product_code != ""]
        .merge(firm_keys, on="mfr_n")[["firm_key", "product_code", "mfr_n"]]
        .drop_duplicates()
    )
    manufacturer_reports = counts[counts.source == MANUFACTURER_REPORT].groupby("mfr_n").n.sum()
    with_own_evidence = set(manufacturer_reports[manufacturer_reports >= OWN_EVIDENCE_MIN_REPORTS].index)
    eligible = set(firm_keys.mfr_n) - with_own_evidence
    matcher = IdfFirmMatcher(sorted(firm_keys.mfr_n.unique()), mode="min", decay=NAME_DECAY_DEFAULT)
    new_key = attach_name_keys(names_per_box, matcher, calibrated_cutoff("min"), eligible)
    n_before = firm_keys.firm_key.nunique()
    firm_keys["firm_key"] = [new_key.get(name, key) for name, key in zip(firm_keys.mfr_n, firm_keys.firm_key)]
    print(
        f"name attachment: {len(new_key):,} names re-keyed, firm keys {n_before:,} -> {firm_keys.firm_key.nunique():,}",
        flush=True,
    )


def load_recalling_firms() -> pd.DataFrame:
    """Recalling firm name and FEI of every recall record: firm, fei."""
    with zipfile.ZipFile(RECALLS_ZIP) as archive, archive.open(archive.namelist()[0]) as raw:
        records = json.load(io.TextIOWrapper(raw, encoding="utf-8"))["results"]
    return pd.DataFrame(
        {
            "firm": [record.get("recalling_firm") or "" for record in records],
            "fei": [(record.get("firm_fei_number") or "").strip() for record in records],
        }
    )


def group_sites_into_companies(firm_keys: pd.DataFrame, counts: pd.DataFrame) -> dict[str, str]:
    """Sites -> companies: {site_key: company_key} for the keys of all names, reports and recalls.

    Two-sided name links (10% of the name's and of the site's manufacturer reports) resembling the site's main name,
    and recalling firms with several FEIs (each site via its main recalling name); thresholds checked against the
    judges' firm verdicts (docs/prediction-baselines-2026-10.md).
    """
    recalls = load_recalling_firms()
    manufacturer_rows = counts[
        (counts.source == MANUFACTURER_REPORT) & counts.reg_no.str.fullmatch(r"\d+") & (counts.mfr_n != "")
    ]
    name_reg = manufacturer_rows.groupby(["mfr_n", "reg_no"]).n.sum().reset_index()
    site_keys = sorted(
        set(firm_keys.firm_key)
        | {SITE_KEY_PREFIX + reg_no for reg_no in name_reg.reg_no}
        | {SITE_KEY_PREFIX + fei.lstrip("0") for fei in recalls.fei if fei.lstrip("0")}
    )
    site_matcher = IdfFirmMatcher(
        sorted(set(firm_keys.mfr_n) | set(name_reg.mfr_n)), mode="max", decay=NAME_DECAY_DEFAULT
    )
    return company_keys(
        name_reg,
        firm_keys,
        recalls,
        site_keys,
        min_reports=LINK_MIN_REPORTS,
        min_share=LINK_MIN_SHARE,
        min_site_share=LINK_MIN_SITE_SHARE,
        site_matcher=site_matcher,
        site_cutoff=calibrated_cutoff("max"),
    )


def box_name_table(firm_keys: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """The names of every box and its dominant registration number: firm_key, product_code, mfr_n, reg_no_dom."""
    boxes = counts.merge(firm_keys, on="mfr_n")
    boxes = boxes[boxes.product_code != ""]
    dominant = (
        boxes[boxes.source == MANUFACTURER_REPORT]
        .groupby([*BOX, "reg_no"])
        .n.sum()
        .reset_index()
        .sort_values("n", ascending=False)
        .drop_duplicates(BOX)
        .rename(columns={"reg_no": "reg_no_dom"})[[*BOX, "reg_no_dom"]]
    )
    return boxes[[*BOX, "mfr_n"]].drop_duplicates().merge(dominant, on=BOX, how="left")


def main() -> None:
    """Build and write the three tables."""
    counts = load_report_counts()
    firm_keys = firm_key_table(counts[["mfr_n", "reg_no", "source", "n"]])
    attach_unanchored_names(firm_keys, counts)

    company_of_site = group_sites_into_companies(firm_keys, counts)
    pd.DataFrame({"site_key": list(company_of_site), "company_key": list(company_of_site.values())}).to_parquet(
        PRED / "site_company.parquet", index=False
    )
    firm_keys["site_key"] = firm_keys.firm_key
    firm_keys["firm_key"] = firm_keys.site_key.map(company_of_site)
    print(
        f"companies: {firm_keys.site_key.nunique():,} site keys -> {firm_keys.firm_key.nunique():,} company keys",
        flush=True,
    )
    firm_keys.to_parquet(PRED / "firm_keys.parquet", index=False)

    box_names = box_name_table(firm_keys, counts)
    box_names.to_parquet(PRED / "box_names.parquet", index=False)
    print(
        f"names {len(firm_keys):,} -> firm keys {firm_keys.firm_key.nunique():,} "
        f"(F: {firm_keys.firm_key.str.startswith('F:').mean():.1%}); "
        f"boxes {box_names[BOX].drop_duplicates().shape[0]:,}"
    )


if __name__ == "__main__":
    main()
