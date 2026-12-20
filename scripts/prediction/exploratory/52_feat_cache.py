"""Feature families of the recall list, cached per device-month.

One table per family, keyed by firm_key, product_code, T (2013-07 .. 2020-12) or by the company / the product code
alone; every feature is visible before month T (time convention: `wl_features.py`). Families:
  extra     MAUDE fields the count features do not use (24_extra_fields): shares over [T-12, T), rule D visibility
  insp      FDA inspections, 483 citations, warning letters of the company (FDA Data Dashboard, 180-day embargo)
  mfr       distilled manufacturer-narrative reader (43): counts and means over 12 months, rise of the last 6 months
  text      cross-fitted precursor text scores (18_text_crossfit, copied)
  code      product-code level: openFDA classification (device class, implant, life-sustaining, third-party review,
            summary malfunction reporting eligibility, specialty), recalls of the code public in [T-60, T) and firms
            recalled, companies with reports in the code over 12 months, code report volume 12 months
  company   company level: product codes with reports over 12 months, company reports 12 / 60 months, recalls of the
            company in OTHER codes public in the last 60 months, months since the company's first report
  long      device level, long windows: reports 36 / 60 months, deaths / injuries 36 months, yearly slope over 3 years,
            months since the device's first report
The families `clear` (57) and `rhist` (58) have their own scripts. Removed 2026-11-09: `contag` and `emerg` (future
information in their inputs, baselines section 35).

Writes data/prediction/exploratory/feat_cache/<family>.parquet.

Usage: .venv/bin/python scripts/prediction/exploratory/52_feat_cache.py [family ...]   (default: all)"""

import json
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pred_rules import (  # noqa: E402
    EXTERNAL_DIR,
    FEAT_CACHE_DIR,
    PRED,
    SITE_KEY_PREFIX,
    VAL_END_MI,
    MonthIndex,
    day_to_mi,
    mi_to_day,
)

EXPLORATORY = PRED / "exploratory"
INSPECTIONS = EXTERNAL_DIR / "fda_dashboard_2026-10-25"
CLASSIFICATION_ZIP = EXTERNAL_DIR / "openfda_2026-10-12" / "device-classification-0001-of-0001.json.zip"
BOX = ["firm_key", "product_code"]
FIRST_T: MonthIndex = 2013 * 12 + 6  # the tables hold the months FIRST_T .. LAST_T
LAST_T: MonthIndex = VAL_END_MI
GRID_START: MonthIndex = 2008 * 12  # months [GRID_START, GRID_END) are kept in the running totals
GRID_END: MonthIndex = VAL_END_MI + 1
DAYS_PER_MONTH = 30.44
UNDEFINED = -1  # value of a share or a mean when there is no report to compute it from
# family extra: the 0/1 columns of 24_extra_fields.py whose share over 12 months becomes a feature
EXTRA_FLAGS = [
    "fda_req",
    "src_foreign",
    "src_consumer",
    "src_hp",
    "src_userfac",
    "src_voluntary",
    "rep_us",
    "occ_physician",
    "occ_patient",
    "op_lay",
    "returned",
    "evaluated",
    "reprocessed",
    "out_hosp",
    "out_reqint",
    "out_lifethr",
    "out_disab",
]
REPORT_COLUMNS = ["mdr_report_key", "day_received", "day_last", "n_suppl", "product_code", "mfr_n"]
# family insp
EMBARGO_DAYS = 180  # an inspection or action is used only this long after its date
INSPECTION_WINDOW_DAYS = 730
# family mfr: the labels of the distilled manufacturer reader (43_mfr_distill.py)
MFR_LABELS = ["confirmed", "confirmed_cause", "manufacturing", "beyond", "action"]
# family code: the classification columns that are kept
CODE_COLUMNS = ["product_code", "k_class", "k_implant", "k_life", "k_third", "k_vmsr", "k_specialty"]


class MonthlyTotals:
    """Running monthly totals of some columns per key, on a dense month grid."""

    def __init__(self, table: pd.DataFrame, keys: list[str], columns: list[str]) -> None:
        """Sum `columns` of `table` per key and month (column mi) and keep the running totals."""
        numbered = table[keys].drop_duplicates().reset_index(drop=True)
        numbered["_i"] = np.arange(len(numbered))
        monthly = table.groupby([*keys, "mi"])[columns].sum().reset_index().merge(numbered, on=keys)
        monthly = monthly[(monthly.mi >= GRID_START) & (monthly.mi < GRID_END)]
        grid = np.zeros((len(numbered), GRID_END - GRID_START + 1, len(columns)), dtype=np.float32)
        grid[monthly._i.to_numpy(), monthly.mi.to_numpy() - GRID_START + 1, :] = monthly[columns].to_numpy()
        self._cumulative = grid.cumsum(axis=1)
        self.keys = numbered.drop(columns="_i")  # one row per key, in the row order of the totals

    def window(self, T: MonthIndex, first: int, end: int) -> np.ndarray:
        """Sums over the months [T + first, T + end), one row per key and one column per summed column."""
        return self._cumulative[:, T + end - GRID_START] - self._cumulative[:, max(T + first - GRID_START, 0)]


def save(family: str, table: pd.DataFrame) -> None:
    """Write the table of a family and print its size."""
    table.to_parquet(FEAT_CACHE_DIR / f"{family}.parquet", index=False)
    n_features = len([column for column in table.columns if column not in (*BOX, "T")])
    print(f"{family}: {len(table):,} rows, {n_features} features", flush=True)


def family_extra() -> None:
    """MAUDE fields the count features do not use: share of the reports of the last 12 months per flag."""
    reports = pd.concat(
        [pd.read_parquet(path, columns=REPORT_COLUMNS) for path in sorted((PRED / "reports").glob("*.parquet"))]
    )
    reports = reports.merge(pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]], on="mfr_n")
    reports = reports[reports.product_code != ""]
    # rule D: a report without follow-up counts at receipt, else at its last follow-up
    visible_day = reports.day_received.where(reports.n_suppl == 0, reports.day_last)
    month_of_day = {day: day_to_mi(day) for day in np.unique(visible_day)}
    reports["mi"] = visible_day.map(month_of_day).astype(int)
    reports = reports[(reports.mi >= GRID_START) & (reports.mi < GRID_END)][["mdr_report_key", *BOX, "mi"]]
    flags = pd.concat(
        [
            pd.read_parquet(path, columns=["mdr_report_key", *EXTRA_FLAGS])
            for path in sorted((EXPLORATORY / "extra_fields").glob("*.parquet"))
        ]
    ).drop_duplicates("mdr_report_key")
    reports = reports.merge(flags, on="mdr_report_key")
    reports["n"] = 1
    totals = MonthlyTotals(reports, BOX, ["n", *EXTRA_FLAGS])
    months: list[pd.DataFrame] = []
    for T in range(FIRST_T, LAST_T + 1):
        last_year = totals.window(T, -12, 0)
        n_reports = last_year[:, 0]
        table = totals.keys.copy()
        with np.errstate(invalid="ignore", divide="ignore"):
            for i, flag in enumerate(EXTRA_FLAGS):
                table["x_" + flag] = np.where(n_reports > 0, last_year[:, 1 + i] / n_reports, UNDEFINED)
        table["T"] = T
        months.append(table[n_reports > 0])
    save("extra", pd.concat(months))


def family_insp() -> None:
    """FDA inspections, 483 citations and warning letters of the company, known after the embargo."""
    site_company = pd.read_parquet(PRED / "site_company.parquet")
    company_of_fei: dict[str, str] = {}
    for site_key, company_key in zip(site_company.site_key, site_company.company_key):
        if site_key.startswith(SITE_KEY_PREFIX) and site_key[2:].lstrip("0"):
            company_of_fei.setdefault(site_key[2:].lstrip("0"), company_key)

    def company(fei: pd.Series) -> pd.Series:
        return fei.astype(str).str.lstrip("0").map(company_of_fei)

    def to_day(dates: pd.Series) -> pd.Series:
        """Day ordinal of each date; missing where the date cannot be read."""
        return pd.to_datetime(dates, errors="coerce").map(lambda date: date.toordinal() if pd.notna(date) else np.nan)

    inspections = pd.read_excel(INSPECTIONS / "inspections_classifications.xlsx")
    inspections = inspections[inspections["Product Type"].astype(str).str.contains("Device")]
    inspections["company"] = company(inspections["FEI Number"])
    inspections["end"] = to_day(inspections["Inspection End Date"])
    inspections["oai"] = inspections.Classification.astype(str).str.contains("OAI")  # official action indicated
    inspections["cited"] = inspections["Posted Citations"].astype(str).eq("Yes")
    inspections = (
        inspections.dropna(subset=["company", "end"])
        .groupby(["company", "Inspection ID"])
        .agg(end=("end", "first"), oai=("oai", "any"), cited=("cited", "any"))
        .reset_index()
    )
    actions = pd.read_excel(INSPECTIONS / "compliance_actions.xlsx")
    actions = actions[actions["Product Type"].astype(str).str.contains("Device")]
    actions["company"] = company(actions["FEI Number"])
    actions["day"] = to_day(actions["Action Taken Date"])
    actions = actions.dropna(subset=["company", "day"])

    months: list[pd.DataFrame] = []
    for T in range(FIRST_T, LAST_T + 1):
        list_day = mi_to_day(T)
        known = inspections[inspections.end < list_day - EMBARGO_DAYS]
        recent = known[known.end >= list_day - EMBARGO_DAYS - INSPECTION_WINDOW_DAYS]
        table = recent.groupby("company").agg(
            i_insp24=("end", "size"), i_oai24=("oai", "sum"), i_cited24=("cited", "sum")
        )
        since_inspection = (list_day - known.groupby("company").end.max()) / DAYS_PER_MONTH
        table = table.join(since_inspection.rename("i_m_since_insp"), how="outer")
        since_citation = (list_day - known[known.cited].groupby("company").end.max()) / DAYS_PER_MONTH
        table = table.join(since_citation.rename("i_m_since_cited"), how="outer")
        known_actions = actions[actions.day < list_day - EMBARGO_DAYS]
        recent_actions = known_actions[known_actions.day >= list_day - EMBARGO_DAYS - INSPECTION_WINDOW_DAYS]
        table = table.join(recent_actions.groupby("company").size().rename("i_wl24"), how="outer")
        table["T"] = T
        months.append(table.reset_index().rename(columns={"index": "company", "company": "company"}))
    save("insp", pd.concat(months).rename(columns={"company": "firm_key"}))  # company level: merged on firm_key, T


def family_mfr() -> None:
    """Distilled manufacturer reader (43): per label the 12-month count and mean, and the rise of the last 6 months
    against the two years before."""
    scored = pd.read_parquet(EXPLORATORY / "mfr_scores.parquet")
    scored["n"] = 1.0
    for label in MFR_LABELS:
        scored[label] = scored["p_" + label].astype(np.float32)
    totals = MonthlyTotals(scored, BOX, ["n", *MFR_LABELS])
    del scored
    months: list[pd.DataFrame] = []
    for T in range(FIRST_T, LAST_T + 1):
        last_6, before, last_12 = totals.window(T, -6, 0), totals.window(T, -30, -6), totals.window(T, -12, 0)
        table = totals.keys.copy()
        with np.errstate(invalid="ignore", divide="ignore"):
            for i, label in enumerate(MFR_LABELS):
                table[f"a_{label}_n12"] = last_12[:, 1 + i]
                table[f"a_{label}_mean12"] = np.where(last_12[:, 0] > 0, last_12[:, 1 + i] / last_12[:, 0], UNDEFINED)
                mean_6 = np.where(last_6[:, 0] > 0, last_6[:, 1 + i] / last_6[:, 0], np.nan)
                mean_before = np.where(before[:, 0] > 0, before[:, 1 + i] / before[:, 0], np.nan)
                table[f"a_{label}_rise"] = np.nan_to_num((mean_6 + 0.01) / (mean_before + 0.01), nan=UNDEFINED)
        table["T"] = T
        months.append(table[last_12[:, 0] > 0])
    save("mfr", pd.concat(months))


def family_text() -> None:
    """Cross-fitted precursor text scores (18_text_crossfit), copied for the months of the tables."""
    scores = pd.read_parquet(EXPLORATORY / "text_crossfit_devmonth.parquet")
    save("text", scores[(scores["T"] >= FIRST_T) & (scores["T"] <= LAST_T)])


def family_code() -> None:
    """Product-code level: the openFDA classification, the recalls and the reports of the code."""
    with zipfile.ZipFile(CLASSIFICATION_ZIP) as archive, archive.open(archive.namelist()[0]) as raw:
        classification = pd.DataFrame(json.load(raw)["results"])
    classification = classification.drop_duplicates("product_code").assign(
        k_class=lambda frame: pd.to_numeric(frame.device_class, errors="coerce").fillna(0),
        k_implant=lambda frame: frame.implant_flag.eq("Y").astype(int),
        k_life=lambda frame: frame.life_sustain_support_flag.eq("Y").astype(int),
        k_third=lambda frame: frame.third_party_flag.eq("Y").astype(int),
        k_vmsr=lambda frame: frame.summary_malfunction_reporting.eq("Eligible").astype(int),
        k_specialty=lambda frame: frame.medical_specialty.astype("category").cat.codes,
    )[CODE_COLUMNS]
    recalls = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_public"])
    recall_boxes = pd.read_parquet(PRED / "recall_boxes.parquet").merge(recalls, on="res_event_number")
    recall_boxes["mi"] = recall_boxes.day_public.map(day_to_mi)
    recall_boxes["one"] = 1.0
    code_recalls = MonthlyTotals(
        recall_boxes.drop_duplicates(["res_event_number", "product_code"]), ["product_code"], ["one"]
    )
    box_counts = pd.read_parquet(PRED / "box_dev_D.parquet")
    code_reports = MonthlyTotals(box_counts, ["product_code"], ["n"])
    reporting_firms = box_counts[box_counts.n > 0][["product_code", "firm_key", "mi"]]
    months: list[pd.DataFrame] = []
    for T in range(FIRST_T, LAST_T + 1):
        recalled = code_recalls.keys.copy()
        recalled["k_code_recalls60"] = code_recalls.window(T, -60, 0)[:, 0]
        recalled["k_code_recalls12"] = code_recalls.window(T, -12, 0)[:, 0]
        reported = code_reports.keys.copy()
        reported["k_code_reports12"] = code_reports.window(T, -12, 0)[:, 0]
        n_firms = (
            reporting_firms[(reporting_firms.mi >= T - 12) & (reporting_firms.mi < T)]
            .groupby("product_code")
            .firm_key.nunique()
            .rename("k_code_firms12")
        )
        table = reported.merge(recalled, on="product_code", how="outer").merge(
            n_firms.reset_index(), on="product_code", how="left"
        )
        table["T"] = T
        months.append(table)
    table = pd.concat(months).merge(classification, on="product_code", how="left").fillna(0)
    table["k_code_recall_per_firm"] = table.k_code_recalls60 / (table.k_code_firms12 + 1)
    save("code", table)  # product-code level: merged on product_code, T


def family_company() -> None:
    """Company level: reports, product codes and age of the company; also writes the company's recalls per month."""
    box_counts = pd.read_parquet(PRED / "box_dev_D.parquet")
    company_reports = MonthlyTotals(box_counts, ["firm_key"], ["n"])
    first_report = box_counts[box_counts.n > 0].groupby("firm_key").mi.min()
    recalls = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_public"])
    recall_boxes = pd.read_parquet(PRED / "recall_boxes.parquet").merge(recalls, on="res_event_number")
    recall_boxes["mi"] = recall_boxes.day_public.map(day_to_mi)
    months: list[pd.DataFrame] = []
    for T in range(FIRST_T, LAST_T + 1):
        table = company_reports.keys.copy()
        table["co_reports12"] = company_reports.window(T, -12, 0)[:, 0]
        table["co_reports60"] = company_reports.window(T, -60, 0)[:, 0]
        last_year = box_counts[(box_counts.mi >= T - 12) & (box_counts.mi < T) & (box_counts.n > 0)]
        table["co_codes12"] = table.firm_key.map(last_year.groupby("firm_key").product_code.nunique()).fillna(0)
        table["co_age"] = (T - table.firm_key.map(first_report)).clip(lower=0).fillna(0)
        table["T"] = T
        months.append(table[table.co_reports60 > 0])
    # recalls of the company in OTHER product codes need the device's code: the raw recalls public in [T-60, T) are
    # written here and counted per device by wl_features.py
    recalls_by_month = []
    for T in range(FIRST_T, LAST_T + 1):
        public = recall_boxes[(recall_boxes.mi < T) & (recall_boxes.mi >= T - 60)]
        recalls_by_month.append(public[["firm_key", "product_code", "res_event_number", "mi"]].assign(T=T))
    save("company", pd.concat(months))  # company level
    pd.concat(recalls_by_month).to_parquet(FEAT_CACHE_DIR / "company_recalls_raw.parquet", index=False)


def family_long() -> None:
    """Device level, long windows: reports and harm over 36 / 60 months, the trend over 3 years, the device's age."""
    box_counts = pd.read_parquet(PRED / "box_dev_D.parquet")
    totals = MonthlyTotals(box_counts, BOX, ["n", "n_death", "n_injury"])
    first_report = box_counts[box_counts.n > 0].groupby(BOX).mi.min().rename("first").reset_index()
    months: list[pd.DataFrame] = []
    for T in range(FIRST_T, LAST_T + 1):
        table = totals.keys.copy()
        last_36, last_60 = totals.window(T, -36, 0), totals.window(T, -60, 0)
        year_1 = totals.window(T, -12, 0)[:, 0]  # reports of the last year, the year before, and the one before that
        year_2 = totals.window(T, -24, -12)[:, 0]
        year_3 = totals.window(T, -36, -24)[:, 0]
        table["l_n36"], table["l_n60"] = last_36[:, 0], last_60[:, 0]
        table["l_death36"], table["l_injury36"] = last_36[:, 1], last_36[:, 2]
        table["l_slope3y"] = (year_1 - year_3) / 2
        table["l_ratio_y1_y2"] = (year_1 + 1) / (year_2 + 1)
        table["T"] = T
        months.append(table[last_60[:, 0] > 0])
    table = pd.concat(months).merge(first_report, on=BOX, how="left")
    table["l_age"] = (table["T"] - table["first"]).clip(lower=0)
    save("long", table.drop(columns="first"))


def main() -> None:
    """Build the families named on the command line (default: all)."""
    families: dict[str, Callable[[], None]] = {
        "extra": family_extra,
        "insp": family_insp,
        "mfr": family_mfr,
        "text": family_text,
        "code": family_code,
        "company": family_company,
        "long": family_long,
    }
    FEAT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for family in sys.argv[1:] or list(families):
        families[family]()


if __name__ == "__main__":
    main()
