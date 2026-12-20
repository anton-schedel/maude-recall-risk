"""The recall-to-box table every script reads: recall_boxes.parquet (baselines sections 81 to 84).

`03_recall_stream.py` ties a recall to boxes (site key x product code) of its own product codes by FEI, else by the
best firm name, and writes recall_boxes_names.parquet. For a firm with several sites this can hit the wrong one
(Medtronic's insulin pump recalls were tied to "Medtronic Diabetes", the reports sit under "Medtronic MiniMed"). Here a
recall also gets the boxes its device identifiers name. Such a box is added (via = "identifier") when all three hold:
  - the box has the same registered owner as the recall (`owners.py`, `reglist.recall_owner`),
  - its product code is one the recall names,
  - at least MIN_REPORTS distinct reports in it match the recall through the linking tiers T1-T3 (UDI, lot / serial
    token, catalog or model family, brand, premarket number; candidate table of the linking study, no judge) and were
    received before the list date of the month of initiation.
All evidence is older than the recall's initiation, so the link can be used from the day the recall is public.

Tested and left out: boxes under another product code (they break the unit firm x product code; section 82).
Limits: owner of the listings of 2013 and 2026; at most 5,000 reports per recall and sub-tier in the candidate table;
recalls initiated before 2013 are not in it and keep the table by names.

Run after 02, 03 and `owners.py`, before 05 and the feature scripts.
Writes bench/identifier_boxes.parquet (every candidate box with its properties; about 20 minutes, one pass over all
reports) and data/prediction/recall_boxes.parquet.

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/idboxes.py [cached]
       cached: take the stored identifier_boxes.parquet and only write recall_boxes.parquet
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import reglist  # noqa: E402
from pred_rules import BENCH_DIR, CAND, PRED, day_to_mi, mi_to_day  # noqa: E402

BOX = ["firm_key", "product_code"]
RECALL_BOX = ["res_event_number", *BOX]
IDENTIFIER_BOXES = BENCH_DIR / "identifier_boxes.parquet"
BOX_OWNER = BENCH_DIR / "box_owner.parquet"  # written by owners.py
RECALL_BOXES_BY_NAME = PRED / "recall_boxes_names.parquet"  # written by 03_recall_stream.py
CANDIDATE_TABLE = CAND / "candidate_table.parquet"
MIN_REPORTS = 3
TIERS = ["T1", "T2", "T3"]


def _identifier_matches(recalls: pd.DataFrame) -> pd.DataFrame:
    """Report-recall matches of the tiers T1-T3 received before the list date: res_event_number, subtier,
    mdr_report_key, day, list_day."""
    matches = pd.read_parquet(
        CANDIDATE_TABLE,
        columns=["res_event_number", "subtier", "mdr_report_key", "day"],
        filters=[("tier", "in", TIERS)],
    )
    matches = matches.merge(recalls[["res_event_number", "list_day"]], on="res_event_number")
    return matches[matches.day < matches.list_day]


def _boxes_of_reports(report_keys: set[str]) -> pd.DataFrame:
    """The box of each of the given reports: mdr_report_key, firm_key, product_code (one pass over all reports)."""
    parts: list[pd.DataFrame] = []
    for path in sorted((PRED / "reports").glob("*.parquet")):
        reports = pd.read_parquet(path, columns=["mdr_report_key", "product_code", "mfr_n"])
        reports["mdr_report_key"] = reports.mdr_report_key.astype(str)
        parts.append(reports[reports.mdr_report_key.isin(report_keys)])
    reports = pd.concat(parts).drop_duplicates("mdr_report_key")
    firm_keys = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]].drop_duplicates("mfr_n")
    return reports.merge(firm_keys, on="mfr_n")[["mdr_report_key", *BOX]]


def candidates() -> pd.DataFrame:
    """Boxes with at least MIN_REPORTS identifier-matched reports of a recall that the table by names does not tie
    to it. Written to bench/identifier_boxes.parquet.

    Returns:
        res_event_number, firm_key, product_code, n_reports, subtiers, owner, rowner (owner of the recall), same_owner,
        same_key (the table by names ties the recall to this company key under another code), code_named (the recall
        names the box's product code).
    """
    recalls = pd.read_parquet(PRED / "recalls.parquet")
    recalls["rowner"] = reglist.recall_owner(recalls)
    recalls["list_day"] = recalls.day_init.map(day_to_mi).map(mi_to_day)  # first day of the month of initiation

    matches = _identifier_matches(recalls)
    matches = matches.merge(_boxes_of_reports(set(matches.mdr_report_key)), on="mdr_report_key")
    matches = matches[matches.product_code.fillna("") != ""]
    boxes = (
        matches.drop_duplicates([*RECALL_BOX, "mdr_report_key"])
        .groupby(RECALL_BOX)
        .size()
        .rename("n_reports")
        .reset_index()
    )
    subtiers = (
        matches[[*RECALL_BOX, "subtier"]]
        .drop_duplicates()
        .sort_values("subtier")
        .groupby(RECALL_BOX)
        .subtier.agg("|".join)
        .rename("subtiers")
        .reset_index()
    )
    boxes = boxes[boxes.n_reports >= MIN_REPORTS].merge(subtiers, on=RECALL_BOX)

    by_name = pd.read_parquet(RECALL_BOXES_BY_NAME)
    tied_boxes = set(zip(by_name.res_event_number, by_name.firm_key, by_name.product_code))
    tied_keys = set(zip(by_name.res_event_number, by_name.firm_key))
    boxes = boxes[[link not in tied_boxes for link in zip(boxes.res_event_number, boxes.firm_key, boxes.product_code)]]
    boxes = boxes.merge(pd.read_parquet(BOX_OWNER)[[*BOX, "owner"]], on=BOX, how="left").merge(
        recalls[["res_event_number", "rowner", "codes"]], on="res_event_number"
    )
    boxes["same_owner"] = (
        boxes.owner.notna() & boxes.rowner.notna() & (boxes.owner.astype(str) == boxes.rowner.astype(str))
    )
    boxes["same_key"] = [link in tied_keys for link in zip(boxes.res_event_number, boxes.firm_key)]
    boxes["code_named"] = [code in str(codes).split(";") for code, codes in zip(boxes.product_code, boxes.codes)]
    boxes = boxes.drop(columns="codes")
    boxes.to_parquet(IDENTIFIER_BOXES, index=False)
    return boxes


def main() -> None:
    """Add the identifier boxes to the table by names and write recall_boxes.parquet."""
    candidate_boxes = pd.read_parquet(IDENTIFIER_BOXES) if "cached" in sys.argv[1:] else candidates()
    by_name = pd.read_parquet(RECALL_BOXES_BY_NAME)
    added = candidate_boxes[candidate_boxes.same_owner & candidate_boxes.code_named][RECALL_BOX].assign(
        via="identifier"
    )
    recall_boxes = pd.concat([by_name, added[by_name.columns]], ignore_index=True)
    assert not recall_boxes.duplicated(RECALL_BOX).any()
    recall_boxes.to_parquet(PRED / "recall_boxes.parquet", index=False)
    print(
        f"candidate boxes {len(candidate_boxes):,} for {candidate_boxes.res_event_number.nunique():,} recalls; "
        f"added (same owner, code named by the recall) {len(added):,} "
        f"for {added.res_event_number.nunique():,} recalls; "
        f"recall_boxes.parquet {len(by_name):,} -> {len(recall_boxes):,} rows; "
        f"recalls tied to a box {by_name.res_event_number.nunique():,} -> {recall_boxes.res_event_number.nunique():,}"
    )


if __name__ == "__main__":
    main()
