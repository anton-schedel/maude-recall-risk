#!/usr/bin/env python3
"""Recall stream (spec S3, S6): every recall event initiated 2008+ with its public day, mapped onto device boxes.

An event is mapped onto (firm_key, product_code) boxes by pred_rules.map_recall_boxes: the FEI box (= dominant
registration number) if one exists or the FEI site belongs to the box's company, else the single best calibrated
firm-name match within the code. Pre-2013 events serve the history side.

Writes recalls.parquet and recall_boxes_names.parquet. The table every later script reads, recall_boxes.parquet, adds
the sites a recall's device identifiers name and is written by exploratory/idboxes.py (run it after this script).
"""

import io
import json
import sys
import zipfile
from collections import defaultdict
from collections.abc import Mapping
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "linking"))
from pred_rules import (  # noqa: E402
    FREEZE,
    PRED,
    Day,
    Record,
    calibrated_cutoff,
    map_recall_boxes,
    public_day,
    ymd_to_day,
)
from rules import NAME_DECAY_DEFAULT, IdfFirmMatcher  # noqa: E402

START: Day = date(2008, 1, 1).toordinal()  # earlier events are not kept
LABELS_COMPLETE_FROM: Day = date(2013, 1, 1).toordinal()  # the mapped share is also printed for events from here on
UNLABELED = "UNLABELED"  # class of an event without a classification in the enforcement reports


def load_bulk(name: str) -> list[Record]:
    """The records of one frozen bulk file."""
    with zipfile.ZipFile(FREEZE / "raw_bulk" / name) as archive, archive.open(archive.namelist()[0]) as raw:
        return json.load(io.TextIOWrapper(raw, encoding="utf-8"))["results"]


def earliest_day(records: list[Record], field: str) -> Day | None:
    """Earliest valid date of `field` over the records; None if no record has one."""
    return min((day for day in (ymd_to_day(record.get(field)) for record in records) if day), default=None)


def event_row(event: str, records: list[Record], enforcement: Mapping[str | None, Record]) -> dict[str, object] | None:
    """One recall event from its recall records; None if it has no initiation date or was initiated before START.

    `enforcement` holds the enforcement reports by recall number.
    """
    init = earliest_day(records, "event_date_initiated")
    if init is None or init < START:
        return None
    reports = [
        enforcement[record.get("product_res_number")]
        for record in records
        if record.get("product_res_number") in enforcement
    ]
    public, public_source = public_day(
        [ymd_to_day(report.get("report_date")) for report in reports],
        [ymd_to_day(report.get("center_classification_date")) for report in reports],
        earliest_day(records, "event_date_posted"),
        init,
    )
    given_classes: set[str] = {report["classification"] for report in reports if report.get("classification")}
    classes = sorted(given_classes)
    first = records[0]
    return {
        "res_event_number": event,
        "day_init": init,
        "day_public": public,
        "public_source": public_source,
        # the class if all products of the event share it, else all classes joined
        "cls": classes[0] if len(classes) == 1 else ("|".join(classes) or UNLABELED),
        "codes": ";".join(sorted({(record.get("product_code") or "").strip().upper() for record in records} - {""})),
        "fei": (first.get("firm_fei_number") or "").strip(),
        "firm": first.get("recalling_firm") or "",
        "reason": max((record.get("reason_for_recall") or "" for record in records), key=len),
        "root_cause": first.get("root_cause_description") or "",
    }


def recall_events() -> pd.DataFrame:
    """One row per recall event initiated from START on."""
    recall_records = load_bulk("device-recall.json.zip")
    enforcement = {report.get("recall_number"): report for report in load_bulk("device-enforcement.json.zip")}
    records_of_event = defaultdict(list)
    for record in recall_records:
        records_of_event[record.get("res_event_number")].append(record)
    rows = (event_row(event, records, enforcement) for event, records in records_of_event.items())
    return pd.DataFrame([row for row in rows if row is not None])


def main() -> None:
    """Write the recall events and their boxes."""
    recalls = recall_events()
    recalls.to_parquet(PRED / "recalls.parquet", index=False)

    box_names = pd.read_parquet(PRED / "box_names.parquet")
    # FEI box if one exists, else the single best name match in mode "min" (final review C2; no event_keys union)
    matcher = IdfFirmMatcher(sorted(box_names.mfr_n.unique()), mode="min", decay=NAME_DECAY_DEFAULT)
    site_company = pd.read_parquet(PRED / "site_company.parquet")
    recall_boxes = map_recall_boxes(
        recalls,
        box_names,
        matcher,
        calibrated_cutoff("min"),
        site_company=dict(zip(site_company.site_key, site_company.company_key)),
    ).drop_duplicates(["res_event_number", "firm_key", "product_code"])
    # exploratory/idboxes.py completes this table to recall_boxes.parquet
    recall_boxes.to_parquet(PRED / "recall_boxes_names.parquet", index=False)

    mapped = recalls.res_event_number.isin(recall_boxes.res_event_number)
    print(f"events 2008+: {len(recalls):,} (public source: {recalls.public_source.value_counts().to_dict()})")
    print(
        f"mapped onto >= 1 box: {mapped.mean():.1%}; "
        f"2013+: {mapped[recalls.day_init >= LABELS_COMPLETE_FROM].mean():.1%}; "
        f"boxes per mapped event median {recall_boxes.groupby('res_event_number').size().median():.0f}, "
        f"via {recall_boxes.via.value_counts().to_dict()}"
    )


if __name__ == "__main__":
    main()
