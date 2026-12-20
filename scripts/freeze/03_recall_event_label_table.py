#!/usr/bin/env python3
"""Event-level recall label table from the frozen recall + enforcement files.

One row per recall EVENT (res_event_number), all device types:
  res_event_number, event_date_initiated (earliest across product rows),
  classification (event level; if product rows disagree -> most severe,
  flagged), n_product_rows, product_codes, recalling_firm, k_numbers (union),
  root_causes, reason_for_recall (longest), recall_status,
  center_classification_date (earliest).

Outputs:
  data/freeze/2026-08-31/recall_events.csv
  data/freeze/2026-08-31/recall_events_summary.json (events per class per year)
"""

import csv
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, TypedDict

type Record = dict[str, Any]  # one row of the recall or the enforcement file
type EventNumber = str  # res_event_number, or a made-up key for a row without one
type Year = str  # first four characters of event_date_initiated, "?" if there is none

BASE = Path(__file__).resolve().parents[2] / "data" / "freeze" / "2026-08-31"
RAW_BULK_DIR = BASE / "raw_bulk"
OUT_EVENTS = BASE / "recall_events.csv"
OUT_SUMMARY = BASE / "recall_events_summary.json"

SEVERITY = {"Class I": 0, "Class II": 1, "Class III": 2}  # lower is more severe
UNLABELED = "UNLABELED"
NO_EVENT_PREFIX = "NOEVENT::"
MAX_K_NUMBERS = 20
SUMMARY_YEARS = range(2013, 2027)


class Enforcement(TypedDict):
    """What the enforcement file says about one recalled product."""

    classification: str
    center_classification_date: str


class EventRow(TypedDict):
    """One line of recall_events.csv."""

    res_event_number: EventNumber
    event_date_initiated: str  # earliest of the product rows
    classification: str  # most severe class of the product rows
    class_conflict: str  # "Y" if the product rows carry more than one class
    n_product_rows: int
    product_codes: str  # joined with ";"
    recalling_firm: str  # most frequent name
    k_numbers: str  # union, at most 20, joined with ";"
    root_causes: str  # joined with ";"
    recall_status: str  # most frequent status
    center_classification_date: str  # earliest
    reason_for_recall: str  # longest text


def load(name: str) -> list[Record]:
    """Read the records of one frozen bulk file."""
    with zipfile.ZipFile(RAW_BULK_DIR / name) as archive, archive.open(archive.namelist()[0]) as handle:
        return json.load(io.TextIOWrapper(handle, encoding="utf-8"))["results"]


def enforcement_by_recall_number(enforcement: list[Record]) -> dict[str, Enforcement]:
    """Class and classification date of every recalled product, by recall number."""
    by_number: dict[str, Enforcement] = {}
    for record in enforcement:
        recall_number = record.get("recall_number")
        if recall_number:
            by_number[recall_number] = {
                "classification": (record.get("classification") or "").strip(),
                "center_classification_date": record.get("center_classification_date") or "",
            }
    return by_number


def group_by_event(recalls: list[Record]) -> tuple[dict[EventNumber, list[Record]], int]:
    """Product rows of every recall event, and the number of rows without an event number."""
    events: defaultdict[EventNumber, list[Record]] = defaultdict(list)
    rows_without_event_number = 0
    for record in recalls:
        event_number = record.get("res_event_number")
        if not event_number:
            rows_without_event_number += 1
            event_number = f"{NO_EVENT_PREFIX}{record.get('product_res_number') or id(record)}"
        events[event_number].append(record)
    return events, rows_without_event_number


def most_frequent(product_rows: list[Record], column: str) -> str:
    """The most frequent value of a column among the product rows of one event."""
    return Counter(record.get(column) or "" for record in product_rows).most_common(1)[0][0]


def joined_values(product_rows: list[Record], column: str) -> str:
    """The distinct non-empty values of a column, sorted and joined with ";"."""
    return ";".join(sorted({record.get(column) or "" for record in product_rows} - {""}))


def event_row(event_number: EventNumber, product_rows: list[Record], enforcement: dict[str, Enforcement]) -> EventRow:
    """Collapse the product rows of one recall event into one labelled row."""
    classes: set[str] = set()
    classification_dates: list[str] = []
    for record in product_rows:
        match = enforcement.get(record.get("product_res_number"))  # pyright: ignore[reportArgumentType]
        if match and match["classification"]:
            classes.add(match["classification"])
            if match["center_classification_date"]:
                classification_dates.append(match["center_classification_date"])

    known_classes = [name for name in classes if name in SEVERITY]
    if known_classes:
        classification = min(known_classes, key=lambda name: SEVERITY[name])
    elif classes:
        classification = sorted(classes)[0]  # e.g. "Not Yet Classified"
    else:
        classification = UNLABELED

    initiation_dates = sorted(day for day in (record.get("event_date_initiated") for record in product_rows) if day)
    reasons = sorted((record.get("reason_for_recall") or "" for record in product_rows), key=len)
    k_numbers = sorted({number for record in product_rows for number in (record.get("k_numbers") or [])})
    return {
        "res_event_number": event_number,
        "event_date_initiated": initiation_dates[0] if initiation_dates else "",
        "classification": classification,
        "class_conflict": "Y" if len(known_classes) > 1 else "",
        "n_product_rows": len(product_rows),
        "product_codes": joined_values(product_rows, "product_code"),
        "recalling_firm": most_frequent(product_rows, "recalling_firm"),
        "k_numbers": ";".join(k_numbers[:MAX_K_NUMBERS]),
        "root_causes": joined_values(product_rows, "root_cause_description"),
        "recall_status": most_frequent(product_rows, "recall_status"),
        "center_classification_date": sorted(classification_dates)[0] if classification_dates else "",
        "reason_for_recall": reasons[-1] if reasons else "",
    }


def write_events(rows: list[EventRow]) -> None:
    """Write the event table."""
    with open(OUT_EVENTS, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def events_per_year_and_class(rows: list[EventRow]) -> defaultdict[Year, Counter[str]]:
    """Number of events per initiation year and class."""
    per_year: defaultdict[Year, Counter[str]] = defaultdict(Counter)
    for row in rows:
        year = (row["event_date_initiated"] or "?")[:4]
        per_year[year][row["classification"]] += 1
    return per_year


def main() -> None:
    """Build the event table and its summary, and print the counts per year."""
    recalls = load("device-recall.json.zip")
    enforcement = enforcement_by_recall_number(load("device-enforcement.json.zip"))
    events, rows_without_event_number = group_by_event(recalls)

    rows = [event_row(event_number, product_rows, enforcement) for event_number, product_rows in events.items()]
    rows.sort(key=lambda row: row["event_date_initiated"])
    write_events(rows)

    per_year = events_per_year_and_class(rows)
    conflicts = sum(1 for row in rows if row["class_conflict"])
    summary = {
        "total_events": len(rows),
        "total_product_rows": len(recalls),
        "rows_without_event_key": rows_without_event_number,
        "class_conflict_events": conflicts,
        "events_per_year_class": {year: dict(counts) for year, counts in sorted(per_year.items())},
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=1))

    print(
        f"events: {len(rows):,} from {len(recalls):,} product rows "
        f"(ratio {len(recalls) / len(rows):.2f}); class conflicts: {conflicts}"
    )
    class_totals = Counter(row["classification"] for row in rows)
    print("event-level classes:", dict(class_totals.most_common()))
    for year in [str(value) for value in SUMMARY_YEARS]:
        counts = per_year.get(year, {})
        print(
            f"  {year}: I={counts.get('Class I', 0):>4} II={counts.get('Class II', 0):>5} "
            f"III={counts.get('Class III', 0):>3} unlabeled={counts.get('UNLABELED', 0):>4}"
        )
    print(f"-> {OUT_EVENTS}")


if __name__ == "__main__":
    main()
