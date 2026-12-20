"""EXPLORATORY (P1, supervisor 2026-10-21 point 1): MAUDE fields not used by the count models, one slim row per report.

Reads the 268 frozen event files (filtered/event_all, same reports as 01_report_stream) in parallel and writes
data/prediction/exploratory/extra_fields/<file>.parquet; resumable (existing outputs are skipped).

Visibility is decided later (52_feat_cache, family extra): every field here is taken from the LATEST version of the
report, so it counts at the receipt day if the report has no follow-up, else at its last follow-up (rule D for problem
codes, applied to all extra fields).

Not extracted on purpose: remedial_action and removal_correction_number (86.5% of "Recall" reports follow a recall of
the same device; the field can be set in a follow-up: echo marker, leaks the future).

Usage: .venv/bin/python scripts/prediction/exploratory/24_extra_fields.py [workers=6]
"""

import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pred_rules import FREEZE, MFR, PRED, Day, Record, report_days, ymd_to_day  # noqa: E402

type ExtraFields = dict[str, int | str]  # one output row; the columns are listed in `extract_fields`

EVENT_FILES = FREEZE / "filtered" / "event_all"
OUT = PRED / "exploratory" / "extra_fields"
DEFAULT_WORKERS = 6
PROGRESS_EVERY = 20  # print one progress line per this many finished files

# MAUDE patient outcome, column suffix -> (long label, one-letter code). The other codes are not extracted
# (D death, C congenital anomaly, O other).
OUTCOME = {
    "hosp": ("HOSPITALIZATION", "H"),
    "reqint": ("REQUIRED INTERVENTION", "R"),
    "lifethr": ("LIFE THREATENING", "L"),
    "disab": ("DISABILITY", "S"),
}
# identifier values that mean "not given"
EMPTY_IDS = ("", "NA", "NI", "UNK", "UNKNOWN", "NONE", "ASKU", "NASK")
MAX_LAG_DAYS = 3650  # a longer gap between event and receipt is treated as an unknown event date
UNKNOWN_LAG = -1


def norm_id(value: object) -> str:
    """Letters and digits of a lot or model number, in upper case; "" if it is missing or a placeholder."""
    cleaned = "".join(ch for ch in str(value or "").upper() if ch.isalnum())
    return "" if cleaned in EMPTY_IDS else cleaned


def reporting_lag(receipt: Day, event: Day | None) -> int:
    """Days from the event to the receipt of the report; UNKNOWN_LAG if the event date is missing or implausible."""
    if event is not None and 0 <= receipt - event <= MAX_LAG_DAYS:
        return receipt - event
    return UNKNOWN_LAG


def extract_fields(record: Record) -> ExtraFields | None:
    """The extra fields of one report as 0/1 flags and identifiers; None if the report has no valid receipt date."""
    receipt = report_days(record)["receipt"]
    if receipt is None:
        return None
    device = (record.get("device") or [{}])[0]
    outcomes = {
        outcome.strip().upper()
        for patient in (record.get("patient") or [])
        for outcome in (patient.get("sequence_number_outcome") or [])
        if outcome
    }
    sources = " ".join(record.get("source_type") or []).upper()
    source_code = record.get("report_source_code") or ""
    occupation = record.get("reporter_occupation_code") or ""
    text_types = {entry.get("text_type_code") for entry in (record.get("mdr_text") or [])}

    row: ExtraFields = {
        "mdr_report_key": str(record.get("mdr_report_key")),
        "fda_req": int((record.get("mfr_report_type") or "") == "FDA Requested"),
        # field source_type
        "src_foreign": int("FOREIG" in sources),
        "src_consumer": int("CONSUMER" in sources),
        "src_hp": int("HEALTH PROF" in sources),
        "src_lit": int("LITERATURE" in sources),
        "src_study": int("STUDY" in sources),
        # field report_source_code, and the reporter
        "src_userfac": int(source_code.startswith("User Facility")),
        "src_voluntary": int(source_code.startswith("Voluntary")),
        "rep_us": int((record.get("reporter_country_code") or "") == "US"),
        "occ_physician": int(occupation == "PHYSICIAN"),
        "occ_patient": int(occupation == "PATIENT"),
        # the first device of the report
        "op_lay": int("LAY USER" in (device.get("device_operator") or "").upper()),
        "returned": int("RETURNED" in (device.get("device_availability") or "").upper()),
        "evaluated": int((device.get("device_evaluated_by_manufacturer") or "") == "Y"),
        # the report as a whole
        "mfr_narr": int(MFR in text_types),
        "reprocessed": int((record.get("reprocessed_and_reused_flag") or "") == "Y"),
        "lag_days": reporting_lag(receipt, ymd_to_day(record.get("date_of_event"))),
        # identifiers of the first device
        "lot": norm_id(device.get("lot_number")),
        "model": norm_id(device.get("model_number")),
    }
    for suffix, (label, code) in OUTCOME.items():
        row["out_" + suffix] = int(label in outcomes or code in outcomes)
    return row


def extract_file(path: Path) -> tuple[str, int]:
    """Write the extra fields of one event file. Returns (file name, rows written); 0 rows if the output existed."""
    out = OUT / path.name.replace(".jsonl.gz", ".parquet")
    if out.exists():
        return path.name, 0
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            row = extract_fields(json.loads(line))
            if row is not None:
                rows.append(row)
    pd.DataFrame(rows).to_parquet(out, index=False)
    return path.name, len(rows)


def main() -> None:
    """Extract every event file, `workers` files at a time."""
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_WORKERS
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(EVENT_FILES.glob("*.jsonl.gz"))
    with Pool(workers) as pool:
        for done, (name, n_rows) in enumerate(pool.imap_unordered(extract_file, files)):
            if done % PROGRESS_EVERY == 0:
                print(f"[{done + 1}/{len(files)}] {name} {n_rows:,}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
