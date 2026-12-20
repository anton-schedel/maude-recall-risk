#!/usr/bin/env python3
"""Report stream (spec S3): one slim row per MAUDE report + its text entries dated by rule D.

Reads the 268 frozen quarterly zips one at a time (parallel workers), writes per-file parquet to
data/prediction/reports/ and data/prediction/texts/; resumable (existing outputs are skipped).

Usage: .venv/bin/python scripts/prediction/01_report_stream.py [workers=4]
"""

import io
import json
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "linking"))
from pred_rules import FREEZE, PRED, Day, Record, mdy_dates, report_days, version_texts  # noqa: E402
from rules import norm_firm  # noqa: E402

type FileLog = dict[str, int]  # counts of one file, keys as in LOG_COUNTS

EVENT_ZIPS = FREEZE / "raw_bulk" / "event"
REPORTS = PRED / "reports"
TEXTS = PRED / "texts"
RUN_LOG = PRED / "reports_log.json"
DEFAULT_WORKERS = 4
PROGRESS_EVERY = 20  # print one progress line per this many finished files
LOG_COUNTS = ("records", "no_receipt", "followup_flag_without_dates")


def summarized_events(record: Record) -> int:
    """Field noe_summarized (number of events a summary report stands for); 0 if missing or not a number."""
    try:
        return int(record.get("noe_summarized") or 0)
    except ValueError:
        return 0


def report_row(record: Record, key: str, receipt: Day, last: Day | None, n_suppl: int) -> dict[str, object]:
    """The slim row of one report."""
    device = (record.get("device") or [{}])[0]
    return {
        "mdr_report_key": key,
        "day_received": receipt,
        "day_last": last,
        "n_suppl": n_suppl,
        "product_code": (device.get("device_report_product_code") or "").strip().upper(),
        "reg_no": (record.get("report_number") or "").split("-")[0].strip(),
        "mfr_n": norm_firm(device.get("manufacturer_d_name") or ""),
        "source": record.get("report_source_code") or "",
        "event_type": record.get("event_type") or "",
        "problems": "|".join(code for code in (record.get("product_problems") or []) if code),
        "remedial": "|".join(action for action in (record.get("remedial_action") or []) if action),
        "noe": summarized_events(record),
    }


def extract_file(zip_path: Path) -> tuple[str, FileLog | None]:
    """Write the report rows and text entries of one quarterly zip.

    Returns (file name, counts of the file); the counts are None if both outputs existed and the file was skipped.
    """
    name = zip_path.name.replace(".json.zip", "")
    reports_out, texts_out = REPORTS / f"{name}.parquet", TEXTS / f"{name}.parquet"
    if reports_out.exists() and texts_out.exists():
        return name, None
    with zipfile.ZipFile(zip_path) as archive, archive.open(archive.namelist()[0]) as raw:
        records = json.load(io.TextIOWrapper(raw, encoding="utf-8"))["results"]

    rows, texts = [], []
    log: FileLog = {"records": len(records), "no_receipt": 0, "followup_flag_without_dates": 0}
    for record in records:
        days = report_days(record)
        receipt = days["receipt"]
        if receipt is None:
            log["no_receipt"] += 1
            continue
        n_suppl = len([day for day in mdy_dates(record.get("suppl_dates_fda_received")) if day >= receipt])
        if n_suppl == 0 and "Followup" in (record.get("type_of_report") or []):
            log["followup_flag_without_dates"] += 1
        key = str(record.get("mdr_report_key"))
        rows.append(report_row(record, key, receipt, days["last"], n_suppl))
        for version in version_texts(record):
            texts.append({"mdr_report_key": key, **version})

    reports_out.parent.mkdir(parents=True, exist_ok=True)
    texts_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(reports_out, index=False)
    pd.DataFrame(texts).to_parquet(texts_out, index=False, compression="zstd")
    return name, log


def main() -> None:
    """Extract every quarterly zip, `workers` files at a time, and update the run log."""
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_WORKERS
    files = sorted(EVENT_ZIPS.glob("*.json.zip"))
    new_logs: dict[str, FileLog] = {}
    with Pool(workers) as pool:
        for done, (name, log) in enumerate(pool.imap_unordered(extract_file, files), 1):
            if log is not None:
                new_logs[name] = log
            if done % PROGRESS_EVERY == 0:
                print(f"{done}/{len(files)}", flush=True)
    logs = json.loads(RUN_LOG.read_text()) if RUN_LOG.exists() else {}
    logs.update(new_logs)
    RUN_LOG.write_text(json.dumps(logs, indent=1))
    totals = {count: sum(file_log[count] for file_log in logs.values()) for count in LOG_COUNTS}
    print("done", len(files), totals)


if __name__ == "__main__":
    main()
