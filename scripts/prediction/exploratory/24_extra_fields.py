"""EXPLORATORY (P1, supervisor 2026-10-21 point 1): MAUDE fields not used by the count models, one slim row per report.
Reads the 268 frozen event files (filtered/event_all, same reports as 01_report_stream) in parallel and writes
data/prediction/exploratory/extra_fields/<file>.parquet. Visibility is decided later (52_feat_cache, family extra): every field here is taken
from the LATEST version of the report, so it counts at the receipt day if the report has no follow-up, else at its last
follow-up (rule D for problem codes, applied to all extra fields).
Not extracted on purpose: remedial_action and removal_correction_number (86.5% of "Recall" reports follow a recall of the
same device; the field can be set in a follow-up: echo marker, leaks the future).
Usage: .venv/bin/python scripts/prediction/exploratory/24_extra_fields.py [workers=6]"""
import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "prediction"))
from pred_rules import FREEZE, PRED, report_days, ymd_to_day  # noqa: E402

OUT = PRED / "exploratory" / "extra_fields"
# MAUDE patient outcome: long labels and one-letter codes (D death, L life threatening, H hospitalization, S disability,
# R required intervention, C congenital anomaly, O other)
OUTCOME = {"hosp": ("HOSPITALIZATION", "H"), "reqint": ("REQUIRED INTERVENTION", "R"), "lifethr": ("LIFE THREATENING", "L"),
           "disab": ("DISABILITY", "S")}


def norm_id(s):
    s = "".join(ch for ch in str(s or "").upper() if ch.isalnum())
    return "" if s in ("", "NA", "NI", "UNK", "UNKNOWN", "NONE", "ASKU", "NASK") else s


def one(path):
    out = OUT / (path.name.replace(".jsonl.gz", ".parquet"))
    if out.exists():
        return path.name, 0
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            days = report_days(r)
            if days["receipt"] is None:
                continue
            dev = (r.get("device") or [{}])[0]
            outs = {o.strip().upper() for p in (r.get("patient") or []) for o in (p.get("sequence_number_outcome") or []) if o}
            src = " ".join(r.get("source_type") or []).upper()
            ev = ymd_to_day(r.get("date_of_event"))
            texts = {t.get("text_type_code") for t in (r.get("mdr_text") or [])}
            row = {"mdr_report_key": str(r.get("mdr_report_key")),
                   "fda_req": int((r.get("mfr_report_type") or "") == "FDA Requested"),
                   "src_foreign": int("FOREIG" in src), "src_consumer": int("CONSUMER" in src),
                   "src_hp": int("HEALTH PROF" in src), "src_lit": int("LITERATURE" in src), "src_study": int("STUDY" in src),
                   "src_userfac": int((r.get("report_source_code") or "").startswith("User Facility")),
                   "src_voluntary": int((r.get("report_source_code") or "").startswith("Voluntary")),
                   "rep_us": int((r.get("reporter_country_code") or "") == "US"),
                   "occ_physician": int((r.get("reporter_occupation_code") or "") == "PHYSICIAN"),
                   "occ_patient": int((r.get("reporter_occupation_code") or "") == "PATIENT"),
                   "op_lay": int("LAY USER" in (dev.get("device_operator") or "").upper()),
                   "returned": int("RETURNED" in (dev.get("device_availability") or "").upper()),
                   "evaluated": int((dev.get("device_evaluated_by_manufacturer") or "") == "Y"),
                   "mfr_narr": int("Additional Manufacturer Narrative" in texts),
                   "reprocessed": int((r.get("reprocessed_and_reused_flag") or "") == "Y"),
                   "lag_days": (days["receipt"] - ev) if ev is not None and 0 <= days["receipt"] - ev <= 3650 else -1,
                   "lot": norm_id(dev.get("lot_number")), "model": norm_id(dev.get("model_number"))}
            for k, (lab, code) in OUTCOME.items():
                row["out_" + k] = int(lab in outs or code in outs)
            rows.append(row)
    pd.DataFrame(rows).to_parquet(out, index=False)
    return path.name, len(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted((FREEZE / "filtered" / "event_all").glob("*.jsonl.gz"))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        for i, (name, n) in enumerate(pool.imap_unordered(one, files)):
            if i % 20 == 0:
                print(f"[{i + 1}/{len(files)}] {name} {n:,}", flush=True)
    print("DONE", flush=True)
