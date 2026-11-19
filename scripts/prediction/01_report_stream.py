#!/usr/bin/env python3
"""Report stream (spec S3): one slim row per MAUDE report + its text entries dated by rule D.

Reads the 268 frozen quarterly zips one at a time (parallel workers), writes per-file parquet to
data/prediction/reports/ and data/prediction/texts/; resumable (existing outputs are skipped).
Usage: .venv/bin/python scripts/prediction/01_report_stream.py [workers=4]"""
import io
import json
import sys
import zipfile
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "linking"))
from pred_rules import FREEZE, PRED, mdy_dates, report_days, version_texts  # noqa: E402
from rules import norm_firm  # noqa: E402


def one(z):
    name = z.name.replace(".json.zip", "")
    out_r, out_t = PRED / "reports" / f"{name}.parquet", PRED / "texts" / f"{name}.parquet"
    if out_r.exists() and out_t.exists():
        return name, None
    with zipfile.ZipFile(z) as zf, zf.open(zf.namelist()[0]) as fh:
        R = json.load(io.TextIOWrapper(fh, encoding="utf-8"))["results"]
    rows, texts, log = [], [], {"records": len(R), "no_receipt": 0, "followup_flag_without_dates": 0}
    for r in R:
        days = report_days(r)
        if days["receipt"] is None:
            log["no_receipt"] += 1
            continue
        n_suppl = len([d for d in mdy_dates(r.get("suppl_dates_fda_received")) if d >= days["receipt"]])
        if n_suppl == 0 and "Followup" in (r.get("type_of_report") or []):
            log["followup_flag_without_dates"] += 1
        dev = (r.get("device") or [{}])[0]
        key = str(r.get("mdr_report_key"))
        try:
            noe = int(r.get("noe_summarized") or 0)
        except ValueError:
            noe = 0
        rows.append({"mdr_report_key": key, "day_received": days["receipt"], "day_last": days["last"], "n_suppl": n_suppl,
                     "product_code": (dev.get("device_report_product_code") or "").strip().upper(),
                     "reg_no": (r.get("report_number") or "").split("-")[0].strip(),
                     "mfr_n": norm_firm(dev.get("manufacturer_d_name") or ""),
                     "source": r.get("report_source_code") or "", "event_type": r.get("event_type") or "",
                     "problems": "|".join(p for p in (r.get("product_problems") or []) if p),
                     "remedial": "|".join(p for p in (r.get("remedial_action") or []) if p), "noe": noe})
        for v in version_texts(r):
            texts.append({"mdr_report_key": key, **v})
    out_r.parent.mkdir(parents=True, exist_ok=True); out_t.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_r, index=False)
    pd.DataFrame(texts).to_parquet(out_t, index=False, compression="zstd")
    return name, log


if __name__ == "__main__":
    files = sorted((FREEZE / "raw_bulk" / "event").glob("*.json.zip"))
    logs = {}
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        for i, (name, log) in enumerate(p.imap_unordered(one, files), 1):
            if log:
                logs[name] = log
            if i % 20 == 0:
                print(f"{i}/{len(files)}", flush=True)
    old = json.loads((PRED / "reports_log.json").read_text()) if (PRED / "reports_log.json").exists() else {}
    old.update(logs)
    (PRED / "reports_log.json").write_text(json.dumps(old, indent=1))
    tot = {k: sum(v[k] for v in old.values()) for k in ("records", "no_receipt", "followup_flag_without_dates")}
    print("done", len(files), tot)
