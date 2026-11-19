#!/usr/bin/env python3
"""Build a compact report index from the frozen corpus (stdlib only).

One row per MAUDE report with only the fields needed for deterministic
identifier matching (no narratives):
  mdr_report_key, date_received (YYYYMMDD), event_type,
  product_code, pma_pmn (normalized; PMA supplement suffix S### stripped),
  udi (GTIN-14: right-aligned, zero-padded from GTIN-8/12/13, or parsed from
  udi_public "(01)..."), reg_no (first segment of report_number = reporter's
  FDA registration number), mfr (normalized manufacturer name), brand, model,
  catalog, lot (normalized), n_devices

Normalization: upper-case, strip, collapse whitespace; pma/model/catalog
additionally drop all non-alphanumerics. Multi-device reports contribute the
FIRST device (device[0]); n_devices records how many there were.

Output: data/linking/report_index/<partition>.csv.gz   (~20-30 min)
"""
import csv
import gzip
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = sorted((ROOT / "data" / "freeze" / "2026-08-31" / "filtered" / "event_all").glob("*.jsonl.gz"))
OUT = ROOT / "data" / "linking" / "report_index"
OUT.mkdir(parents=True, exist_ok=True)

NON_ALNUM = re.compile(r"[^A-Z0-9]")
WS = re.compile(r"\s+")
EMPTY = {"", "N/A", "NA", "UNK", "UNKNOWN", "*", "NONE"}

def norm_text(s):
    s = WS.sub(" ", (s or "").upper().strip())
    return "" if s in EMPTY else s

def norm_id(s):
    s = NON_ALNUM.sub("", (s or "").upper())
    return "" if s in EMPTY else s

COLS = ["mdr_report_key", "date_received", "event_type", "product_code",
        "pma_pmn", "udi", "reg_no", "mfr", "brand", "model", "catalog", "lot", "n_devices"]
PMA_SUPP = re.compile(r"^(P\d{6})S\d+$")

def norm_pma(s):
    v = norm_id(s)
    m = PMA_SUPP.match(v)
    return m.group(1) if m else v

def reg_no(report_number):
    seg = (report_number or "").split("-")[0].strip()
    return seg if seg.isdigit() and 5 <= len(seg) <= 12 else ""
GTIN14 = re.compile(r"(?<!\d)(\d{14})(?!\d)")

def norm_udi(udi_di, udi_public):
    """GTIN-14 normalization: (01) AI from udi_public wins; else udi_di digits
    right-aligned/zero-padded to 14 (GTIN-8/12/13 -> 14; longer -> last 14)."""
    m = re.search(r"\(01\)(\d{14})", udi_public or "")
    if m:
        return m.group(1)
    d = re.sub(r"\D", "", udi_di or "")
    if len(d) in (8, 12, 13, 14):
        return d.zfill(14)
    if len(d) > 14:
        return d[-14:].zfill(14) if d.strip("0") else ""
    m = GTIN14.search(udi_public or "")
    return m.group(1) if m else ""

total = 0
for i, path in enumerate(SRC):
    dest = OUT / (path.name.replace(".jsonl.gz", ".csv.gz"))
    if dest.exists():
        continue
    tmp = dest.with_suffix(".tmp")
    with gzip.open(path, "rt", encoding="utf-8") as fh, \
         gzip.open(tmp, "wt", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        w.writerow(COLS)
        for line in fh:
            r = json.loads(line)
            devs = r.get("device") or [{}]
            d = devs[0]
            w.writerow([
                r.get("mdr_report_key", ""),
                (r.get("date_received") or "")[:8],
                (r.get("event_type") or "")[:12],
                norm_id(d.get("device_report_product_code")),
                norm_pma(r.get("pma_pmn_number")),
                norm_udi(d.get("udi_di"), d.get("udi_public")),
                reg_no(r.get("report_number")),
                norm_text(d.get("manufacturer_d_name")),
                norm_text(d.get("brand_name"))[:80],
                norm_id(d.get("model_number"))[:40],
                norm_id(d.get("catalog_number"))[:40],
                norm_id(d.get("lot_number"))[:40],
                len(devs),
            ])
            total += 1
    tmp.rename(dest)
    if i % 20 == 0:
        print(f"[{i+1}/{len(SRC)}] {path.name} rows so far {total:,}", flush=True)
print(f"DONE {total:,} rows -> {OUT}", flush=True)
