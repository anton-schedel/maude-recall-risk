#!/usr/bin/env python3
"""Frozen bulk pull (openFDA bulk downloads, no API pagination).

Freeze design (decided 2026-08-31 with the user):
- device/event: all quarterly partitions 2013q1+ downloaded and kept as the
  raw frozen snapshot (all device types). 2013 start = 24-mo lookback for
  2018+ recalls + the 2013+ sensitivity window.
- ONE working view is built in the same pass, as streamable JSONL:
    event_all/       every record (all device types), full original records.
  (Per-scope views, e.g. infusion, are built later on demand by rescanning
  local files; in-scope counts are still logged per partition for stats.)
- device/recall + device/enforcement: frozen whole (single bulk files).

Resumable: partitions with existing view outputs are skipped; existing zips
are not re-downloaded. freeze_manifest.jsonl records per file: url, sha256,
bytes, record counts, kept counts + the openFDA export_date per endpoint.

Output layout: data/freeze/2026-08-31/
  raw_bulk/event/<quarter>-<part>.json.zip
  raw_bulk/device-recall.json.zip
  raw_bulk/device-enforcement.json.zip
  filtered/event_all/<quarter>-<part>.jsonl.gz
  freeze_manifest.jsonl
"""
import gzip
import hashlib
import io
import json
import pathlib
import time
import urllib.request
import zipfile

FREEZE_DATE = "2026-08-31"
CODES = {"FRN", "QFG", "OYC", "LZG", "LKK", "MEA", "MEB", "LZH",
         "QJY", "MRH", "LDR", "OPP", "FIH", "LZF"}
YEARS = set(range(2013, 2027))

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "freeze" / FREEZE_DATE
RAW_EV = BASE / "raw_bulk" / "event"
VIEW_ALL = BASE / "filtered" / "event_all"
for p in (RAW_EV, VIEW_ALL):
    p.mkdir(parents=True, exist_ok=True)
MANIFEST = BASE / "freeze_manifest.jsonl"


def log_manifest(entry):
    with open(MANIFEST, "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def download(url, dest, tries=5):
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    tmp = dest.with_suffix(dest.suffix + ".part")
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "thesis-freeze/1.0"})
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as out:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp.rename(dest)
            return "downloaded"
        except Exception as e:
            print(f"  retry {i+1} {url}: {e}", flush=True)
            time.sleep(10 * (i + 1))
    raise RuntimeError(f"download failed: {url}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def in_scope(rec):
    for d in rec.get("device") or []:
        if (d.get("device_report_product_code") or "").strip().upper() in CODES:
            return True
    return False


def quarter_of(url):
    parts = url.rstrip("/").split("/")
    return parts[-2], parts[-1].replace(".json.zip", "")


def main():
    with urllib.request.urlopen("https://api.fda.gov/download.json", timeout=120) as r:
        dl = json.load(r)["results"]["device"]

    log_manifest({"type": "freeze_header", "freeze_date": FREEZE_DATE,
                  "codes": sorted(CODES), "years": [min(YEARS), max(YEARS)],
                  "views": ["event_all"],
                  "export_dates": {ep: dl[ep].get("export_date")
                                   for ep in ("event", "recall", "enforcement")}})

    for ep in ("recall", "enforcement"):
        url = dl[ep]["partitions"][0]["file"]
        dest = BASE / "raw_bulk" / f"device-{ep}.json.zip"
        status = download(url, dest)
        log_manifest({"type": ep, "file": url, "status": status,
                      "sha256": sha256(dest), "bytes": dest.stat().st_size})
        print(f"{ep}: {status} {dest.stat().st_size/1e6:.0f} MB", flush=True)

    parts = [p["file"] for p in dl["event"]["partitions"]
             if any(f"/{y}q" in p["file"] for y in YEARS)]
    parts.sort()
    print(f"event partitions selected: {len(parts)}", flush=True)

    tot_all = tot_inf = 0
    for i, url in enumerate(parts):
        q, name = quarter_of(url)
        raw = RAW_EV / f"{q}-{name}.json.zip"
        out_all = VIEW_ALL / f"{q}-{name}.jsonl.gz"
        if out_all.exists():
            continue
        status = download(url, raw)
        digest = sha256(raw)
        with zipfile.ZipFile(raw) as zf:
            with zf.open(zf.namelist()[0]) as fh:
                data = json.load(io.TextIOWrapper(fh, encoding="utf-8"))
        results = data.get("results", [])
        n, kept = len(results), 0
        tmp_all = out_all.with_suffix(".tmp")
        with gzip.open(tmp_all, "wt", encoding="utf-8") as ga:
            for rec in results:
                ga.write(json.dumps(rec, separators=(",", ":")) + "\n")
                if in_scope(rec):
                    kept += 1
        tmp_all.rename(out_all)
        del data, results
        tot_all += n
        tot_inf += kept
        log_manifest({"type": "event_partition", "file": url, "status": status,
                      "sha256": digest, "bytes": raw.stat().st_size,
                      "records": n, "kept_in_scope": kept})
        print(f"[{i+1}/{len(parts)}] {q}-{name}: {n:,} records, in-scope {kept:,} "
              f"(totals all {tot_all:,} / infusion {tot_inf:,})", flush=True)

    print(f"DONE. This run: all {tot_all:,}, infusion {tot_inf:,}", flush=True)
    print(f"Manifest: {MANIFEST}", flush=True)


if __name__ == "__main__":
    main()
