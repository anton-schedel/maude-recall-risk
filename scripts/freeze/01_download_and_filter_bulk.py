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
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Literal, NamedTuple

type Record = dict[str, Any]  # one openFDA record, or one line of the manifest
type DownloadStatus = Literal["cached", "downloaded"]

FREEZE_DATE = "2026-08-31"
INFUSION_PRODUCT_CODES = {
    "FRN",
    "QFG",
    "OYC",
    "LZG",
    "LKK",
    "MEA",
    "MEB",
    "LZH",
    "QJY",
    "MRH",
    "LDR",
    "OPP",
    "FIH",
    "LZF",
}
YEARS = set(range(2013, 2027))

DOWNLOAD_INDEX_URL = "https://api.fda.gov/download.json"
USER_AGENT = "thesis-freeze/1.0"
CHUNK_BYTES = 1 << 20
DOWNLOAD_TRIES = 5
DOWNLOAD_TIMEOUT_SECONDS = 300
INDEX_TIMEOUT_SECONDS = 120
RETRY_WAIT_SECONDS = 10  # multiplied by the number of the failed try

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "freeze" / FREEZE_DATE
RAW_BULK_DIR = BASE / "raw_bulk"
RAW_EVENT_DIR = RAW_BULK_DIR / "event"
EVENT_VIEW_DIR = BASE / "filtered" / "event_all"
MANIFEST = BASE / "freeze_manifest.jsonl"


class PartitionCounts(NamedTuple):
    """Record counts of one event partition."""

    records: int
    in_scope: int  # records with an infusion product code


def log_manifest(entry: Record) -> None:
    """Append one line to the manifest."""
    with open(MANIFEST, "a") as handle:
        handle.write(json.dumps(entry) + "\n")


def download(url: str, destination: Path, tries: int = DOWNLOAD_TRIES) -> DownloadStatus:
    """Download a file unless it is already there; retry with a growing wait."""
    if destination.exists() and destination.stat().st_size > 0:
        return "cached"
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with (
                urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response,
                open(partial, "wb") as out,
            ):
                while True:
                    chunk = response.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    out.write(chunk)
            partial.rename(destination)
            return "downloaded"
        except Exception as error:
            print(f"  retry {attempt + 1} {url}: {error}", flush=True)
            time.sleep(RETRY_WAIT_SECONDS * (attempt + 1))
    raise RuntimeError(f"download failed: {url}")


def sha256(path: Path) -> str:
    """Checksum of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def in_scope(record: Record) -> bool:
    """Whether any device of the report has an infusion product code."""
    for device in record.get("device") or []:
        if (device.get("device_report_product_code") or "").strip().upper() in INFUSION_PRODUCT_CODES:
            return True
    return False


def quarter_of(url: str) -> tuple[str, str]:
    """Quarter and part name of an event partition, taken from its address."""
    parts = url.rstrip("/").split("/")
    return parts[-2], parts[-1].replace(".json.zip", "")


def read_download_index() -> Record:
    """The openFDA list of bulk files for the device endpoints."""
    with urllib.request.urlopen(DOWNLOAD_INDEX_URL, timeout=INDEX_TIMEOUT_SECONDS) as response:
        return json.load(response)["results"]["device"]


def log_header(download_index: Record) -> None:
    """Write the header line of this run: the freeze settings and the export date of each endpoint."""
    log_manifest(
        {
            "type": "freeze_header",
            "freeze_date": FREEZE_DATE,
            "codes": sorted(INFUSION_PRODUCT_CODES),
            "years": [min(YEARS), max(YEARS)],
            "views": ["event_all"],
            "export_dates": {
                endpoint: download_index[endpoint].get("export_date") for endpoint in ("event", "recall", "enforcement")
            },
        }
    )


def freeze_whole_file(endpoint: str, download_index: Record) -> None:
    """Freeze the single bulk file of the recall or the enforcement endpoint."""
    url = download_index[endpoint]["partitions"][0]["file"]
    destination = RAW_BULK_DIR / f"device-{endpoint}.json.zip"
    status = download(url, destination)
    log_manifest(
        {
            "type": endpoint,
            "file": url,
            "status": status,
            "sha256": sha256(destination),
            "bytes": destination.stat().st_size,
        }
    )
    print(f"{endpoint}: {status} {destination.stat().st_size / 1e6:.0f} MB", flush=True)


def event_partition_urls(download_index: Record) -> list[str]:
    """Addresses of the event partitions of the frozen years, sorted."""
    urls = [
        partition["file"]
        for partition in download_index["event"]["partitions"]
        if any(f"/{year}q" in partition["file"] for year in YEARS)
    ]
    urls.sort()
    return urls


def freeze_event_partition(url: str, raw_zip: Path, view_file: Path) -> PartitionCounts:
    """Download one event partition, write all its records to the working view and log the partition."""
    status = download(url, raw_zip)
    digest = sha256(raw_zip)
    with zipfile.ZipFile(raw_zip) as archive, archive.open(archive.namelist()[0]) as handle:
        data = json.load(io.TextIOWrapper(handle, encoding="utf-8"))
    results = data.get("results", [])
    kept = 0
    temporary = view_file.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as view:
        for record in results:
            view.write(json.dumps(record, separators=(",", ":")) + "\n")
            if in_scope(record):
                kept += 1
    temporary.rename(view_file)
    log_manifest(
        {
            "type": "event_partition",
            "file": url,
            "status": status,
            "sha256": digest,
            "bytes": raw_zip.stat().st_size,
            "records": len(results),
            "kept_in_scope": kept,
        }
    )
    return PartitionCounts(records=len(results), in_scope=kept)


def main() -> None:
    """Freeze the recall and enforcement files and every event partition that is not done yet."""
    for folder in (RAW_EVENT_DIR, EVENT_VIEW_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    download_index = read_download_index()
    log_header(download_index)
    for endpoint in ("recall", "enforcement"):
        freeze_whole_file(endpoint, download_index)

    urls = event_partition_urls(download_index)
    print(f"event partitions selected: {len(urls)}", flush=True)

    total_records = total_in_scope = 0
    for position, url in enumerate(urls):
        quarter, name = quarter_of(url)
        view_file = EVENT_VIEW_DIR / f"{quarter}-{name}.jsonl.gz"
        if view_file.exists():
            continue
        counts = freeze_event_partition(url, RAW_EVENT_DIR / f"{quarter}-{name}.json.zip", view_file)
        total_records += counts.records
        total_in_scope += counts.in_scope
        print(
            f"[{position + 1}/{len(urls)}] {quarter}-{name}: {counts.records:,} records, in-scope {counts.in_scope:,} "
            f"(totals all {total_records:,} / infusion {total_in_scope:,})",
            flush=True,
        )

    print(f"DONE. This run: all {total_records:,}, infusion {total_in_scope:,}", flush=True)
    print(f"Manifest: {MANIFEST}", flush=True)


if __name__ == "__main__":
    main()
