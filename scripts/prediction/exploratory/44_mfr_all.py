"""EXPLORATORY (step A3, laptop): every manufacturer narrative of a report with a device box.

Narratives visible (rule D: the last follow-up that carries manufacturer text) up to 2020-12 (report stream from
2013-01; test years untouched), firm tokens masked as in 42_mfr_label_sample, truncated to 1,200 characters (the
reader sees 256 tokens). Input for the distilled reader on the server (43_mfr_distill).

Writes data/prediction/exploratory/mfr_all.parquet (mdr_report_key, firm_key, product_code, mi, text), streamed per
file.

Usage: .venv/bin/python scripts/prediction/exploratory/44_mfr_all.py
"""

import re
import sys
from datetime import date
from functools import cache
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pred_rules import PRED, Day, day_to_mi  # noqa: E402

OUT = PRED / "exploratory" / "mfr_all.parquet"
VISIBLE_FROM: Day = date(2011, 1, 1).toordinal()
VISIBLE_BEFORE: Day = date(2021, 1, 1).toordinal()
MIN_TEXT_LENGTH = 40  # shorter narratives are left out
MASKED_LENGTH = 3000  # characters of a narrative that are masked
MAX_TEXT_LENGTH = 1200  # characters kept after masking
FIRM_TOKEN = r"[A-Za-z0-9]{4,}"  # a part of the firm name that is masked
OUTPUT_COLUMNS = ["mdr_report_key", "firm_key", "product_code", "mi", "text"]


@cache
def firm_pattern(firm: str | None) -> re.Pattern[str] | None:
    """Pattern that finds every part of the firm name of four or more letters or digits, longest part first; None if
    the name has no such part."""
    tokens = sorted(set(re.findall(FIRM_TOKEN, firm or "")), key=len, reverse=True)
    return re.compile("|".join(re.escape(token) for token in tokens), flags=re.IGNORECASE) if tokens else None


def mask(text: str, firm: str | None) -> str:
    """Replace the parts of the firm name in the text by [FIRM]."""
    pattern = firm_pattern(firm)
    return pattern.sub("[FIRM]", text) if pattern is not None else text


def narratives_of_file(report_file: Path, firm_keys: pd.DataFrame) -> pd.DataFrame | None:
    """The masked manufacturer narratives of one report file, one row per report; None if it has none."""
    reports = pd.read_parquet(report_file, columns=["mdr_report_key", "product_code", "mfr_n"])
    reports = reports[reports.product_code != ""].merge(firm_keys, on="mfr_n")
    texts = pd.read_parquet(PRED / "texts" / report_file.name, columns=["mdr_report_key", "kind", "day", "text"])
    texts = texts[(texts.kind == "mfr") & texts.mdr_report_key.isin(set(reports.mdr_report_key))]
    if not len(texts):
        return None
    # one narrative per report: its entries joined, visible from the day of the last entry
    texts = texts.groupby("mdr_report_key").agg(day=("day", "max"), text=("text", " ".join)).reset_index()
    is_visible = (texts.day >= VISIBLE_FROM) & (texts.day < VISIBLE_BEFORE)
    texts = texts[is_visible & (texts.text.str.strip().str.len() >= MIN_TEXT_LENGTH)]
    narratives = reports.merge(texts, on="mdr_report_key")
    if not len(narratives):
        return None
    narratives["mi"] = narratives.day.map(day_to_mi).astype("int32")
    narratives["text"] = [
        mask(text[:MASKED_LENGTH], firm)[:MAX_TEXT_LENGTH] for text, firm in zip(narratives.text, narratives.mfr_n)
    ]
    return narratives[OUTPUT_COLUMNS]


def main() -> None:
    """Write the narratives of every report file into one parquet file, one file at a time."""
    firm_keys = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]]
    writer, n_narratives = None, 0
    for report_file in sorted((PRED / "reports").glob("*.parquet")):
        narratives = narratives_of_file(report_file, firm_keys)
        if narratives is None:
            continue
        table = pa.Table.from_pandas(narratives, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(OUT, table.schema, compression="zstd")
        writer.write_table(table)
        n_narratives += len(narratives)
    if writer is not None:
        writer.close()
    print(f"manufacturer narratives up to 2020 with a device box: {n_narratives:,}", flush=True)


if __name__ == "__main__":
    main()
