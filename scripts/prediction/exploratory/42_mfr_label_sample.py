"""EXPLORATORY (step A2): label sample for distilling the manufacturer-narrative reader.

40,000 manufacturer narratives (text kind "mfr", visible under rule D) of reports received up to 2016 (training era;
the report stream starts 2013-01), at most 30 per device box, firm name tokens masked. LLM labels by
36_mfr_llm_labels.py, then a small model learns them.

Writes data/prediction/exploratory/mfr_label_sample.parquet

Usage: .venv/bin/python scripts/prediction/exploratory/42_mfr_label_sample.py
"""

import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pred_rules import PRED, Day  # noqa: E402

OUT = PRED / "exploratory" / "mfr_label_sample.parquet"
RECEIVED_FROM: Day = date(2011, 1, 1).toordinal()
RECEIVED_BEFORE: Day = date(2017, 1, 1).toordinal()
BOX = ["firm_key", "product_code"]
MIN_TEXT_LENGTH = 40  # shorter narratives are left out
FILE_SHARE = 0.25  # share of the narratives of each report file that is drawn first
MAX_PER_BOX = 30
SAMPLE_SIZE = 40000
MAX_TEXT_LENGTH = 3000  # characters kept of a masked narrative
FIRM_TOKEN = r"[A-Za-z0-9]{4,}"  # a part of the firm name that is masked


def mask(text: str, firm: str | None) -> str:
    """Replace every part of the firm name of four or more letters or digits by [FIRM], longest part first."""
    for token in sorted(set(re.findall(FIRM_TOKEN, firm or "")), key=len, reverse=True):
        text = re.sub(re.escape(token), "[FIRM]", text, flags=re.IGNORECASE)
    return text


def narratives_of_file(report_file: Path, firm_keys: pd.DataFrame) -> pd.DataFrame | None:
    """A quarter of the manufacturer narratives of one report file, one row per report; None if the file has no
    report of the period."""
    reports = pd.read_parquet(report_file, columns=["mdr_report_key", "day_received", "product_code", "mfr_n"])
    in_period = (reports.day_received >= RECEIVED_FROM) & (reports.day_received < RECEIVED_BEFORE)
    reports = reports[in_period & (reports.product_code != "")].merge(firm_keys, on="mfr_n")
    if not len(reports):
        return None
    texts = pd.read_parquet(PRED / "texts" / report_file.name, columns=["mdr_report_key", "kind", "day", "text"])
    texts = texts[(texts.kind == "mfr") & texts.mdr_report_key.isin(set(reports.mdr_report_key))]
    # one narrative per report: its entries joined, visible from the day of the last entry
    texts = texts.groupby("mdr_report_key").agg(day=("day", "max"), text=("text", " ".join)).reset_index()
    texts = texts[(texts.day < RECEIVED_BEFORE) & (texts.text.str.strip().str.len() >= MIN_TEXT_LENGTH)]
    return reports.merge(texts, on="mdr_report_key").sample(frac=FILE_SHARE, random_state=0)


def main() -> None:
    """Draw the sample, mask the firm names and write it."""
    firm_keys = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]]
    parts: list[pd.DataFrame] = []
    for report_file in sorted((PRED / "reports").glob("*.parquet")):
        narratives = narratives_of_file(report_file, firm_keys)
        if narratives is not None:
            parts.append(narratives)
    drawn = pd.concat(parts)
    drawn = drawn.sample(frac=1, random_state=1).groupby(BOX).head(MAX_PER_BOX)
    sample = drawn.sample(min(SAMPLE_SIZE, len(drawn)), random_state=2).copy()
    sample["text"] = [mask(text, firm)[:MAX_TEXT_LENGTH] for text, firm in zip(sample.text, sample.mfr_n)]
    sample["item_id"] = [f"m{i:06d}" for i in range(len(sample))]
    sample[["item_id", *BOX, "mdr_report_key", "day", "text"]].to_parquet(OUT, index=False)
    print(
        f"label sample {len(sample):,} narratives over {sample[BOX].drop_duplicates().shape[0]:,} devices, "
        f"{sample.product_code.nunique():,} product codes",
        flush=True,
    )


if __name__ == "__main__":
    main()
