#!/usr/bin/env python3
"""Box-month counts for modes D (headline), A and B (bounds): box_dev_<mode>.parquet, box_prob_<mode>.parquet."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pred_rules import PRED, Mode, box_rows  # noqa: E402

MODES: tuple[Mode, ...] = ("D", "A", "B")
REPORT_COLUMNS = [
    "mdr_report_key",
    "day_received",
    "day_last",
    "n_suppl",
    "product_code",
    "mfr_n",
    "event_type",
    "problems",
]
BOX = ["firm_key", "product_code"]


def main() -> None:
    """Count the reports of every report file per box and month, once per mode, and write the totals."""
    firm_keys = pd.read_parquet(PRED / "firm_keys.parquet")
    for mode in MODES:
        device_parts: list[pd.DataFrame] = []
        problem_parts: list[pd.DataFrame] = []
        for report_file in sorted((PRED / "reports").glob("*.parquet")):
            device_counts, problem_counts = box_rows(
                pd.read_parquet(report_file, columns=REPORT_COLUMNS), firm_keys, mode
            )
            device_parts.append(device_counts)
            problem_parts.append(problem_counts)
        dev = pd.concat(device_parts).groupby([*BOX, "mi"]).sum().reset_index()
        prob = pd.concat(problem_parts).groupby([*BOX, "problem", "mi"]).n.sum().reset_index()
        dev.to_parquet(PRED / f"box_dev_{mode}.parquet", index=False)
        prob.to_parquet(PRED / f"box_prob_{mode}.parquet", index=False)
        print(
            f"mode {mode}: device boxes {dev[BOX].drop_duplicates().shape[0]:,}, "
            f"problem boxes {prob[[*BOX, 'problem']].drop_duplicates().shape[0]:,}, reports {dev.n.sum():,}",
            flush=True,
        )


if __name__ == "__main__":
    main()
