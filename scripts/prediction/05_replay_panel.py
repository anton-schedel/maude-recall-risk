#!/usr/bin/env python3
"""Monthly replay panel 2013-07 .. 2020-12 (training + validation years only; spec S6) for one mode.

Usage: .venv/bin/python scripts/prediction/05_replay_panel.py [D|A|B] [active|all]  (all -> panel_<mode>_all.parquet)
"""

import sys
from pathlib import Path
from typing import cast

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pred_rules import END_DAY, PRED, VAL_END_MI, MonthIndex, assert_not_test, day_to_mi, mi_to_day  # noqa: E402
from replay import KEY, Universe, next_initiation, snapshot  # noqa: E402

PANEL_START_MI: MonthIndex = 2013 * 12 + 6  # 2013-07
PROBLEM_BOX = ["firm_key", "product_code", "problem"]


def load_recall_boxes() -> pd.DataFrame:
    """Recall events per box with their initiation and public day and month."""
    recalls = pd.read_parquet(PRED / "recalls.parquet")
    recall_boxes = pd.read_parquet(PRED / "recall_boxes.parquet").merge(
        recalls[["res_event_number", "day_init", "day_public"]], on="res_event_number"
    )
    recall_boxes["init_mi"] = recall_boxes.day_init.map(day_to_mi)
    recall_boxes["public_mi"] = recall_boxes.day_public.map(day_to_mi)
    return recall_boxes


def main() -> None:
    """Build the snapshot of every month and write the panel."""
    mode = sys.argv[1] if len(sys.argv) > 1 else "D"
    universe = cast(Universe, sys.argv[2] if len(sys.argv) > 2 else "active")
    suffix = "" if universe == "active" else f"_{universe}"

    dev = pd.read_parquet(PRED / f"box_dev_{mode}.parquet")
    prob = pd.read_parquet(PRED / f"box_prob_{mode}.parquet")
    recall_boxes = load_recall_boxes()
    months = range(PANEL_START_MI, VAL_END_MI + 1)
    assert_not_test(max(months))

    snapshots: list[pd.DataFrame] = []
    for T in months:
        month_rows = snapshot(T, dev, prob, recall_boxes, universe=universe)
        month_rows = month_rows.merge(next_initiation(T, recall_boxes), on=KEY, how="left")
        snapshots.append(month_rows)
        if T % 12 == 0:
            print(f"{T // 12}: {len(month_rows):,} active problem boxes", flush=True)
    panel = pd.concat(snapshots, ignore_index=True)
    panel["censor_days"] = END_DAY - panel["T"].map(mi_to_day)
    panel.to_parquet(PRED / f"panel_{mode}{suffix}.parquet", index=False)
    print(
        f"panel {mode}{suffix}: {len(panel):,} box-months, "
        f"{panel[PROBLEM_BOX].drop_duplicates().shape[0]:,} problem boxes"
    )


if __name__ == "__main__":
    main()
