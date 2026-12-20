"""Device-month feature family "rhist": details of the device's own recall history, each recall counted from the day
it is public.

Per box and month T: distinct recalls public in the last 36 / 60 / 120 months, months since the last public recall
(999 = none), class of the last recall (1-3, 0 = none), any Class I in the last 60 months, number of product codes the
last recall covered (breadth). Root cause is left out on purpose: the FDA database shows the final cause, often filled
in or updated after the recall became public ("Under Investigation by firm" -> final cause), so it may not have been
known at the list date.

Writes data/prediction/exploratory/feat_cache/rhist.parquet (loaded by wl_features).

Usage: .venv/bin/python scripts/prediction/exploratory/58_rhist_feats.py
"""

import sys
from collections.abc import Sized
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pred_rules import FEAT_CACHE_DIR, PRED, day_to_mi  # noqa: E402

BOX = ["firm_key", "product_code"]
CLASS = {"Class I": 1, "Class II": 2, "Class III": 3}
COUNT_WINDOWS = (36, 60, 120)  # months, columns r_n36, r_n60, r_n120
CLASS_ONE_WINDOW = 60  # months, column r_cls1_60
NEVER = 999  # months since the last recall of a box without one


def most_severe_class(classes: str) -> int:
    """Class number of a recall; a recall listed with two classes ("Class I|Class II") counts with the most severe
    one, 0 = no class given."""
    return min([CLASS[part] for part in classes.split("|") if part in CLASS], default=0)


def breadth(codes: object) -> int:
    """Number of product codes a recall covers; `codes` is a list of codes or their text joined by ";"."""
    if isinstance(codes, Sized) and not isinstance(codes, str):
        return len(codes)
    return len(str(codes).split(";"))


def load_recall_history() -> pd.DataFrame:
    """One row per recall and box in the order they became public, with the running counts of the box.

    Columns: BOX, vm (month the recall became public), cls_n, breadth, cum (recalls of the box public by then), cum1
    (Class I recalls of the box public by then).
    """
    recalls = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_public", "cls", "codes"])
    history = (
        pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", *BOX]]
        .drop_duplicates()
        .merge(recalls, on="res_event_number")
    )
    # public during month m -> in row m (row T = list of the first day of T+1)
    history["vm"] = history.day_public.map(day_to_mi)
    history["cls_n"] = history.cls.astype(str).map(most_severe_class)
    history["breadth"] = history.codes.map(breadth)
    history = history.sort_values("vm")
    history["cum"] = history.groupby(BOX).cumcount() + 1
    history["cum1"] = (history.cls_n == 1).groupby([history.firm_key, history.product_code]).cumsum()
    return history


def main() -> None:
    """Build the family table, write it and print a summary of its columns."""
    box_months = (
        pd.read_parquet(PRED / "panel_D_all.parquet", columns=[*BOX, "T"])
        .drop_duplicates()
        .sort_values("T")
        .reset_index(drop=True)
    )
    history = load_recall_history()
    features = box_months.copy()
    last = pd.merge_asof(
        box_months,
        history[[*BOX, "vm", "cum", "cum1", "cls_n", "breadth"]],
        left_on="T",
        right_on="vm",
        by=BOX,
        direction="backward",
    )
    features["r_m_since_last"] = (last["T"] - last.vm).fillna(NEVER).to_numpy()
    features["r_last_cls"] = last.cls_n.fillna(0).to_numpy()
    features["r_last_breadth"] = last.breadth.fillna(0).to_numpy()
    n_now, n_class_one_now = last.cum.fillna(0).to_numpy(), last.cum1.fillna(0).to_numpy()
    for window in COUNT_WINDOWS:
        before_window = (
            pd.merge_asof(
                box_months.assign(Tw=box_months["T"] - window).sort_values("Tw"),
                history[[*BOX, "vm", "cum", "cum1"]],
                left_on="Tw",
                right_on="vm",
                by=BOX,
                direction="backward",
            )
            .set_index([*BOX, "T"])
            .reindex(pd.MultiIndex.from_frame(box_months[[*BOX, "T"]]))
        )
        features[f"r_n{window}"] = n_now - before_window.cum.fillna(0).to_numpy()
        if window == CLASS_ONE_WINDOW:
            features["r_cls1_60"] = (n_class_one_now - before_window.cum1.fillna(0).to_numpy() > 0).astype(int)
    features.to_parquet(FEAT_CACHE_DIR / "rhist.parquet", index=False)
    print(features.drop(columns=[*BOX, "T"]).describe().T[["mean", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
