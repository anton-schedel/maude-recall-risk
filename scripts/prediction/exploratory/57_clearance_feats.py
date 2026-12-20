"""Device-month feature family "clear" from clearances.parquet (55), loaded by wl_features.

Per box and month T (clearances visible at the end of T): months since the last clearance (any / 510(k) / PMA design,
process or location supplement; 999 = none), counts in the last 12 / 24 / 60 months (any), ever (any), and per product
code the number of distinct companies with a clearance in the last 24 months (new competitors).

Writes data/prediction/exploratory/feat_cache/clear.parquet

Usage: .venv/bin/python scripts/prediction/exploratory/57_clearance_feats.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pred_rules import FEAT_CACHE_DIR, PRED, day_to_mi  # noqa: E402

CLEARANCES = PRED / "exploratory" / "clearances.parquet"
BOX = ["firm_key", "product_code"]
COUNT_WINDOWS = (12, 24, 60)  # months, columns clr_n12, clr_n24, clr_n60
COMPETITOR_WINDOW = 24  # months
NEVER = 999  # months since the last clearance of a box without one
DESIGN_CHANGE_REASONS = "Design|Process|Location"  # PMA supplements with one of these reasons


def clearance_kinds(clearances: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The three kinds of clearances a "months since" feature is built for, by the name used in the column."""
    is_design_change = (clearances.kind == "pma_supp") & clearances.reason.str.contains(DESIGN_CHANGE_REASONS)
    return {"any": clearances, "510k": clearances[clearances.kind == "510k"], "pmachg": clearances[is_design_change]}


def box_features(box_months: pd.DataFrame, clearances: pd.DataFrame) -> pd.DataFrame:
    """Per box and month: months since the last clearance of each kind, and the counts of all clearances."""
    features = box_months.copy()
    for name, of_kind in clearance_kinds(clearances).items():
        visible = of_kind[[*BOX, "vm"]].sort_values("vm").copy()
        visible["cum"] = visible.groupby(BOX).cumcount() + 1  # clearances of the box visible by that month
        last = pd.merge_asof(box_months, visible, left_on="T", right_on="vm", by=BOX, direction="backward")
        features[f"clr_m_since_{name}"] = (last["T"] - last.vm).fillna(NEVER).to_numpy()
        if name == "any":
            features["clr_ever"] = last.cum.fillna(0).to_numpy()
            for window in COUNT_WINDOWS:
                before_window = pd.merge_asof(
                    box_months.assign(Tw=box_months["T"] - window).sort_values("Tw"),
                    visible,
                    left_on="Tw",
                    right_on="vm",
                    by=BOX,
                    direction="backward",
                )
                n_before = before_window.set_index(["firm_key", "product_code", "T"]).cum.fillna(0)
                features[f"clr_n{window}"] = (
                    features.clr_ever.to_numpy()
                    - n_before.reindex(pd.MultiIndex.from_frame(box_months[[*BOX, "T"]])).to_numpy()
                )
    return features


def competitors(box_months: pd.DataFrame, clearances: pd.DataFrame) -> pd.DataFrame:
    """Per product code and month: distinct companies with a clearance in the code in the last 24 months."""
    cleared = clearances[[*BOX, "vm"]].drop_duplicates()
    months = []
    for T in sorted(box_months["T"].unique()):
        recent = cleared[(cleared.vm <= T) & (cleared.vm > T - COMPETITOR_WINDOW)]
        n_firms = recent.groupby("product_code").firm_key.nunique()
        months.append(n_firms.rename("clr_code_firms24").reset_index().assign(T=T))
    return pd.concat(months)


def main() -> None:
    """Build the family table, write it and print a summary of its columns."""
    box_months = (
        pd.read_parquet(PRED / "panel_D_all.parquet", columns=[*BOX, "T"])
        .drop_duplicates()
        .sort_values("T")
        .reset_index(drop=True)
    )
    clearances = pd.read_parquet(CLEARANCES)
    clearances["vm"] = clearances.day.map(day_to_mi)  # month in which the clearance becomes visible
    features = box_features(box_months, clearances)
    features = features.merge(competitors(box_months, clearances), on=["product_code", "T"], how="left")
    features["clr_code_firms24"] = features.clr_code_firms24.fillna(0)
    features.to_parquet(FEAT_CACHE_DIR / "clear.parquet", index=False)
    print(features.describe().T[["mean", "50%", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
