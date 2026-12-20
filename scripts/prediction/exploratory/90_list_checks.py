"""Checks on the constant list of S for the results chapter (baselines sections 56 and 58), development cohorts only.

Counted per box (site x product code); the rule comparison and the breakdown per owner x product code, the adopted
list entry since 2026-12-14, are in `94_entry_list.py`. The calibration is a property of the model and holds for both.

  1. Simple rules against S: R1 most own recalls in the last 36 months, R2 most reports in the last 12 months, R3 the
     slots of S filled by these rules per side. Coverage at 500 / 1,000 / 2,000 and hit rate of the first K.
  2. Calibration of S: predicted against observed recall rates in ten probability bands per side.
  3. Where the list works: recalls of 2017 + 2018 on the list by recall class, device class, implant, life-sustaining
     and medical specialty (groups by the product codes a recall names), and by the report volume of the site.

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/90_list_checks.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BOX, DEV, MAIN_LIST_SIZE, MODEL_S, Bench, slot_split  # noqa: E402
from pred_rules import FEAT_CACHE_DIR, PRED, ROOT, day_to_mi, mi_to_day  # noqa: E402

PRODUCT_CODE_CLASSIFICATION = ROOT / "data" / "linking" / "product_code_classification.csv"
# sort order of rule R1: most own recalls in 36 months, then the most recent recall, then the report volume
HISTORY_ORDER = (["hist36", "months_since_recall", "vol12"], [False, True, False])
VOLUME_ORDER = (["vol12"], [False])  # sort order of rule R2
COVERAGE_SIZES = (500, 1000, 2000)
FIRST_K = (100, 250, 500, 2000)
CALIBRATION_BANDS = 10
DEVICE_CLASS_NAME = {"1": "device class I", "2": "device class II", "3": "device class III"}
BREAKDOWNS = ("cls", "device class", "implant", "life", "specialty")
TOP_SPECIALTIES = 10
SITE_REPORT_BANDS = ([-1, 10, 100, 1000, 1e9], ["0-10", "11-100", "101-1,000", "over 1,000"])


def cohort(
    bench: Bench, scores: pd.DataFrame, history: pd.DataFrame, year: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(monthly device rows with the ranks of S and of the rules, the recall links of the year, the January list).

    Rank columns: rs (S, on its side), r1 and r2 (rules R1 and R2 over all devices), r3 (R1 on the history side, R2 on
    the no-history side).
    """
    T0 = year * 12
    monthly = scores[(scores.cohort == year) & (scores["T"] >= T0 - 1)].merge(history, on=[*BOX, "T"], how="left")
    monthly["list_mi"] = monthly["T"] + 1
    monthly["rs"] = monthly.groupby(["T", "has_hist"]).p.rank(ascending=False, method="first")

    def rank(columns: list[str], ascending: list[bool], within: list[str]) -> pd.Series:
        return monthly.sort_values(columns, ascending=ascending).groupby(within).cumcount().reindex(monthly.index) + 1

    monthly["r1"] = rank(*HISTORY_ORDER, ["T"])
    monthly["r2"] = rank(*VOLUME_ORDER, ["T"])
    monthly["r3"] = np.where(
        monthly.has_hist, rank(*HISTORY_ORDER, ["T", "has_hist"]), rank(*VOLUME_ORDER, ["T", "has_hist"])
    )
    year_recalls = bench.recall_boxes[
        (bench.recall_boxes.day_init >= mi_to_day(T0)) & (bench.recall_boxes.day_init < mi_to_day(T0 + 12))
    ].copy()
    year_recalls["init_mi"] = year_recalls.day_init.map(day_to_mi)
    january = monthly[monthly["T"] == T0 - 1].merge(
        year_recalls[BOX].drop_duplicates().assign(y=True), on=BOX, how="left"
    )
    january["y"] = january.y.fillna(False).astype(bool)
    return monthly, year_recalls, january


def print_rules(year: int, reached: pd.DataFrame, january: pd.DataFrame) -> None:
    """Section 1: coverage of the reachable recalls and hit rate of the first K, S against the rules."""
    event_has_history = reached.groupby("res_event_number").has_hist.any()

    def coverage(on_list: pd.Series) -> str:
        caught = reached.assign(on=on_list).groupby("res_event_number").on.any()
        return f"{100 * caught.mean():.1f}% (no history {100 * caught[~event_has_history].mean():.1f}%)"

    print(f"\n== {year}: 1. rules against S. Reachable recalls on the list")
    for size in COVERAGE_SIZES:
        n_hist, n_nohist = slot_split(january, size)
        side_slots = np.where(reached.has_hist, n_hist, n_nohist)
        print(
            f"   {size:5d}: S {coverage(reached.rs <= side_slots)} | "
            f"R1 recall history {coverage(reached.r1 <= size)} | "
            f"R2 report volume {coverage(reached.r2 <= size)} | "
            f"R3 sides + rules {coverage(reached.r3 <= side_slots)}"
        )
    n_hist, n_nohist = slot_split(january, MAIN_LIST_SIZE)
    side_slots = np.where(january.has_hist, n_hist, n_nohist)
    on_list = january.rs <= side_slots
    position_s = january.p.where(on_list).rank(ascending=False, method="first")
    position_r3 = (january.r3 / side_slots).where(january.r3 <= side_slots).rank(method="first")
    print(
        "   first K recalled within 12 months: "
        + "; ".join(
            f"{K}: S {100 * january.y[position_s <= K].mean():.1f}%, "
            f"R1 {100 * january.y[january.r1 <= K].mean():.1f}%, "
            f"R2 {100 * january.y[january.r2 <= K].mean():.1f}%, "
            f"R3 {100 * january.y[position_r3 <= K].mean():.1f}%"
            for K in FIRST_K
        )
    )


def print_calibration(year: int, january: pd.DataFrame) -> None:
    """Section 2: predicted against observed recall rate in ten probability bands per side."""
    print(f"== {year}: 2. calibration (predicted / observed % per probability band)")
    for has_history in (True, False):
        side = january[january.has_hist == has_history]
        bands = side.groupby(pd.qcut(side.p, CALIBRATION_BANDS, labels=False, duplicates="drop")).agg(
            pred=("p", "mean"), obs=("y", "mean")
        )
        print(
            f"   {'history' if has_history else 'no history':>10}: "
            f"expected {side.p.sum():.0f}, recalled {int(side.y.sum())}; "
            + ", ".join(
                f"{100 * predicted:.1f}/{100 * observed:.1f}" for predicted, observed in zip(bands.pred, bands.obs)
            )
        )


def attach_device_groups(frame: pd.DataFrame, classification: pd.DataFrame, code_flags: pd.DataFrame) -> pd.DataFrame:
    """Add the groups of the product code: device class, implant, life (life-sustaining), specialty."""
    frame = frame.merge(
        classification[["product_code", "device_class", "medical_specialty"]], on="product_code", how="left"
    ).merge(code_flags[["product_code", "k_implant", "k_life"]], on="product_code", how="left")
    frame["device class"] = frame.device_class.map(DEVICE_CLASS_NAME).fillna("unclassified")
    frame["implant"] = np.where(frame.k_implant.fillna(0) > 0, "implant", "not implant")
    frame["life"] = np.where(frame.k_life.fillna(0) > 0, "life-sustaining", "not life-sustaining")
    frame["specialty"] = frame.medical_specialty.fillna("?")
    return frame


def print_where_it_works(event_boxes: pd.DataFrame, devices: pd.DataFrame) -> None:
    """Section 3: the share of recalls on the list by recall class, device group and report volume of the site.

    Args:
        event_boxes: recall event x box of the development years with reach (the box has a row on the list of the
            month of initiation), on (it is on the list) and T.
        devices: the January lists with y (recalled within 12 months) and on (on the list).
    """
    print("\n== 3. Where the list works (2017 + 2018; constant list of 2,000)")
    recalls = pd.read_parquet(PRED / "recalls.parquet")
    recalls = recalls[(recalls.day_init >= mi_to_day(DEV[0] * 12)) & (recalls.day_init < mi_to_day((DEV[-1] + 1) * 12))]
    per_event = event_boxes.groupby("res_event_number").agg(reach=("reach", "any"), on=("on", "any"))
    # one row per recall and product code it names
    recall_codes = (
        recalls[["res_event_number", "cls", "codes"]]
        .assign(product_code=recalls.codes.fillna("").str.split(";"))
        .explode("product_code")
    )
    recall_codes = recall_codes.merge(per_event, left_on="res_event_number", right_index=True, how="left").fillna(
        {"reach": False, "on": False}
    )
    classification = pd.read_csv(PRODUCT_CODE_CLASSIFICATION, dtype=str).drop_duplicates("product_code")
    code_flags = (
        pd.read_parquet(FEAT_CACHE_DIR / "code.parquet", columns=["product_code", "T", "k_implant", "k_life"])
        .sort_values("T")
        .drop_duplicates("product_code", keep="last")
    )
    recall_codes = attach_device_groups(recall_codes, classification, code_flags)
    devices = attach_device_groups(devices, classification, code_flags)

    n_recalls = recall_codes.res_event_number.nunique()
    print(
        f"all recalls {n_recalls}: reachable {100 * per_event.reach.sum() / n_recalls:.1f}%, "
        f"on the list {100 * per_event.on.sum() / n_recalls:.1f}%"
    )
    top_specialties = recall_codes.groupby("specialty").res_event_number.nunique().nlargest(TOP_SPECIALTIES).index
    for breakdown in BREAKDOWNS:
        rows = []
        for group, group_recalls in recall_codes.groupby(breakdown):
            if breakdown == "specialty" and group not in top_specialties:
                continue
            events = (
                group_recalls.groupby("res_event_number").agg(reach=("reach", "any"), on=("on", "any")).astype(bool)
            )
            row = {
                breakdown: group,
                "recalls": len(events),
                "reachable %": 100 * events.reach.mean(),
                "on list, of all %": 100 * events.on.mean(),
                "of reachable %": 100 * events.on[events.reach].mean(),
            }
            if breakdown != "cls":
                group_devices = devices[devices[breakdown] == group]
                row.update(
                    {
                        "listed": int(group_devices.on.sum()),
                        "listed recalled %": 100 * group_devices.y[group_devices.on].mean()
                        if group_devices.on.any()
                        else np.nan,
                        "base rate %": 100 * group_devices.y.mean(),
                    }
                )
            rows.append(row)
        print("\n" + pd.DataFrame(rows).sort_values("recalls", ascending=False).round(1).to_string(index=False))

    site_reports = pd.read_parquet(FEAT_CACHE_DIR / "company.parquet", columns=["firm_key", "T", "co_reports12"])
    by_site = event_boxes.merge(site_reports, on=["firm_key", "T"], how="left")
    bins, labels = SITE_REPORT_BANDS
    by_site["band"] = pd.cut(by_site.co_reports12.fillna(0), bins, labels=labels)
    print("\nby reports of the site in the last 12 months (recalls with a device link only):")
    for band, band_recalls in by_site.groupby("band", observed=True):
        events = band_recalls.groupby("res_event_number").agg(reach=("reach", "any"), on=("on", "any")).astype(bool)
        print(
            f"   {band:>10}: recalls {len(events)}, reachable {100 * events.reach.mean():.1f}%, "
            f"on the list {100 * events.on.mean():.1f}%"
        )


def main() -> None:
    """Print the three checks for the development cohorts."""
    pd.set_option("display.width", 250)
    bench = Bench()
    scores = bench.scores(MODEL_S)
    history = bench.rows[[*BOX, "T", "hist36", "months_since_recall"]]
    event_boxes, devices = [], []
    for year in DEV:
        monthly, year_recalls, january = cohort(bench, scores, history, year)
        reached = year_recalls.merge(monthly, left_on=[*BOX, "init_mi"], right_on=[*BOX, "list_mi"])
        print_rules(year, reached, january)
        print_calibration(year, january)

        n_hist, n_nohist = slot_split(january, MAIN_LIST_SIZE)
        on_list = january.rs <= np.where(january.has_hist, n_hist, n_nohist)
        # every recall link of the year, also those without a row on the list (reach = False)
        links = year_recalls.merge(
            monthly[[*BOX, "list_mi", "rs", "has_hist"]],
            left_on=[*BOX, "init_mi"],
            right_on=[*BOX, "list_mi"],
            how="left",
        )
        links["reach"] = links.rs.notna()
        links["on"] = links.rs <= np.where(links.has_hist.fillna(False).astype(bool), n_hist, n_nohist)
        event_boxes.append(links.assign(T=links.init_mi - 1))
        devices.append(january.assign(on=on_list))
    print_where_it_works(pd.concat(event_boxes), pd.concat(devices))


if __name__ == "__main__":
    main()
