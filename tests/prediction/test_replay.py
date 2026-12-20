from datetime import date

import pandas as pd

from pred_rules import day_to_mi, mi_to_day
from replay import label_known_at, next_initiation, snapshot

T = 2018 * 12 + 0  # 2018-01


def day(year, month, day_of_month):
    """A date as the day number the pipeline uses."""
    return date(year, month, day_of_month).toordinal()


def tables():
    device_rows = pd.DataFrame(
        {
            "firm_key": ["F:1"] * 3,
            "product_code": ["FRN"] * 3,
            "mi": [T - 13, T - 2, T],
            "n": [5, 10, 99],
            "n_death": [0, 1, 50],
            "n_injury": [0, 0, 0],
        }
    )
    problem_rows = pd.DataFrame(
        {
            "firm_key": ["F:1"] * 3 + ["F:2"],
            "product_code": ["FRN"] * 4,
            "problem": ["Occlusion"] * 3 + ["Occlusion"],
            "mi": [T - 13, T - 2, T, T - 2],
            "n": [2, 4, 99, 4],
        }
    )
    recalls = pd.DataFrame(
        {
            "res_event_number": ["e1", "e2"],
            "firm_key": ["F:1", "F:1"],
            "product_code": ["FRN", "FRN"],
            "day_init": [day(2017, 6, 1), day(2018, 3, 5)],
            "day_public": [day(2018, 2, 1), day(2018, 5, 1)],
        }
    )
    recalls["init_mi"] = recalls.day_init.map(day_to_mi)
    recalls["public_mi"] = recalls.day_public.map(day_to_mi)
    return device_rows, problem_rows, recalls


def test_snapshot_uses_only_months_before_T():
    device_rows, problem_rows, recalls = tables()
    snap = snapshot(T, device_rows, problem_rows, recalls).set_index(["firm_key", "problem"])
    assert snap.loc[("F:1", "Occlusion"), "p12"] == 4  # month T itself (99) is not visible
    assert snap.loc[("F:1", "Occlusion"), "vol12"] == 10
    assert snap.loc[("F:1", "Occlusion"), "death12"] == 1


def test_history_uses_public_date_not_initiation():
    device_rows, problem_rows, recalls = tables()
    snap = snapshot(T, device_rows, problem_rows, recalls).set_index(["firm_key", "problem"])
    # e1 initiated 2017-06 but public only 2018-02: not yet known at 2018-01
    assert snap.loc[("F:1", "Occlusion"), "hist36"] == 0


def test_next_initiation_counts_from_month_start_and_never_backwards():
    _, _, recalls = tables()
    next_recall = next_initiation(T, recalls).set_index("firm_key")
    assert next_recall.loc["F:1", "days_to_next"] == day(2018, 3, 5) - mi_to_day(T)  # e2, not e1 (before T)


def test_inactive_boxes_excluded():
    device_rows, problem_rows, recalls = tables()
    snap = snapshot(T, device_rows, problem_rows, recalls, min_active=5)
    assert len(snap) == 0


def test_training_label_only_counts_recalls_public_by_cutoff():
    # review I2
    recall_boxes = pd.DataFrame(
        {
            "firm_key": ["F:1", "F:2"],
            "product_code": ["FRN", "FRN"],
            "day_init": [day(2017, 11, 1), day(2017, 11, 1)],
            "day_public": [day(2017, 12, 15), day(2018, 2, 1)],
        }
    )
    panel = pd.DataFrame({"firm_key": ["F:1", "F:2"], "product_code": ["FRN", "FRN"], "T": [2017 * 12] * 2})
    labels = label_known_at(panel, recall_boxes, cutoff_day=day(2018, 1, 1), horizon_days=365)
    assert labels.tolist() == [1, 0]


def test_universe_all_keeps_boxes_below_the_activity_threshold():
    device_rows, problem_rows, recalls = tables()
    snap = snapshot(T, device_rows, problem_rows, recalls, universe="all")
    assert ("F:2", "Occlusion") in set(zip(snap.firm_key, snap.problem))  # 4 reports, kept at any threshold
    snap_min5 = snapshot(T, device_rows, problem_rows, recalls, min_active=5, universe="all")
    assert set(zip(snap_min5.firm_key, snap_min5.problem)) >= {("F:1", "Occlusion"), ("F:2", "Occlusion")}


def test_universe_all_adds_device_rows_for_quiet_boxes_and_recall_only_boxes():
    device_rows, problem_rows, recalls = tables()
    recalls_plus = pd.concat(
        [
            recalls,
            pd.DataFrame(
                {
                    "res_event_number": ["e3"],
                    "firm_key": ["F:9"],
                    "product_code": ["LZG"],
                    "day_init": [day(2016, 1, 1)],
                    "day_public": [day(2016, 3, 1)],
                }
            ),
        ],
        ignore_index=True,
    )
    recalls_plus["init_mi"] = recalls_plus.day_init.map(day_to_mi)
    recalls_plus["public_mi"] = recalls_plus.day_public.map(day_to_mi)
    device_rows_plus = pd.concat(
        [
            device_rows,
            pd.DataFrame(
                {
                    "firm_key": ["F:5"],
                    "product_code": ["FRN"],
                    "mi": [T - 20],
                    "n": [1],
                    "n_death": [0],
                    "n_injury": [0],
                }
            ),
        ]
    )
    snap = snapshot(T, device_rows_plus, problem_rows, recalls_plus, universe="all").set_index(
        ["firm_key", "product_code", "problem"]
    )
    assert (
        snap.loc[("F:9", "LZG", ""), "hist36"] == 1 and snap.loc[("F:9", "LZG", ""), "p12"] == 0
    )  # recall only, no reports
    assert ("F:5", "FRN", "") in snap.index  # reports, but not in 12 m
    assert ("F:1", "FRN", "") not in snap.index  # device already has a problem row: no extra row


def test_universe_active_is_unchanged_default():
    device_rows, problem_rows, recalls = tables()
    assert len(snapshot(T, device_rows, problem_rows, recalls)) == len(
        snapshot(T, device_rows, problem_rows, recalls, universe="active")
    )
