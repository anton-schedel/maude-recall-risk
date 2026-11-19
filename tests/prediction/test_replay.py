from datetime import date

import pandas as pd

from pred_rules import day_to_mi, mi_to_day
from replay import next_initiation, snapshot

D = lambda y, m, d: date(y, m, d).toordinal()
T = 2018 * 12 + 0          # 2018-01


def data():
    dev = pd.DataFrame({"firm_key": ["F:1"] * 3, "product_code": ["FRN"] * 3, "mi": [T - 13, T - 2, T],
                        "n": [5, 10, 99], "n_death": [0, 1, 50], "n_injury": [0, 0, 0]})
    prob = pd.DataFrame({"firm_key": ["F:1"] * 3 + ["F:2"], "product_code": ["FRN"] * 4,
                         "problem": ["Occlusion"] * 3 + ["Occlusion"], "mi": [T - 13, T - 2, T, T - 2], "n": [2, 4, 99, 4]})
    rec = pd.DataFrame({"res_event_number": ["e1", "e2"], "firm_key": ["F:1", "F:1"], "product_code": ["FRN", "FRN"],
                        "day_init": [D(2017, 6, 1), D(2018, 3, 5)], "day_public": [D(2018, 2, 1), D(2018, 5, 1)]})
    rec["init_mi"] = rec.day_init.map(day_to_mi); rec["public_mi"] = rec.day_public.map(day_to_mi)
    return dev, prob, rec


def test_snapshot_uses_only_months_before_T():
    dev, prob, rec = data()
    s = snapshot(T, dev, prob, rec).set_index(["firm_key", "problem"])
    assert s.loc[("F:1", "Occlusion"), "p12"] == 4            # month T itself (99) is not visible
    assert s.loc[("F:1", "Occlusion"), "vol12"] == 10
    assert s.loc[("F:1", "Occlusion"), "death12"] == 1


def test_history_uses_public_date_not_initiation():
    dev, prob, rec = data()
    s = snapshot(T, dev, prob, rec).set_index(["firm_key", "problem"])
    # e1 initiated 2017-06 but public only 2018-02: not yet known at 2018-01
    assert s.loc[("F:1", "Occlusion"), "hist36"] == 0


def test_next_initiation_counts_from_month_start_and_never_backwards():
    _, _, rec = data()
    n = next_initiation(T, rec).set_index("firm_key")
    assert n.loc["F:1", "days_to_next"] == D(2018, 3, 5) - mi_to_day(T)   # e2, not e1 (before T)


def test_inactive_boxes_excluded():
    dev, prob, rec = data()
    s = snapshot(T, dev, prob, rec, min_active=5)
    assert len(s) == 0


def test_training_label_only_counts_recalls_public_by_cutoff():
    # review I2
    from replay import label_known_at
    rb = pd.DataFrame({"firm_key": ["F:1", "F:2"], "product_code": ["FRN", "FRN"],
                       "day_init": [D(2017, 11, 1), D(2017, 11, 1)], "day_public": [D(2017, 12, 15), D(2018, 2, 1)]})
    panel = pd.DataFrame({"firm_key": ["F:1", "F:2"], "product_code": ["FRN", "FRN"], "T": [2017 * 12] * 2})
    y = label_known_at(panel, rb, cutoff_day=D(2018, 1, 1), horizon_days=365)
    assert y.tolist() == [1, 0]


def test_universe_all_keeps_boxes_below_the_activity_threshold():
    dev, prob, rec = data()
    s = snapshot(T, dev, prob, rec, universe="all")
    assert ("F:2", "Occlusion") in set(zip(s.firm_key, s.problem))          # 4 reports, kept at any threshold
    s5 = snapshot(T, dev, prob, rec, min_active=5, universe="all")
    assert set(zip(s5.firm_key, s5.problem)) >= {("F:1", "Occlusion"), ("F:2", "Occlusion")}


def test_universe_all_adds_device_rows_for_quiet_boxes_and_recall_only_boxes():
    dev, prob, rec = data()
    rec2 = pd.concat([rec, pd.DataFrame({"res_event_number": ["e3"], "firm_key": ["F:9"], "product_code": ["LZG"],
                                         "day_init": [D(2016, 1, 1)], "day_public": [D(2016, 3, 1)]})], ignore_index=True)
    rec2["init_mi"] = rec2.day_init.map(day_to_mi); rec2["public_mi"] = rec2.day_public.map(day_to_mi)
    dev2 = pd.concat([dev, pd.DataFrame({"firm_key": ["F:5"], "product_code": ["FRN"], "mi": [T - 20], "n": [1], "n_death": [0], "n_injury": [0]})])
    s = snapshot(T, dev2, prob, rec2, universe="all").set_index(["firm_key", "product_code", "problem"])
    assert s.loc[("F:9", "LZG", ""), "hist36"] == 1 and s.loc[("F:9", "LZG", ""), "p12"] == 0    # recall only, no reports
    assert ("F:5", "FRN", "") in s.index                                                           # reports, but not in 12 m
    assert ("F:1", "FRN", "") not in s.index                       # device already has a problem row: no extra row


def test_universe_active_is_unchanged_default():
    dev, prob, rec = data()
    assert len(snapshot(T, dev, prob, rec)) == len(snapshot(T, dev, prob, rec, universe="active"))
