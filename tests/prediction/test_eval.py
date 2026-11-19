from datetime import date

import pandas as pd

from pred_eval import alarm_precision, event_coverage, summary, top_k
from pred_rules import mi_to_day

D = lambda y, m, d: date(y, m, d).toordinal()
T = 2018 * 12


def panel():
    return pd.DataFrame({"firm_key": ["A", "B", "C"], "product_code": ["X"] * 3, "problem": ["p"] * 3, "T": [T] * 3,
                         "s": [3.0, 2.0, 1.0], "vol12": [1, 1, 1], "days_to_next": [10.0, None, 400.0]})


def test_top_k_per_month():
    assert top_k(panel(), "s", 2).firm_key.tolist() == ["A", "B"]


def test_alarm_precision_and_censoring():
    a = top_k(panel(), "s", 3)
    assert alarm_precision(a, 365, D(2030, 1, 1)) == 1 / 3
    # Review focus 4: horizon passes the end of data -> censored, not a false alarm
    assert pd.isna(alarm_precision(a, 365, mi_to_day(T) + 100))


def test_coverage_same_month_initiation_counts_and_earlier_never():
    # Review focus 3
    a = top_k(panel(), "s", 1)                                       # alarm on box A at 2018-01
    rb = pd.DataFrame({"res_event_number": ["same_month", "before"], "firm_key": ["A", "A"], "product_code": ["X", "X"],
                       "day_init": [D(2018, 1, 20), D(2017, 12, 20)]})
    c = event_coverage(a, rb, D(2017, 1, 1), D(2019, 1, 1)).set_index("res_event_number")
    assert bool(c.loc["same_month", "caught"]) and c.loc["same_month", "lead_days"] == 19
    assert not bool(c.loc["before", "caught"])


def test_lead_weight_full_after_a_year():
    a = top_k(panel(), "s", 1)
    rb = pd.DataFrame({"res_event_number": ["late"], "firm_key": ["A"], "product_code": ["X"], "day_init": [D(2019, 6, 1)]})
    c = event_coverage(a, rb, D(2017, 1, 1), D(2020, 1, 1), max_lead_days=1096)     # 36-month sensitivity window
    assert c.weight.iloc[0] == 1.0
    s = summary(c)
    assert s["events"] == 1 and s["caught_share"] == 1.0 and s["caught_ge_12m"] == 1.0


def test_cooldown_skips_box_alarmed_in_previous_months():
    from pred_eval import top_k_new
    p = pd.concat([panel().assign(T=T + i) for i in range(3)], ignore_index=True)
    a = top_k_new(p, "s", 1, cooldown_months=12)
    # month 0 alarms A; months 1 and 2 may not re-alarm A, so B then C take the slot
    assert list(zip(a["T"] - T, a.firm_key)) == [(0, "A"), (1, "B"), (2, "C")]


def test_cooldown_expires():
    from pred_eval import top_k_new
    p = pd.concat([panel().assign(T=T + i) for i in (0, 12)], ignore_index=True)
    a = top_k_new(p, "s", 1, cooldown_months=12)
    assert a.firm_key.tolist() == ["A", "A"]


def test_default_catch_window_is_twelve_months():
    a = top_k(panel(), "s", 1)
    rb = pd.DataFrame({"res_event_number": ["far"], "firm_key": ["A"], "product_code": ["X"], "day_init": [D(2019, 6, 1)]})
    assert not bool(event_coverage(a, rb, D(2017, 1, 1), D(2020, 1, 1)).caught.iloc[0])


def test_device_unit_one_alarm_per_device_box():
    from pred_eval import top_k_new
    p = pd.DataFrame({"firm_key": ["A", "A", "B"], "product_code": ["X"] * 3, "problem": ["p", "q", "p"], "T": [T] * 3,
                      "s": [3.0, 2.5, 1.0], "vol12": [1, 1, 1], "days_to_next": [10.0, 10.0, None]})
    a = top_k_new(p, "s", 2, cooldown_months=12, unit="device")
    assert a.firm_key.tolist() == ["A", "B"] and a.problem.tolist() == ["p", "p"]
