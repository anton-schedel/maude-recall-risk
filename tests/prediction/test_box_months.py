from datetime import date

import pandas as pd

from pred_rules import box_rows, day_to_mi

FIRM_KEYS = pd.DataFrame({"mfr_n": ["BAXTER"], "firm_key": ["F:1"]})


def day(year, month, day_of_month):
    """A date as the day number the pipeline uses."""
    return date(year, month, day_of_month).toordinal()


def reports():
    return pd.DataFrame(
        {
            "mdr_report_key": ["1", "2"],
            "day_received": [day(2018, 4, 10), day(2018, 4, 12)],
            "day_last": [day(2018, 4, 10), day(2019, 1, 20)],
            "n_suppl": [0, 2],
            "product_code": ["FRN", "FRN"],
            "mfr_n": ["BAXTER", "BAXTER"],
            "event_type": ["Death", "Malfunction"],
            "problems": ["Occlusion", "Occlusion|Battery Problem"],
        }
    )


def test_device_rows_at_receipt():
    device_rows, _ = box_rows(reports(), FIRM_KEYS, "D")
    row = device_rows.iloc[0]
    assert len(device_rows) == 1 and row.mi == day_to_mi(day(2018, 4, 10)) and row.n == 2 and row.n_death == 1


def test_problem_codes_at_last_followup_in_D():
    _, problem_rows = box_rows(reports(), FIRM_KEYS, "D")
    occlusion = problem_rows[problem_rows.problem == "Occlusion"].set_index("mi").n.to_dict()
    assert occlusion == {day_to_mi(day(2018, 4, 10)): 1, day_to_mi(day(2019, 1, 20)): 1}
    assert problem_rows[problem_rows.problem == "Battery Problem"].mi.tolist() == [day_to_mi(day(2019, 1, 20))]


def test_problem_codes_at_receipt_in_A():
    _, problem_rows = box_rows(reports(), FIRM_KEYS, "A")
    assert set(problem_rows.mi) == {day_to_mi(day(2018, 4, 10))}


def test_unknown_firm_and_empty_code_dropped():
    changed = reports().assign(mfr_n=["BAXTER", "NOBODY"], product_code=["FRN", ""])
    device_rows, problem_rows = box_rows(changed, FIRM_KEYS, "D")
    assert device_rows.n.sum() == 1 and problem_rows.n.sum() == 1


def test_repeated_code_in_one_report_counts_once():
    # Task 1 ruling: product_problems lists can repeat a code
    changed = reports().iloc[:1].assign(problems=["Occlusion|Occlusion|Occlusion"])
    _, problem_rows = box_rows(changed, FIRM_KEYS, "D")
    assert problem_rows.n.sum() == 1


def test_mode_B_device_rows_at_last_followup():
    # review I5: B = whole report at its last follow-up, device counts included
    device_rows, _ = box_rows(reports(), FIRM_KEYS, "B")
    assert sorted(device_rows.mi.tolist()) == sorted([day_to_mi(day(2018, 4, 10)), day_to_mi(day(2019, 1, 20))])
