from datetime import date

import pandas as pd

from pred_rules import box_rows, day_to_mi

D = lambda y, m, d: date(y, m, d).toordinal()
FK = pd.DataFrame({"mfr_n": ["BAXTER"], "firm_key": ["F:1"]})


def reps():
    return pd.DataFrame({"mdr_report_key": ["1", "2"], "day_received": [D(2018, 4, 10), D(2018, 4, 12)],
                         "day_last": [D(2018, 4, 10), D(2019, 1, 20)], "n_suppl": [0, 2], "product_code": ["FRN", "FRN"],
                         "mfr_n": ["BAXTER", "BAXTER"], "event_type": ["Death", "Malfunction"],
                         "problems": ["Occlusion", "Occlusion|Battery Problem"]})


def test_device_rows_at_receipt():
    dev, _ = box_rows(reps(), FK, "D")
    row = dev.iloc[0]
    assert len(dev) == 1 and row.mi == day_to_mi(D(2018, 4, 10)) and row.n == 2 and row.n_death == 1


def test_problem_codes_at_last_followup_in_D():
    _, prob = box_rows(reps(), FK, "D")
    occ = prob[prob.problem == "Occlusion"].set_index("mi").n.to_dict()
    assert occ == {day_to_mi(D(2018, 4, 10)): 1, day_to_mi(D(2019, 1, 20)): 1}
    assert prob[prob.problem == "Battery Problem"].mi.tolist() == [day_to_mi(D(2019, 1, 20))]


def test_problem_codes_at_receipt_in_A():
    _, prob = box_rows(reps(), FK, "A")
    assert set(prob.mi) == {day_to_mi(D(2018, 4, 10))}


def test_unknown_firm_and_empty_code_dropped():
    r = reps().assign(mfr_n=["BAXTER", "NOBODY"], product_code=["FRN", ""])
    dev, prob = box_rows(r, FK, "D")
    assert dev.n.sum() == 1 and prob.n.sum() == 1


def test_repeated_code_in_one_report_counts_once():
    # Task 1 ruling: product_problems lists can repeat a code
    r = reps().iloc[:1].assign(problems=["Occlusion|Occlusion|Occlusion"])
    _, prob = box_rows(r, FK, "D")
    assert prob.n.sum() == 1


def test_mode_B_device_rows_at_last_followup():
    # review I5: B = whole report at its last follow-up, device counts included
    dev, _ = box_rows(reps(), FK, "B")
    assert sorted(dev.mi.tolist()) == sorted([day_to_mi(D(2018, 4, 10)), day_to_mi(D(2019, 1, 20))])
