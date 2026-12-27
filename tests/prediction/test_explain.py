import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPLORATORY = Path(__file__).resolve().parents[2] / "scripts" / "prediction" / "exploratory"
sys.path.insert(0, str(EXPLORATORY))
_spec = importlib.util.spec_from_file_location("explain", EXPLORATORY / "96_explain.py")
assert _spec is not None and _spec.loader is not None
explain = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(explain)


def reports(first_day, count):
    """`count` reports, one per day, newest first."""
    days = range(first_day + count - 1, first_day - 1, -1)
    return pd.DataFrame({"mdr_report_key": [str(day) for day in days], "day_received": list(days)})


UNIT = {
    "unit_id": "FRN:F:1@24204",
    "entry": "FRN:F:1",
    "list_mi": 24204,
    "product_code": "FRN",
    "device_name": "Pump, Infusion",
    "reports": "R1 | received 2016-12 | Malfunction\nEVENT: THE PUMP STOPPED.",
    "n12": 1,
    "n_shown": 1,
    "firm_name": "ACME MEDICAL",
    "brands": '["ACME FLOW"]',
    "recalls": "P1 | public 2015-03 | Battery may fail.",
    "last_recall": "Battery may fail.",
    "codes": '["Battery Problem", "Pumping Stopped"]',
}


def test_few_recent_reports_are_all_shown_and_older_ones_fill_up():
    picked = explain.pick_reports(reports(1000, 5), reports(500, 100), np.random.default_rng(0))
    assert len(picked) == explain.MAX_REPORTS
    assert picked.day_received.tolist()[:5] == [1004, 1003, 1002, 1001, 1000]
    assert picked.day_received.tolist()[5:] == list(range(599, 599 - 35, -1))  # the newest older ones


def test_many_recent_reports_newest_half_plus_a_draw_from_the_rest():
    recent = reports(1000, 300)
    picked = explain.pick_reports(recent, reports(500, 100), np.random.default_rng(0))
    assert len(picked) == explain.MAX_REPORTS and picked.mdr_report_key.is_unique
    half = explain.MAX_REPORTS // 2
    newest = recent.day_received.tolist()[:half]
    assert picked.day_received.tolist()[:half] == newest
    drawn = picked.day_received.tolist()[half:]
    assert max(drawn) < min(newest) and min(drawn) >= 1000  # from the rest of the 12 months, no older report
    assert drawn == sorted(drawn, reverse=True)
    again = explain.pick_reports(recent, reports(500, 100), np.random.default_rng(0))
    assert again.mdr_report_key.tolist() == picked.mdr_report_key.tolist()  # same seed, same reports


def test_wide_reading_takes_all_recent_reports_up_to_its_limit():
    rng = np.random.default_rng(0)
    few = explain.pick_reports(reports(1000, 5), reports(500, 100), rng, limit=400)
    assert len(few) == explain.MAX_REPORTS  # as the text R: older reports fill up to 40, not to 400
    middle = explain.pick_reports(reports(1000, 300), reports(500, 100), rng, limit=400)
    assert middle.day_received.tolist() == list(range(1299, 999, -1))  # every recent report, no older one
    many = explain.pick_reports(reports(1000, 1000), reports(500, 100), rng, limit=400)
    assert len(many) == 400 and many.mdr_report_key.is_unique
    assert many.day_received.tolist()[:200] == list(range(1999, 1799, -1))  # the newest half
    assert min(many.day_received) >= 1000


def test_firm_name_is_masked_in_any_case():
    assert explain.mask("Returned to Acme Medical. ACME found no fault.", "ACME MEDICAL INC") == (
        "Returned to [FIRM] [FIRM]. [FIRM] found no fault."
    )
    assert explain.mask("no firm here", None) == "no firm here"


def test_codes_that_state_no_problem_are_left_out():
    counts = {
        "Adverse Event Without Identified Device or Use Problem": 90,
        "Break": 5,
        "Battery Problem": 7,
        "Crack": 5,
        "Leak": 1,
    }
    assert explain.top_codes(counts) == ["Battery Problem", "Break", "Crack"]
    assert explain.top_codes({"Insufficient Information": 3}) == []


def test_writer_answer_is_read_and_cut_to_three_problems():
    answer = {"problems": [{"problem": f" problem  {i} ", "reports": ["r1", "R2"]} for i in range(5)]}
    problems = explain.parse_problems("```json\n" + json.dumps(answer) + "\n```")
    assert problems == [{"problem": f"problem {i}", "reports": ["R1", "R2"]} for i in range(3)]
    assert explain.parse_problems('{"problems": []}') == []


def test_writer_answer_that_is_not_the_asked_json_is_refused():
    assert explain.parse_problems("The pump fails.") is None
    assert explain.parse_problems('{"problems": [{"problem": ""}]}') is None
    assert explain.parse_problems('{"answer": []}') is None


def test_judge_answer_must_label_every_pair_of_the_batch():
    assert explain.parse_labels('[["a", "SAME_PROBLEM"], ["b", "DIFFERENT"]]', ["a", "b"]) == [
        ("a", "SAME_PROBLEM"),
        ("b", "DIFFERENT"),
    ]
    assert explain.parse_labels('[["a", "SAME_PROBLEM"]]', ["a", "b"]) is None
    assert explain.parse_labels('[["a", "MAYBE"], ["b", "DIFFERENT"]]', ["a", "b"]) is None


def test_prompts_show_only_what_the_variant_may_see():
    reports_only = explain.writer_prompt("R", UNIT)
    assert "THE PUMP STOPPED" in reports_only and "Battery may fail" not in reports_only
    assert "ACME" not in reports_only
    with_recalls = explain.writer_prompt("H", UNIT)
    assert "THE PUMP STOPPED" in with_recalls and "Battery may fail" in with_recalls
    device_type = explain.writer_prompt("T", UNIT)
    assert "Pump, Infusion" in device_type and "PUMP STOPPED" not in device_type and "ACME" not in device_type
    probe = explain.writer_prompt("M", UNIT)
    assert "ACME MEDICAL" in probe and "ACME FLOW" in probe and "2017-01" in probe and "PUMP STOPPED" not in probe


def test_unit_without_reports_gets_no_text_from_reports():
    silent = {**UNIT, "reports": "", "n_shown": 0}
    assert explain.writer_prompt("R", silent) is None
    assert explain.writer_prompt("H", silent) is None
    assert explain.writer_prompt("M", silent) is None
    assert explain.writer_prompt("T", silent) is not None


def test_statements_of_a_unit_per_source_in_rank_order():
    texts = {
        ("R", UNIT["unit_id"]): [{"problem": "pump stops", "reports": ["R1"]}],
        ("T", "FRN"): [{"problem": "occlusion", "reports": []}, {"problem": "free flow", "reports": []}],
        ("R", "other"): [{"problem": "screw breaks", "reports": ["R2"]}],
    }
    statements = explain.unit_statements(UNIT, texts, donor="other")
    assert statements == [
        ("R", 1, "pump stops"),
        ("T", 1, "occlusion"),
        ("T", 2, "free flow"),
        ("codes", 1, "Battery Problem"),
        ("codes", 2, "Pumping Stopped"),
        ("last recall", 1, "Battery may fail."),
        ("chance", 1, "screw breaks"),
    ]


def test_recall_counts_once_however_many_entries_and_statements_match():
    units = pd.DataFrame(
        {
            "res_event_number": ["e1", "e1", "e2"],
            "cohort": [2017, 2017, 2018],
            "history": [True, True, False],
        }
    )
    statements = pd.DataFrame(
        {
            "res_event_number": ["e1", "e1", "e1", "e2", "e2"],
            "source": ["R", "R", "codes", "R", "codes"],
            "rank": [1, 2, 1, 1, 1],
            "label": ["DIFFERENT", "SAME_PROBLEM", "RELATED_PROBLEM", "RELATED_PROBLEM", "DIFFERENT"],
        }
    )
    table = explain.recall_table(units, statements).set_index("res_event_number")
    assert len(table) == 2
    assert table.loc["e1", ["R", "R direction", "R first"]].tolist() == [1, 1, 0]  # matched by the second statement
    assert table.loc["e2", ["R", "R direction", "R first"]].tolist() == [0, 1, 0]
    assert table.loc["e1", ["codes", "codes direction"]].tolist() == [0, 1]
    assert table["T"].tolist() == [0, 0]  # a source without statements matches nothing


BATCH_TEXTS = {
    ("B", "FRN:F:1@24204#1"): [{"problem": "pump stops", "reports": ["R1", "R7"]}],
    ("B", "FRN:F:1@24204#2"): [],
    ("B", "FRN:F:1@24204#3"): [{"problem": "door latch breaks", "reports": ["R90"]}],
    ("B", "other#1"): [{"problem": "screw breaks", "reports": ["R2"]}],
}
UNIT_BATCHES = [
    {"unit_id": UNIT["unit_id"], "batch": batch, "n_batches": 3, "n_read": 100, "span": f"span {batch}"}
    for batch in (1, 2, 3)
]


def test_batch_lists_of_a_unit_come_in_batch_order():
    lists = explain.batch_problems(BATCH_TEXTS, UNIT["unit_id"])
    assert [[problem["problem"] for problem in problems] for problems in lists] == [
        ["pump stops"],
        [],
        ["door latch breaks"],
    ]
    assert explain.batch_problems(BATCH_TEXTS, "unknown") == []


def test_second_stage_sees_the_lists_and_no_report_text():
    prompt = explain.pick_prompt(UNIT, UNIT_BATCHES, explain.batch_problems(BATCH_TEXTS, UNIT["unit_id"]))
    assert "- pump stops [R1, R7]" in prompt and "- door latch breaks [R90]" in prompt
    assert "BATCH 2 (span 2):\n(no device problem)" in prompt
    assert "100 read in 3 batches" in prompt and "THE PUMP STOPPED" not in prompt and "ACME" not in prompt


def test_second_stage_is_not_called_when_no_list_names_a_problem():
    assert explain.pick_prompt(UNIT, UNIT_BATCHES[:1], [[]]) is None


def test_found_is_every_statement_of_the_batch_lists():
    texts = {**BATCH_TEXTS, ("W", UNIT["unit_id"]): [{"problem": "pump stops", "reports": ["R1"]}]}
    statements = explain.unit_statements({**UNIT, "codes": "[]", "last_recall": ""}, texts, donor="other")
    assert statements == [
        ("W", 1, "pump stops"),
        ("found", 1, "pump stops"),
        ("found", 2, "door latch breaks"),
        ("found by chance", 1, "screw breaks"),
    ]


def test_answer_of_a_batch_keeps_up_to_eight_problems():
    answer = {"problems": [{"problem": f"problem {i}", "reports": ["R1"]} for i in range(12)]}
    assert len(explain.parse_problems(json.dumps(answer), explain.MAX_BATCH_PROBLEMS)) == 8
