from datetime import date

from pred_rules import day_to_mi, mdy_dates, mi_to_day, report_days, version_texts, ymd_to_day

D = lambda y, m, d: date(y, m, d).toordinal()
DESC, MFR = "Description of Event or Problem", "Additional Manufacturer Narrative"


def rec(texts, suppl="", received="20180410"):
    return {"date_received": received, "suppl_dates_fda_received": suppl,
            "mdr_text": [{"mdr_text_key": k, "text_type_code": t, "text": x} for k, t, x in texts]}


def test_dates():
    assert ymd_to_day("20180410") == D(2018, 4, 10)
    assert ymd_to_day("2018-04-10") == D(2018, 4, 10)
    assert ymd_to_day("") is None and ymd_to_day("2018") is None
    assert mdy_dates("06/15/2018, 01/20/2019") == [D(2018, 6, 15), D(2019, 1, 20)]
    assert mdy_dates("") == [] and mdy_dates("garbage") == []
    assert mi_to_day(day_to_mi(D(2018, 4, 10))) == D(2018, 4, 1)


def test_no_followup_everything_at_receipt():
    r = rec([("10", DESC, "pump stopped"), ("11", MFR, "evaluated, no fault")])
    v = version_texts(r)
    assert {x["day"] for x in v} == {D(2018, 4, 10)}
    assert report_days(r) == {"receipt": D(2018, 4, 10), "last": D(2018, 4, 10), "codes_day": D(2018, 4, 10)}


def test_followups_counts_match_each_entry_dated():
    r = rec([("30", DESC, "third"), ("10", DESC, "first"), ("20", DESC, "second"), ("40", MFR, "root cause: valve")],
            suppl="06/15/2018, 01/20/2019")
    v = sorted((x for x in version_texts(r) if x["kind"] == "desc"), key=lambda x: x["seq"])
    assert [x["text"] for x in v] == ["first", "second", "third"]          # ordered by mdr_text_key
    assert [x["day"] for x in v] == [D(2018, 4, 10), D(2018, 6, 15), D(2019, 1, 20)]
    m = [x for x in version_texts(r) if x["kind"] == "mfr"]
    assert m[0]["day"] == D(2019, 1, 20)                                   # manufacturer narrative at last follow-up
    assert report_days(r)["codes_day"] == D(2019, 1, 20)


def test_followups_counts_mismatch_first_at_receipt_rest_at_last():
    r = rec([("10", DESC, "first"), ("20", DESC, "second")], suppl="06/15/2018, 07/01/2018, 01/20/2019")
    v = sorted(version_texts(r), key=lambda x: x["seq"])
    assert [x["day"] for x in v] == [D(2018, 4, 10), D(2019, 1, 20)]


def test_bound_modes():
    r = rec([("10", DESC, "first"), ("20", MFR, "later")], suppl="01/20/2019")
    assert {x["day"] for x in version_texts(r, mode="A")} == {D(2018, 4, 10)}
    assert {x["day"] for x in version_texts(r, mode="B")} == {D(2019, 1, 20)}
    assert report_days(r, mode="A")["codes_day"] == D(2018, 4, 10)


def test_followup_flag_without_dates_is_no_followup():
    # Review focus 1: type_of_report says Followup but no parseable dates
    r = rec([("10", DESC, "first"), ("20", DESC, "second")], suppl="n/a")
    assert {x["day"] for x in version_texts(r)} == {D(2018, 4, 10)}


def test_empty_texts_dropped():
    r = rec([("10", DESC, "  "), ("20", DESC, "real")])
    v = version_texts(r)
    assert len(v) == 1 and v[0]["text"] == "real" and v[0]["seq"] == 0
