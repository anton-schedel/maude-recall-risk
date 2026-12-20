from datetime import date

from pred_rules import day_to_mi, mdy_dates, mi_to_day, report_days, version_texts, ymd_to_day

DESCRIPTION, MANUFACTURER_NARRATIVE = "Description of Event or Problem", "Additional Manufacturer Narrative"


def day(year, month, day_of_month):
    """A date as the day number the pipeline uses."""
    return date(year, month, day_of_month).toordinal()


def record(texts, suppl="", received="20180410"):
    return {
        "date_received": received,
        "suppl_dates_fda_received": suppl,
        "mdr_text": [{"mdr_text_key": k, "text_type_code": t, "text": x} for k, t, x in texts],
    }


def test_dates():
    assert ymd_to_day("20180410") == day(2018, 4, 10)
    assert ymd_to_day("2018-04-10") == day(2018, 4, 10)
    assert ymd_to_day("") is None and ymd_to_day("2018") is None
    assert mdy_dates("06/15/2018, 01/20/2019") == [day(2018, 6, 15), day(2019, 1, 20)]
    assert mdy_dates("") == [] and mdy_dates("garbage") == []
    assert mi_to_day(day_to_mi(day(2018, 4, 10))) == day(2018, 4, 1)


def test_no_followup_everything_at_receipt():
    report = record([("10", DESCRIPTION, "pump stopped"), ("11", MANUFACTURER_NARRATIVE, "evaluated, no fault")])
    versions = version_texts(report)
    assert {x["day"] for x in versions} == {day(2018, 4, 10)}
    assert report_days(report) == {"receipt": day(2018, 4, 10), "last": day(2018, 4, 10), "codes_day": day(2018, 4, 10)}


def test_followups_counts_match_each_entry_dated():
    report = record(
        [
            ("30", DESCRIPTION, "third"),
            ("10", DESCRIPTION, "first"),
            ("20", DESCRIPTION, "second"),
            ("40", MANUFACTURER_NARRATIVE, "root cause: valve"),
        ],
        suppl="06/15/2018, 01/20/2019",
    )
    versions = sorted((x for x in version_texts(report) if x["kind"] == "desc"), key=lambda x: x["seq"])
    assert [x["text"] for x in versions] == ["first", "second", "third"]  # ordered by mdr_text_key
    assert [x["day"] for x in versions] == [day(2018, 4, 10), day(2018, 6, 15), day(2019, 1, 20)]
    manufacturer_versions = [x for x in version_texts(report) if x["kind"] == "mfr"]
    assert manufacturer_versions[0]["day"] == day(2019, 1, 20)  # manufacturer narrative at last follow-up
    assert report_days(report)["codes_day"] == day(2019, 1, 20)


def test_followups_counts_mismatch_first_at_receipt_rest_at_last():
    report = record(
        [("10", DESCRIPTION, "first"), ("20", DESCRIPTION, "second")], suppl="06/15/2018, 07/01/2018, 01/20/2019"
    )
    versions = sorted(version_texts(report), key=lambda x: x["seq"])
    assert [x["day"] for x in versions] == [day(2018, 4, 10), day(2019, 1, 20)]


def test_bound_modes():
    report = record([("10", DESCRIPTION, "first"), ("20", MANUFACTURER_NARRATIVE, "later")], suppl="01/20/2019")
    assert {x["day"] for x in version_texts(report, mode="A")} == {day(2018, 4, 10)}
    assert {x["day"] for x in version_texts(report, mode="B")} == {day(2019, 1, 20)}
    assert report_days(report, mode="A")["codes_day"] == day(2018, 4, 10)


def test_followup_flag_without_dates_is_no_followup():
    # Review focus 1: type_of_report says Followup but no parseable dates
    report = record([("10", DESCRIPTION, "first"), ("20", DESCRIPTION, "second")], suppl="n/a")
    assert {x["day"] for x in version_texts(report)} == {day(2018, 4, 10)}


def test_empty_texts_dropped():
    report = record([("10", DESCRIPTION, "  "), ("20", DESCRIPTION, "real")])
    versions = version_texts(report)
    assert len(versions) == 1 and versions[0]["text"] == "real" and versions[0]["seq"] == 0
