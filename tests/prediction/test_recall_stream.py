from pred_rules import public_day


def test_enforcement_report_date_wins():
    assert public_day([800, 790], [780], 770, 700) == (790, "report_date")


def test_fallback_chain():
    assert public_day([], [780], 770, 700) == (780, "center_classification_date")
    assert public_day([], [], 770, 700) == (770, "event_date_posted")
    # Review focus 2: unclassified event without any FDA date
    assert public_day([], [], None, 700) == (751, "init_plus_median_lag")


def test_public_never_before_initiation():
    assert public_day([650], [], None, 700) == (700, "report_date")
