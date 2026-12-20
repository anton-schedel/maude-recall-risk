import pandas as pd

from pred_rules import precursor_labels

# review I3: one label horizon H for positives and negatives; only what is known at the cutoff
HORIZON_DAYS = 365


def pairs():
    return pd.DataFrame(
        {
            "mdr_report_key": ["pos", "late_public", "neg", "young", "t4", "long_lead", "young_pos"],
            "day_received": [100, 100, 100, 950, 100, 100, 900],
            "day_init": [300, 300, 300, 1200, 300, 700, 950],
            "day_public": [350, 2000, 400, 1300, 400, 750, 990],
            "strict": [True, True, False, False, False, True, True],
            "repeat": [True, False, False, False, False, False, False],
        }
    )


def labels_at_cutoff():
    return precursor_labels(pairs(), t4_only={"t4"}, cutoff_day=1000, window_days=HORIZON_DAYS).set_index(
        "mdr_report_key"
    )


def test_positive_needs_known_recall_within_horizon_and_closed_window():
    labels = labels_at_cutoff()
    assert labels.loc["pos", "label"] == 1 and bool(labels.loc["pos", "repeat"])
    assert "young_pos" not in labels.index  # received 900: its window is not closed at the cutoff
    assert "long_lead" not in labels.index  # strict pair, but the recall came 600 days later (> H): unresolved


def test_strict_pair_public_after_cutoff_looks_negative_at_cutoff():
    assert labels_at_cutoff().loc["late_public", "label"] == 0  # what the system could know at the cutoff


def test_negative_needs_closed_window_and_judged_tier():
    labels = labels_at_cutoff()
    assert labels.loc["neg", "label"] == 0
    assert "young" not in labels.index and "t4" not in labels.index
