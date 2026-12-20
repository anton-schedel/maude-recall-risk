import pandas as pd

from pred_rules import attach_name_keys, firm_key_table
from rules import IdfFirmMatcher

MANUFACTURER_REPORT = "Manufacturer report"


def test_consistent_reg_no_merges_name_variants():
    reports = pd.DataFrame(
        {
            "mfr_n": ["PHILIPS MEDICAL SYSTEMS"] * 4 + ["PHILIIPS MEDICAL SYSTEMS"] * 3,
            "reg_no": ["1218950"] * 7,
            "source": [MANUFACTURER_REPORT] * 7,
        }
    )
    keys = firm_key_table(reports).set_index("mfr_n").firm_key
    assert keys["PHILIPS MEDICAL SYSTEMS"] == keys["PHILIIPS MEDICAL SYSTEMS"] == "F:1218950"


def test_no_majority_stays_name_key():
    # Review focus 5
    reports = pd.DataFrame(
        {"mfr_n": ["ACME"] * 9, "reg_no": ["111"] * 3 + ["222"] * 3 + ["333"] * 3, "source": [MANUFACTURER_REPORT] * 9}
    )
    assert firm_key_table(reports).set_index("mfr_n").firm_key["ACME"] == "N:ACME"


def test_user_facility_reg_no_ignored():
    reports = pd.DataFrame({"mfr_n": ["BAXTER"] * 5, "reg_no": ["999"] * 5, "source": ["User facility"] * 5})
    assert firm_key_table(reports).set_index("mfr_n").firm_key["BAXTER"] == "N:BAXTER"


def test_too_few_reports_stays_name_key():
    reports = pd.DataFrame({"mfr_n": ["TINY"] * 2, "reg_no": ["5"] * 2, "source": [MANUFACTURER_REPORT] * 2})
    assert firm_key_table(reports).set_index("mfr_n").firm_key["TINY"] == "N:TINY"


def test_count_column_used_as_weight():
    reports = pd.DataFrame(
        {
            "mfr_n": ["BD", "BD"],
            "reg_no": ["1", "2"],
            "source": [MANUFACTURER_REPORT, MANUFACTURER_REPORT],
            "n": [10, 2],
        }
    )
    assert firm_key_table(reports).set_index("mfr_n").firm_key["BD"] == "F:1"


def test_attach_misspelled_names_to_anchored_key_within_code():
    box_names = pd.DataFrame(
        {
            "firm_key": ["F:1", "N:BAXRTER HEALTHCARE", "N:GE HEALTHCARE", "N:BAXRTER HEALTHCARE"],
            "product_code": ["FRN", "FRN", "FRN", "LZG"],
            "mfr_n": ["BAXTER HEALTHCARE", "BAXRTER HEALTHCARE", "GE HEALTHCARE", "BAXRTER HEALTHCARE"],
        }
    )
    matcher = IdfFirmMatcher(
        ["BAXTER HEALTHCARE", "BAXRTER HEALTHCARE", "GE HEALTHCARE", "MEDTRONIC", "PHILIPS"], mode="max", decay=0.5
    )
    attached = attach_name_keys(box_names, matcher, cutoff=0.4, eligible={"BAXRTER HEALTHCARE", "GE HEALTHCARE"})
    assert attached == {"BAXRTER HEALTHCARE": "F:1"}  # GE stays its own firm; LZG has no anchored key to attach to


def _min_matcher():
    vocab = [
        "BAXTER HEALTHCARE",
        "BAXRTER HEALTHCARE",
        "GE HEALTHCARE GENERAL ELECTRIC",
        "HEALTHCARE",
        "COVIDIEN",
        "COVIDIEN LP",
        "AGFA HEALTHCARE",
        "FUJIFILM HEALTHCARE",
        "CHANGE HEALTHCARE",
        "SIEMENS HEALTHCARE",
    ]
    return IdfFirmMatcher(vocab, mode="min", decay=0.5)


def test_generic_anchor_does_not_absorb_other_firms():
    # review C1: an anchored generic name "HEALTHCARE" must not pull in GE
    box_names = pd.DataFrame(
        {
            "firm_key": ["F:9", "F:1", "N:GE HEALTHCARE GENERAL ELECTRIC", "N:BAXRTER HEALTHCARE"],
            "product_code": ["FRN"] * 4,
            "mfr_n": ["HEALTHCARE", "BAXTER HEALTHCARE", "GE HEALTHCARE GENERAL ELECTRIC", "BAXRTER HEALTHCARE"],
        }
    )
    attached = attach_name_keys(
        box_names, _min_matcher(), cutoff=0.3, eligible={"GE HEALTHCARE GENERAL ELECTRIC", "BAXRTER HEALTHCARE"}
    )
    assert attached == {"BAXRTER HEALTHCARE": "F:1"}


def test_name_with_split_evidence_is_never_attached():
    # review C1 / focus 5 at pipeline level: COVIDIEN has many reports split over registration numbers
    box_names = pd.DataFrame(
        {"firm_key": ["F:5", "N:COVIDIEN"], "product_code": ["GEI"] * 2, "mfr_n": ["COVIDIEN LP", "COVIDIEN"]}
    )
    assert attach_name_keys(box_names, _min_matcher(), cutoff=0.3, eligible=set()) == {}
