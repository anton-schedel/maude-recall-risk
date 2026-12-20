import pandas as pd

from pred_rules import company_keys, map_recall_boxes
from rules import IdfFirmMatcher

NO_RECALLS = pd.DataFrame({"firm": [], "fei": []})


def name_site_counts(rows):
    return pd.DataFrame(rows, columns=["mfr_n", "reg_no", "n"])


def test_name_reported_under_two_sites_joins_them():
    name_reg = name_site_counts([("BAXTER HEALTHCARE", "1314492", 80), ("BAXTER HEALTHCARE", "1416980", 20)])
    firm_keys = pd.DataFrame({"mfr_n": ["BAXTER HEALTHCARE"], "firm_key": ["F:1314492"]})
    company = company_keys(name_reg, firm_keys, NO_RECALLS, site_keys=["F:1314492", "F:1416980"])
    assert company["F:1314492"] == company["F:1416980"]


def test_thin_second_site_evidence_does_not_join():
    # fewer than min_reports, or below min_share of the name's reports: a stray report number is no company link
    name_reg = name_site_counts([("ACME", "1", 100), ("ACME", "2", 2), ("ACME", "3", 5)])
    firm_keys = pd.DataFrame({"mfr_n": ["ACME"], "firm_key": ["F:1"]})
    company = company_keys(
        name_reg, firm_keys, NO_RECALLS, site_keys=["F:1", "F:2", "F:3"], min_reports=3, min_share=0.1
    )
    assert company["F:1"] != company["F:2"] and company["F:1"] != company["F:3"]


def test_split_evidence_name_key_joins_its_sites():
    # a name without a majority site (N: key) belongs to the company of the sites it reports under
    name_reg = name_site_counts([("COVIDIEN", "5", 40), ("COVIDIEN", "6", 40)])
    firm_keys = pd.DataFrame({"mfr_n": ["COVIDIEN"], "firm_key": ["N:COVIDIEN"]})
    company = company_keys(name_reg, firm_keys, NO_RECALLS, site_keys=["F:5", "F:6", "N:COVIDIEN"])
    assert company["F:5"] == company["F:6"] == company["N:COVIDIEN"]


def test_recalling_firm_with_several_feis_joins_them():
    recalls = pd.DataFrame(
        {"firm": ["Edwards Lifesciences, LLC", "Edwards Lifesciences LLC"], "fei": ["0002015691", "3012307300"]}
    )
    company = company_keys(
        name_site_counts([]),
        pd.DataFrame({"mfr_n": [], "firm_key": []}),
        recalls,
        site_keys=["F:2015691", "F:3012307300"],
    )
    assert company["F:2015691"] == company["F:3012307300"]


def test_links_are_transitive_and_unrelated_sites_stay_apart():
    name_reg = name_site_counts(
        [("BD", "1", 50), ("BD", "2", 50), ("BD ALARIS", "2", 30), ("BD ALARIS", "3", 30), ("GE", "9", 50)]
    )
    firm_keys = pd.DataFrame({"mfr_n": ["BD", "BD ALARIS", "GE"], "firm_key": ["N:BD", "N:BD ALARIS", "F:9"]})
    company = company_keys(
        name_reg, firm_keys, NO_RECALLS, site_keys=["F:1", "F:2", "F:3", "F:9", "N:BD", "N:BD ALARIS"]
    )
    assert company["F:1"] == company["F:3"] == company["N:BD ALARIS"]
    assert company["F:9"] == "F:9"  # a singleton keeps its own key


def test_company_key_is_deterministic_member():
    name_reg = name_site_counts([("X", "7", 10), ("X", "4", 10)])
    firm_keys = pd.DataFrame({"mfr_n": ["X"], "firm_key": ["N:X"]})
    company = company_keys(name_reg, firm_keys, NO_RECALLS, site_keys=["F:7", "F:4", "N:X"])
    assert company["F:7"] == "F:4"  # smallest member key represents the company


def test_recall_fei_of_any_company_site_hits_the_company_box():
    box_names = pd.DataFrame(
        {"firm_key": ["F:1"], "product_code": ["FRN"], "mfr_n": ["BAXTER HEALTHCARE"], "reg_no_dom": ["1314492"]}
    )
    matcher = IdfFirmMatcher(["BAXTER HEALTHCARE", "GE HEALTHCARE"], mode="min", decay=0.5)
    recalls = pd.DataFrame(
        {"res_event_number": ["e1"], "codes": ["FRN"], "fei": ["0001416980"], "firm": ["Spine Smith"]}
    )
    mapped = map_recall_boxes(recalls, box_names, matcher, cutoff=0.3, site_company={"F:1416980": "F:1"})
    assert mapped[["firm_key", "via"]].values.tolist() == [["F:1", "fei"]]


def test_contract_manufacturer_site_does_not_join_companies():
    # site 9 files for many firms; SYNTHES is a small share of site 9's reports -> no link through it (two-sided share)
    name_reg = name_site_counts(
        [("SYNTHES", "1", 60), ("SYNTHES", "9", 40), ("DYMAX", "2", 50), ("DYMAX", "9", 50)]
        + [(f"OTHER{i}", "9", 100) for i in range(8)]
    )
    firm_keys = pd.DataFrame({"mfr_n": ["SYNTHES", "DYMAX"], "firm_key": ["F:1", "F:2"]})
    company = company_keys(name_reg, firm_keys, NO_RECALLS, site_keys=["F:1", "F:2", "F:9"], min_site_share=0.1)
    assert company["F:1"] != company["F:2"]


def test_zero_padded_registration_numbers_are_one_site():
    company = company_keys(
        name_site_counts([]),
        pd.DataFrame({"mfr_n": [], "firm_key": []}),
        NO_RECALLS,
        site_keys=["F:0002916205", "F:2916205", "F:77"],
    )
    assert company["F:0002916205"] == company["F:2916205"] and company["F:77"] == "F:77"


def test_partner_filing_does_not_join_companies():
    # site 2 (main name SIEMENS HEALTHCARE) files reports about a partner's device under the partner's name: with the
    # site-name guard a name only joins sites whose own main name it resembles (calibrated matcher)
    name_reg = name_site_counts(
        [("BECKMAN COULTER", "1", 90), ("BECKMAN COULTER", "2", 30), ("SIEMENS HEALTHCARE", "2", 200)]
    )
    firm_keys = pd.DataFrame({"mfr_n": ["BECKMAN COULTER", "SIEMENS HEALTHCARE"], "firm_key": ["F:1", "F:2"]})
    matcher = IdfFirmMatcher(
        ["BECKMAN COULTER", "SIEMENS HEALTHCARE", "SIEMENS MEDICAL", "GE HEALTHCARE"], mode="max", decay=0.5
    )
    company = company_keys(
        name_reg, firm_keys, NO_RECALLS, site_keys=["F:1", "F:2"], site_matcher=matcher, site_cutoff=0.3
    )
    assert company["F:1"] != company["F:2"]


def test_site_name_guard_keeps_variants_of_the_site_name():
    name_reg = name_site_counts(
        [("BAXTER HEALTHCARE", "1", 80), ("BAXTER HEALTHCARE", "2", 40), ("BAXTER HEALTHCARE PUERTO RICO", "2", 60)]
    )
    firm_keys = pd.DataFrame(
        {"mfr_n": ["BAXTER HEALTHCARE", "BAXTER HEALTHCARE PUERTO RICO"], "firm_key": ["F:1", "F:2"]}
    )
    matcher = IdfFirmMatcher(
        ["BAXTER HEALTHCARE", "BAXTER HEALTHCARE PUERTO RICO", "GE HEALTHCARE"], mode="max", decay=0.5
    )
    company = company_keys(
        name_reg, firm_keys, NO_RECALLS, site_keys=["F:1", "F:2"], site_matcher=matcher, site_cutoff=0.3
    )
    assert company["F:1"] == company["F:2"]


def test_site_that_changed_owner_bridges_only_via_its_main_recalling_name():
    # site 5 recalled once as SMITHS MEDICAL, then three times as ICU MEDICAL (takeover): it joins ICU's site 6, and
    # SMITHS MEDICAL's own site 4 is not chained into ICU through it
    recalls = pd.DataFrame(
        {
            "firm": [
                "Smiths Medical ASD",
                "Smiths Medical ASD",
                "Smiths Medical ASD",
                "ICU Medical",
                "ICU Medical",
                "ICU Medical",
                "ICU Medical",
            ],
            "fei": ["4", "4", "5", "5", "5", "5", "6"],
        }
    )
    company = company_keys(
        name_site_counts([]), pd.DataFrame({"mfr_n": [], "firm_key": []}), recalls, site_keys=["F:4", "F:5", "F:6"]
    )
    assert company["F:5"] == company["F:6"] and company["F:4"] != company["F:5"]


def test_name_anchored_on_a_partner_site_does_not_bridge_to_its_own_sites():
    # LUMENIS is anchored (majority) on site 1, a large partner site where it is <1% of the reports; through that own
    # key it must not chain site 1 to LUMENIS's own site 3
    name_reg = name_site_counts([("LUMENIS", "1", 3000), ("BOSTON SCIENTIFIC", "1", 300000), ("LUMENIS", "3", 1000)])
    firm_keys = pd.DataFrame({"mfr_n": ["LUMENIS", "BOSTON SCIENTIFIC"], "firm_key": ["F:1", "F:1"]})
    company = company_keys(name_reg, firm_keys, NO_RECALLS, site_keys=["F:1", "F:3"])
    assert company["F:1"] != company["F:3"]
