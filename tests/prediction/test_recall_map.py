import pandas as pd

from pred_rules import map_recall_boxes
from rules import IdfFirmMatcher

BOX_NAMES = pd.DataFrame(
    {
        "firm_key": ["F:1", "N:BAXRTER HEALTHCARE", "F:7", "F:8"],
        "product_code": ["FRN"] * 4,
        "mfr_n": ["BAXTER HEALTHCARE", "BAXRTER HEALTHCARE", "GE HEALTHCARE", "SMITHS MEDICAL"],
        "reg_no_dom": ["1314492", None, "2183553", "3012307"],
    }
)
MATCHER = IdfFirmMatcher(sorted(BOX_NAMES.mfr_n), mode="min", decay=0.5)


def test_fei_box_wins_and_leading_zeros_ignored():
    recalls = pd.DataFrame(
        {"res_event_number": ["e1"], "codes": ["FRN"], "fei": ["0001314492"], "firm": ["Baxter Healthcare Corporation"]}
    )
    mapped = map_recall_boxes(recalls, BOX_NAMES, MATCHER, cutoff=0.3)
    assert mapped[["firm_key", "via"]].values.tolist() == [["F:1", "fei"]]


def test_without_fei_only_best_name_key():
    # review C2: no spreading onto every box that shares a generic word
    recalls = pd.DataFrame(
        {"res_event_number": ["e2"], "codes": ["FRN"], "fei": [""], "firm": ["Baxter Healthcare Corporation"]}
    )
    mapped = map_recall_boxes(recalls, BOX_NAMES, MATCHER, cutoff=0.3)
    assert mapped.firm_key.tolist() == ["F:1"] and mapped.via.tolist() == ["name"]


def test_unrelated_firm_not_mapped():
    recalls = pd.DataFrame(
        {"res_event_number": ["e3"], "codes": ["FRN"], "fei": [""], "firm": ["Spine Smith Holdings"]}
    )
    assert len(map_recall_boxes(recalls, BOX_NAMES, MATCHER, cutoff=0.3)) == 0
