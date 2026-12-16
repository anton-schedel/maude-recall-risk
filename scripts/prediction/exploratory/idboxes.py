"""The recall-to-box table every script reads: recall_boxes.parquet (baselines sections 81 to 84).

`03_recall_stream.py` ties a recall to boxes (site key x product code) of its own product codes by FEI, else by the best
firm name, and writes recall_boxes_names.parquet. For a firm with several sites this can hit the wrong one (Medtronic's
insulin pump recalls were tied to "Medtronic Diabetes", the reports sit under "Medtronic MiniMed"). Here a recall also
gets the boxes its device identifiers name. Such a box is added (via = "identifier") when all three hold:
  - the box has the same registered owner as the recall (`owners.py`, `reglist.recall_owner`),
  - its product code is one the recall names,
  - at least MIN_REPORTS distinct reports in it match the recall through the linking tiers T1-T3 (UDI, lot / serial
    token, catalog or model family, brand, premarket number; candidate table of the linking study, no judge) and were
    received before the list date of the month of initiation.
All evidence is older than the recall's initiation, so the link can be used from the day the recall is public.
Tested and left out: boxes under another product code (they break the unit firm x product code; section 82).
Limits: owner of the listings of 2013 and 2026; at most 5,000 reports per recall and sub-tier in the candidate table;
recalls initiated before 2013 are not in it and keep the table by names.

Run after 02, 03 and `owners.py`, before 05 and the feature scripts.
Writes bench/identifier_boxes.parquet (every candidate box with its properties; about 20 minutes, one pass over all
reports) and data/prediction/recall_boxes.parquet.
Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/idboxes.py [cached]
       cached: take the stored identifier_boxes.parquet and only write recall_boxes.parquet"""
import glob
import sys

import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
import reglist  # noqa: E402
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402

BOX = ["firm_key", "product_code"]
OUT = reglist.OUT
PATH = OUT + "identifier_boxes.parquet"
NAMES = PRED / "recall_boxes_names.parquet"
CAND = ROOT + "/data/linking/candidates/candidate_table.parquet"
MIN_REPORTS = 3
TIERS = ["T1", "T2", "T3"]


def candidates():
    """boxes with at least MIN_REPORTS identifier-matched reports of a recall that the table by names does not tie to it"""
    rec = pd.read_parquet(PRED / "recalls.parquet")
    rec["rowner"] = reglist.recall_owner(rec)
    rec["list_day"] = rec.day_init.map(day_to_mi).map(mi_to_day)
    P = pd.read_parquet(CAND, columns=["res_event_number", "subtier", "mdr_report_key", "day"], filters=[("tier", "in", TIERS)])
    P = P.merge(rec[["res_event_number", "list_day"]], on="res_event_number")
    P = P[P.day < P.list_day]
    keys = set(P.mdr_report_key)
    R = []
    for f in sorted(glob.glob(str(PRED / "reports" / "*.parquet"))):
        x = pd.read_parquet(f, columns=["mdr_report_key", "product_code", "mfr_n"])
        x["mdr_report_key"] = x.mdr_report_key.astype(str)
        R.append(x[x.mdr_report_key.isin(keys)])
    R = pd.concat(R).drop_duplicates("mdr_report_key")
    R = R.merge(pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]].drop_duplicates("mfr_n"), on="mfr_n")
    P = P.merge(R[["mdr_report_key", *BOX]], on="mdr_report_key")
    P = P[P.product_code.fillna("") != ""]
    k = ["res_event_number", *BOX]
    g = P.drop_duplicates([*k, "mdr_report_key"]).groupby(k).size().rename("n_reports").reset_index()
    sub = P[[*k, "subtier"]].drop_duplicates().sort_values("subtier").groupby(k).subtier.agg("|".join).rename("subtiers").reset_index()
    g = g[g.n_reports >= MIN_REPORTS].merge(sub, on=k)
    rb = pd.read_parquet(NAMES)
    tied, tied_key = set(zip(rb.res_event_number, rb.firm_key, rb.product_code)), set(zip(rb.res_event_number, rb.firm_key))
    g = g[[t not in tied for t in zip(g.res_event_number, g.firm_key, g.product_code)]]
    g = g.merge(pd.read_parquet(OUT + "box_owner.parquet")[[*BOX, "owner"]], on=BOX, how="left").merge(rec[["res_event_number", "rowner", "codes"]], on="res_event_number")
    g["same_owner"] = g.owner.notna() & g.rowner.notna() & (g.owner.astype(str) == g.rowner.astype(str))
    g["same_key"] = [t in tied_key for t in zip(g.res_event_number, g.firm_key)]
    g["code_named"] = [c in str(cs).split(";") for c, cs in zip(g.product_code, g.codes)]
    g = g.drop(columns="codes")
    g.to_parquet(PATH, index=False)
    return g


def main():
    g = pd.read_parquet(PATH) if "cached" in sys.argv[1:] else candidates()
    names = pd.read_parquet(NAMES)
    add = g[g.same_owner & g.code_named][["res_event_number", *BOX]].assign(via="identifier")
    rb = pd.concat([names, add[names.columns]], ignore_index=True)
    assert not rb.duplicated(["res_event_number", *BOX]).any()
    rb.to_parquet(PRED / "recall_boxes.parquet", index=False)
    print(f"candidate boxes {len(g):,} for {g.res_event_number.nunique():,} recalls; added (same owner, code named by the recall) {len(add):,} "
          f"for {add.res_event_number.nunique():,} recalls; recall_boxes.parquet {len(names):,} -> {len(rb):,} rows; "
          f"recalls tied to a box {names.res_event_number.nunique():,} -> {rb.res_event_number.nunique():,}")


if __name__ == "__main__":
    main()
