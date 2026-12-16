#!/usr/bin/env python3
"""Recall stream (spec S3, S6): every recall event initiated 2008+ with its public day, mapped onto
(firm_key, product_code) boxes (pred_rules.map_recall_boxes): the FEI box (= dominant registration number) if one
exists or the FEI site belongs to the box's company,
else the single best calibrated firm-name match within the code. Pre-2013 events serve the history side.
Writes recalls.parquet and recall_boxes_names.parquet. The table every later script reads, recall_boxes.parquet, adds the
sites a recall's device identifiers name and is written by exploratory/idboxes.py (run it after this script)."""
import io
import json
import sys
import zipfile
from collections import defaultdict

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "linking"))
from pred_rules import FREEZE, PRED, calibrated_cutoff, map_recall_boxes, public_day, ymd_to_day  # noqa: E402
from rules import NAME_DECAY_DEFAULT, IdfFirmMatcher  # noqa: E402

START = ymd_to_day("20080101")


def load(name):
    with zipfile.ZipFile(FREEZE / "raw_bulk" / name) as zf, zf.open(zf.namelist()[0]) as fh:
        return json.load(io.TextIOWrapper(fh, encoding="utf-8"))["results"]


R, E = load("device-recall.json.zip"), load("device-enforcement.json.zip")
enf = {x.get("recall_number"): x for x in E}
ev = defaultdict(list)
for r in R:
    ev[r.get("res_event_number")].append(r)
rows = []
for e, rs in ev.items():
    init = min((d for d in (ymd_to_day(r.get("event_date_initiated")) for r in rs) if d), default=None)
    if init is None or init < START:
        continue
    en = [enf[r.get("product_res_number")] for r in rs if r.get("product_res_number") in enf]
    pub, src = public_day([ymd_to_day(x.get("report_date")) for x in en], [ymd_to_day(x.get("center_classification_date")) for x in en],
                          min((d for d in (ymd_to_day(r.get("event_date_posted")) for r in rs) if d), default=None), init)
    cls = sorted({x.get("classification") for x in en if x.get("classification")})
    rows.append({"res_event_number": e, "day_init": init, "day_public": pub, "public_source": src,
                 "cls": cls[0] if len(cls) == 1 else ("|".join(cls) or "UNLABELED"),
                 "codes": ";".join(sorted({(r.get("product_code") or "").strip().upper() for r in rs} - {""})),
                 "fei": (rs[0].get("firm_fei_number") or "").strip(), "firm": rs[0].get("recalling_firm") or "",
                 "reason": max((r.get("reason_for_recall") or "" for r in rs), key=len),
                 "root_cause": rs[0].get("root_cause_description") or ""})
REC = pd.DataFrame(rows)
REC.to_parquet(PRED / "recalls.parquet", index=False)

BN = pd.read_parquet(PRED / "box_names.parquet")
# FEI box if one exists, else the single best name match in mode "min" (final review C2; no event_keys union)
matcher = IdfFirmMatcher(sorted(BN.mfr_n.unique()), mode="min", decay=NAME_DECAY_DEFAULT)
SC = pd.read_parquet(PRED / "site_company.parquet")
RB = map_recall_boxes(REC, BN, matcher, calibrated_cutoff("min"), site_company=dict(zip(SC.site_key, SC.company_key))).drop_duplicates(["res_event_number", "firm_key", "product_code"])
RB.to_parquet(PRED / "recall_boxes_names.parquet", index=False)      # exploratory/idboxes.py completes it to recall_boxes.parquet
mapped = REC.res_event_number.isin(RB.res_event_number)
print(f"events 2008+: {len(REC):,} (public source: {REC.public_source.value_counts().to_dict()})")
print(f"mapped onto >= 1 box: {mapped.mean():.1%}; 2013+: {mapped[REC.day_init >= ymd_to_day('20130101')].mean():.1%}; "
      f"boxes per mapped event median {RB.groupby('res_event_number').size().median():.0f}, via {RB.via.value_counts().to_dict()}")
