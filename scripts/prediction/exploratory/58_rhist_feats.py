"""Device-month feature family "rhist": details of the device's own recall
history, each recall counted from the day it is public. Per box and month T: distinct recalls public in the last
36 / 60 / 120 months, months since the last public recall (999 = none), class of the last recall (1-3, 0 = none),
any Class I in the last 60 months, number of product codes the last recall covered (breadth). Root cause is left out
on purpose: the FDA database shows the final cause, often filled in or updated after the recall became public
("Under Investigation by firm" -> final cause), so it may not have been known at the list date.
Writes data/prediction/exploratory/feat_cache/rhist.parquet (loaded by wl_features).
Usage: .venv/bin/python scripts/prediction/exploratory/58_rhist_feats.py"""
import sys

import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, ROOT + "/scripts/prediction")
from pred_rules import PRED, day_to_mi  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
BOX = ["firm_key", "product_code"]
D = pd.read_parquet(PRED / "panel_D_all.parquet", columns=[*BOX, "T"]).drop_duplicates().sort_values("T").reset_index(drop=True)
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_public", "cls", "codes"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", *BOX]].drop_duplicates().merge(rec, on="res_event_number")
rb["vm"] = rb.day_public.map(day_to_mi)               # public during month m -> in row m (row T = list of the first day of T+1)
CLASS = {"Class I": 1, "Class II": 2, "Class III": 3}
# a recall listed with two classes ("Class I|Class II") counts with the most severe one; 0 = no class given
rb["cls_n"] = rb.cls.astype(str).map(lambda c: min([CLASS[p] for p in c.split("|") if p in CLASS], default=0))
rb["breadth"] = rb.codes.map(lambda c: len(c) if hasattr(c, "__len__") and not isinstance(c, str) else len(str(c).split(";")))
rb = rb.sort_values("vm")
rb["cum"] = rb.groupby(BOX).cumcount() + 1
rb["cum1"] = (rb.cls_n == 1).groupby([rb.firm_key, rb.product_code]).cumsum()
out = D.copy()
m = pd.merge_asof(D, rb[[*BOX, "vm", "cum", "cum1", "cls_n", "breadth"]], left_on="T", right_on="vm", by=BOX, direction="backward")
out["r_m_since_last"] = (m["T"] - m.vm).fillna(999).values
out["r_last_cls"] = m.cls_n.fillna(0).values
out["r_last_breadth"] = m.breadth.fillna(0).values
cum_now, cum1_now = m.cum.fillna(0).values, m.cum1.fillna(0).values
for w in (36, 60, 120):
    mw = pd.merge_asof(D.assign(Tw=D["T"] - w).sort_values("Tw"), rb[[*BOX, "vm", "cum", "cum1"]], left_on="Tw", right_on="vm",
                       by=BOX, direction="backward").set_index([*BOX, "T"]).reindex(pd.MultiIndex.from_frame(D[[*BOX, "T"]]))
    out[f"r_n{w}"] = cum_now - mw.cum.fillna(0).values
    if w == 60:
        out["r_cls1_60"] = (cum1_now - mw.cum1.fillna(0).values > 0).astype(int)
out.to_parquet(S + "feat_cache/rhist.parquet", index=False)
print(out.drop(columns=[*BOX, "T"]).describe().T[["mean", "max"]].round(3).to_string())
