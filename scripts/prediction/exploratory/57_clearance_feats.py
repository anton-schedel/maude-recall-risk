"""EXPLORATORY: device-month feature family "clear" from clearances.parquet (55) for the watch-list harness (53).
Per box and month T (clearances visible at the end of T): months since the last clearance (any / 510(k) / PMA design,
process or location supplement; 999 = none), counts in the last 12 / 24 / 60 months (any), ever (any), and per product
code the number of distinct companies with a clearance in the last 24 months (new competitors).
Writes data/prediction/exploratory/feat_cache/clear.parquet
Usage: .venv/bin/python scripts/prediction/exploratory/57_clearance_feats.py"""
import sys

import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
sys.path.insert(0, ROOT + "/scripts/prediction")
from pred_rules import PRED, day_to_mi  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
BOX = ["firm_key", "product_code"]
D = pd.read_parquet(PRED / "panel_D_all.parquet", columns=[*BOX, "T"]).drop_duplicates()
K = pd.read_parquet(S + "clearances.parquet")
K["vm"] = K.day.map(day_to_mi)
groups = {"any": K, "510k": K[K.kind == "510k"],
          "pmachg": K[(K.kind == "pma_supp") & K.reason.str.contains("Design|Process|Location")]}
d = D.sort_values("T").reset_index(drop=True)
out = d.copy()
for nm, k in groups.items():
    k = k[[*BOX, "vm"]].sort_values("vm").copy()
    k["cum"] = k.groupby(BOX).cumcount() + 1
    m = pd.merge_asof(d, k, left_on="T", right_on="vm", by=BOX, direction="backward")
    out[f"clr_m_since_{nm}"] = (m["T"] - m.vm).fillna(999).values
    if nm == "any":
        out["clr_ever"] = m.cum.fillna(0).values
        for w in (12, 24, 60):
            mw = pd.merge_asof(d.assign(Tw=d["T"] - w).sort_values("Tw"), k, left_on="Tw", right_on="vm", by=BOX, direction="backward")
            mw = mw.set_index(["firm_key", "product_code", "T"]).cum.fillna(0)
            out[f"clr_n{w}"] = out.clr_ever.values - mw.reindex(pd.MultiIndex.from_frame(d[BOX + ["T"]])).values
# competitors: distinct companies with a clearance in the code in the last 24 months
kc = K[[*BOX, "vm"]].drop_duplicates()
rows = []
for T in sorted(d["T"].unique()):
    x = kc[(kc.vm <= T) & (kc.vm > T - 24)].groupby("product_code").firm_key.nunique()
    rows.append(x.rename("clr_code_firms24").reset_index().assign(T=T))
out = out.merge(pd.concat(rows), on=["product_code", "T"], how="left")
out["clr_code_firms24"] = out.clr_code_firms24.fillna(0)
out.to_parquet(S + "feat_cache/clear.parquet", index=False)
print(out.describe().T[["mean", "50%", "max"]].round(2).to_string())
