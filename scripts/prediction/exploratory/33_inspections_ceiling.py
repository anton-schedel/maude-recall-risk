"""EXPLORATORY (P4 ceiling check): do FDA device inspections reach the recalls without history?
Inspections (FDA Data Dashboard, downloaded 2026-10-25, data/external/fda_dashboard_2026-10-25/) linked by FEI -> company
key (site_company.parquet). Visible 180 days after the inspection end date (no publication date in the Dashboard;
the FMD-145 letter comes a median 52 days after the end, 90% within 360). Window: inspections ending in
[T - 180 - 730, T - 180), i.e. visible and at most about two years old.
A. Recalls 2018-2020: share whose company had a device inspection / an OAI / a 483 citation in the window before
   initiation, with vs without recall history.
B. No-history device-months 2017-2019: share recalled within 12 months by inspection status of the company.
Usage: .venv/bin/python scripts/prediction/exploratory/33_inspections_ceiling.py"""
import sys
from datetime import date

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis/"
sys.path.insert(0, ROOT + "scripts/prediction")
from pred_rules import PRED, VAL_END_MI, VAL_START_MI, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402

X = ROOT + "data/external/fda_dashboard_2026-10-25/"
BOX = ["firm_key", "product_code"]
EMB, WIN = 180, 730
sc = pd.read_parquet(PRED / "site_company.parquet")
fei2co = {}
for s, c in zip(sc.site_key, sc.company_key):
    if s.startswith("F:") and s[2:].lstrip("0"):
        fei2co.setdefault(s[2:].lstrip("0"), c)
I = pd.read_excel(X + "inspections_classifications.xlsx")
I = I[I["Product Type"].astype(str).str.contains("Device")]
I["company"] = I["FEI Number"].astype(str).str.lstrip("0").map(fei2co)
I["end"] = pd.to_datetime(I["Inspection End Date"], errors="coerce").map(lambda t: t.toordinal() if pd.notna(t) else np.nan)
I["oai"] = I.Classification.astype(str).str.contains("OAI")
I["cited"] = I["Posted Citations"].astype(str).eq("Yes")
print(f"device inspection rows {len(I):,}; linked to a company key {I.company.notna().mean():.1%}", flush=True)
I = I.dropna(subset=["company", "end"]).groupby(["company", "Inspection ID"]).agg(end=("end", "first"), oai=("oai", "any"), cited=("cited", "any")).reset_index()
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
WH = set(h.res_event_number)
v = rb[(rb.day_init >= date(2018, 1, 1).toordinal()) & (rb.day_init < date(2021, 1, 1).toordinal())]
m = v[[*BOX, "res_event_number", "day_init"]].merge(I, left_on="firm_key", right_on="company")
m = m[(m.end < m.day_init - EMB) & (m.end >= m.day_init - EMB - WIN)]
g = m.groupby("res_event_number").agg(insp=("end", "size"), oai=("oai", "any"), cited=("cited", "any"))
ev = v.drop_duplicates("res_event_number")[["res_event_number"]].assign(hist=lambda d: d.res_event_number.isin(WH))
ev = ev.merge(g, on="res_event_number", how="left").fillna({"insp": 0, "oai": False, "cited": False})
for hh, x in ev.groupby("hist"):
    print(f"recalls 2018-2020 history={hh}: n={len(x)}; company inspected in window {(x.insp > 0).mean():.1%}; "
          f"with 483 citations {x.cited.astype(bool).mean():.1%}; OAI {x.oai.astype(bool).mean():.1%}", flush=True)
P = pd.read_parquet(PRED / "panel_D_all.parquet", columns=[*BOX, "T", "hist36"]).drop_duplicates([*BOX, "T"])
P = P[(P["T"] >= VAL_START_MI - 12) & (P["T"] <= VAL_END_MI - 12) & (P.hist36 == 0)].copy()
P["t0"] = P["T"].map(mi_to_day)
P["y"] = label_known_at(P, rb, cutoff_day=mi_to_day(VAL_END_MI + 1) + 400, horizon_days=365).values
Ic = I.sort_values("end")
st = []
for T, x in P.groupby("T"):
    t0 = mi_to_day(T)
    w = Ic[(Ic.end < t0 - EMB) & (Ic.end >= t0 - EMB - WIN)].groupby("company").agg(n=("end", "size"), oai=("oai", "any"), cited=("cited", "any"))
    x = x.merge(w, left_on="firm_key", right_index=True, how="left")
    st.append(x)
B = pd.concat(st)
B["status"] = np.select([B.oai.fillna(False).astype(bool), B.cited.fillna(False).astype(bool), B.n.fillna(0) > 0],
                        ["OAI", "VAI/NAI with 483 citations", "inspected, no citations"], "not inspected")
print("\nno-history device-months 2017-2019, recalled within 12 months:")
print(B.groupby("status").y.agg(["size", "mean"]).round(4).to_string())
