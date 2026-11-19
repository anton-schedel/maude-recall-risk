"""EXPLORATORY (premise check A, Anton 2026-10-25): does the manufacturer's own narrative signal the decision process
before a recall of a device WITHOUT recall history? Sample of manufacturer narratives ("Additional Manufacturer
Narrative", text kind "mfr", visible under rule D at the last follow-up) for an LLM (36_capa_llm.py).
Recalls initiated 2014-2016 (training era, keeps the validation years clean) without a recall of the device public in
the 36 months before. Reports of the recalled device by visibility of the manufacturer text relative to initiation:
  near  0-6 months before   |  mid  6-12 months before  |  far  24-48 months before (same devices: the within-device
  timing control)  |  control: devices of the same product codes without any recall from 36 months before to 24 months
  after the text became visible.
Only text visible BEFORE initiation; at most 5 reports per recall and bin; firm name tokens masked.
Writes data/prediction/exploratory/capa_sample.parquet.
Usage: .venv/bin/python scripts/prediction/exploratory/35_capa_sample.py"""
import glob
import re
import sys
from datetime import date

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis/"
sys.path.insert(0, ROOT + "scripts/prediction")
from pred_rules import PRED  # noqa: E402

BOX = ["firm_key", "product_code"]
D0, D1 = date(2014, 1, 1).toordinal(), date(2017, 1, 1).toordinal()
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
cases = rb[(rb.day_init >= D0) & (rb.day_init < D1) & ~rb.res_event_number.isin(set(h.res_event_number))]
print(f"no-history recalls 2014-2016: {cases.res_event_number.nunique():,} on {cases[BOX].drop_duplicates().shape[0]:,} devices", flush=True)
codes = set(cases.product_code)
FK = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]]
rows = []
for f in sorted(glob.glob(str(PRED / "reports" / "*.parquet"))):
    r = pd.read_parquet(f, columns=["mdr_report_key", "product_code", "mfr_n"])
    r = r[r.product_code.isin(codes)].merge(FK, on="mfr_n")
    if not len(r):
        continue
    t = pd.read_parquet(f.replace("/reports/", "/texts/"), columns=["mdr_report_key", "kind", "day", "text"])
    t = t[(t.kind == "mfr") & t.mdr_report_key.isin(set(r.mdr_report_key))]
    t = t.groupby("mdr_report_key").agg(day=("day", "max"), text=("text", " ".join)).reset_index()
    t = t[(t.day >= D0 - 4 * 365) & (t.day < D1)]
    rows.append(r.merge(t, on="mdr_report_key"))
R = pd.concat(rows)
R = R[R.text.str.strip().str.len() >= 40]
print(f"reports with a manufacturer narrative in the product codes: {len(R):,}", flush=True)
# case bins
m = R.merge(cases[[*BOX, "res_event_number", "day_init"]], on=BOX)
m["rel"] = m.day_init - m.day
m["bin"] = np.select([(m.rel > 0) & (m.rel <= 182), (m.rel > 182) & (m.rel <= 365), (m.rel > 730) & (m.rel <= 1461)], ["near", "mid", "far"], "")
m = m[m.bin != ""]
m = m.sample(frac=1, random_state=0).groupby(["res_event_number", "bin"]).head(5)
# controls: devices of the same codes with no recall from 36 months before to 24 months after the text day
allrec = rb[[*BOX, "day_init"]]
c = R[~R.set_index(BOX).index.isin(set(map(tuple, cases[BOX].values)))].copy()
c = c.sample(min(len(c), 60000), random_state=1)
x = c.merge(allrec, on=BOX, how="left")
bad = x[(x.day_init >= x.day - 1096) & (x.day_init <= x.day + 730)].mdr_report_key
c = c[~c.mdr_report_key.isin(set(bad)) & (c.day >= D0)]
c = c.assign(bin="control", res_event_number="", rel=np.nan).sample(frac=1, random_state=2).groupby(BOX).head(3)
take = {"near": 1200, "mid": 600, "far": 1000, "control": 1200}
S = pd.concat([m[m.bin == b].sample(min(n, (m.bin == b).sum()), random_state=3) for b, n in take.items() if b != "control"]
              + [c.sample(min(take["control"], len(c)), random_state=4)])


def mask(text, firm):
    for tok in sorted({w for w in re.findall(r"[A-Za-z0-9]{4,}", firm or "")}, key=len, reverse=True):
        text = re.sub(re.escape(tok), "[FIRM]", text, flags=re.I)
    return text


S["text"] = [mask(t, f)[:3000] for t, f in zip(S.text, S.mfr_n)]
S["item_id"] = [f"c{i:05d}" for i in range(len(S))]
S[["item_id", "bin", "res_event_number", "firm_key", "product_code", "mdr_report_key", "day", "rel", "text"]].to_parquet(
    ROOT + "data/prediction/exploratory/capa_sample.parquet", index=False)
print(S.groupby("bin").agg(n=("item_id", "size"), recalls=("res_event_number", "nunique"), devices=("firm_key", "nunique")).to_string(), flush=True)
