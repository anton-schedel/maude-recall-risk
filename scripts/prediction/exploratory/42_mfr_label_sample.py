"""EXPLORATORY (step A2): label sample for distilling the manufacturer-narrative reader. 40,000 manufacturer narratives
(text kind "mfr", visible under rule D) of reports received up to 2016 (training era; the report stream starts 2013-01), at most 30 per device box, firm
name tokens masked. LLM labels by 36_mfr_llm_labels.py, then a small model learns them.
Writes data/prediction/exploratory/mfr_label_sample.parquet
Usage: .venv/bin/python scripts/prediction/exploratory/42_mfr_label_sample.py"""
import glob
import re
import sys
from datetime import date

import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/"
sys.path.insert(0, ROOT + "scripts/prediction")
from pred_rules import PRED  # noqa: E402

D0, D1 = date(2011, 1, 1).toordinal(), date(2017, 1, 1).toordinal()
FK = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]]
parts = []
for f in sorted(glob.glob(str(PRED / "reports" / "*.parquet"))):
    r = pd.read_parquet(f, columns=["mdr_report_key", "day_received", "product_code", "mfr_n"])
    r = r[(r.day_received >= D0) & (r.day_received < D1) & (r.product_code != "")].merge(FK, on="mfr_n")
    if not len(r):
        continue
    t = pd.read_parquet(f.replace("/reports/", "/texts/"), columns=["mdr_report_key", "kind", "day", "text"])
    t = t[(t.kind == "mfr") & t.mdr_report_key.isin(set(r.mdr_report_key))]
    t = t.groupby("mdr_report_key").agg(day=("day", "max"), text=("text", " ".join)).reset_index()
    t = t[(t.day < D1) & (t.text.str.strip().str.len() >= 40)]
    parts.append(r.merge(t, on="mdr_report_key").sample(frac=0.25, random_state=0))
R = pd.concat(parts)
R = R.sample(frac=1, random_state=1).groupby(["firm_key", "product_code"]).head(30)
S = R.sample(min(40000, len(R)), random_state=2).copy()


def mask(text, firm):
    for tok in sorted({w for w in re.findall(r"[A-Za-z0-9]{4,}", firm or "")}, key=len, reverse=True):
        text = re.sub(re.escape(tok), "[FIRM]", text, flags=re.I)
    return text


S["text"] = [mask(t, f)[:3000] for t, f in zip(S.text, S.mfr_n)]
S["item_id"] = [f"m{i:06d}" for i in range(len(S))]
S[["item_id", "firm_key", "product_code", "mdr_report_key", "day", "text"]].to_parquet(ROOT + "data/prediction/exploratory/mfr_label_sample.parquet", index=False)
print(f"label sample {len(S):,} narratives over {S[['firm_key', 'product_code']].drop_duplicates().shape[0]:,} devices, "
      f"{S.product_code.nunique():,} product codes", flush=True)
