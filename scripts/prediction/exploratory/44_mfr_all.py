"""EXPLORATORY (step A3, laptop): every manufacturer narrative of a report with a device box, visible (rule D: the last
follow-up that carries manufacturer text) up to 2020-12 (report stream from 2013-01; test years untouched), firm tokens masked as in
42_mfr_label_sample, truncated to 1,200 characters (the reader sees 256 tokens). Input for the distilled reader on the server (43_mfr_distill).
Writes data/prediction/exploratory/mfr_all.parquet (mdr_report_key, firm_key, product_code, mi, text), streamed per file.
Usage: .venv/bin/python scripts/prediction/exploratory/44_mfr_all.py"""
import glob
import re
import sys
from datetime import date

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/"
sys.path.insert(0, ROOT + "scripts/prediction")
from pred_rules import PRED, day_to_mi  # noqa: E402

D0, D1 = date(2011, 1, 1).toordinal(), date(2021, 1, 1).toordinal()
FK = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]]
PAT = {}


def mask(text, firm):
    if firm not in PAT:
        toks = sorted({w for w in re.findall(r"[A-Za-z0-9]{4,}", firm or "")}, key=len, reverse=True)
        PAT[firm] = re.compile("|".join(re.escape(t) for t in toks), flags=re.I) if toks else None
    return PAT[firm].sub("[FIRM]", text) if PAT[firm] is not None else text


writer, n = None, 0
for f in sorted(glob.glob(str(PRED / "reports" / "*.parquet"))):
    r = pd.read_parquet(f, columns=["mdr_report_key", "product_code", "mfr_n"])
    r = r[r.product_code != ""].merge(FK, on="mfr_n")
    t = pd.read_parquet(f.replace("/reports/", "/texts/"), columns=["mdr_report_key", "kind", "day", "text"])
    t = t[(t.kind == "mfr") & t.mdr_report_key.isin(set(r.mdr_report_key))]
    if not len(t):
        continue
    t = t.groupby("mdr_report_key").agg(day=("day", "max"), text=("text", " ".join)).reset_index()
    t = t[(t.day >= D0) & (t.day < D1) & (t.text.str.strip().str.len() >= 40)]
    x = r.merge(t, on="mdr_report_key")
    if not len(x):
        continue
    x["mi"] = x.day.map(day_to_mi).astype("int32")
    x["text"] = [mask(a[:3000], b)[:1200] for a, b in zip(x.text, x.mfr_n)]
    tab = pa.Table.from_pandas(x[["mdr_report_key", "firm_key", "product_code", "mi", "text"]], preserve_index=False)
    if writer is None:
        writer = pq.ParquetWriter(ROOT + "data/prediction/exploratory/mfr_all.parquet", tab.schema, compression="zstd")
    writer.write_table(tab)
    n += len(x)
writer.close()
print(f"manufacturer narratives up to 2020 with a device box: {n:,}", flush=True)
