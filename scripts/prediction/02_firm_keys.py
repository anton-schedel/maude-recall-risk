#!/usr/bin/env python3
"""Firm keys (spec S2): manufacturer names anchored on their majority registration number (site key), sites grouped
into companies (pred_rules.company_keys, amendment 2026-10-18) -> firm_keys.parquet (mfr_n, firm_key = company,
site_key), site_company.parquet (every site key incl. recall FEIs -> company); per box (company, product_code) the
names and dominant registration number -> box_names.parquet."""
import io
import json
import sys
import zipfile

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "linking"))
from pred_rules import FREEZE, PRED, attach_name_keys, calibrated_cutoff, company_keys, firm_key_table  # noqa: E402
from rules import NAME_DECAY_DEFAULT, IdfFirmMatcher  # noqa: E402

parts = [pd.read_parquet(f, columns=["mfr_n", "reg_no", "source", "product_code"]) for f in sorted((PRED / "reports").glob("*.parquet"))]
counts = pd.concat([p.groupby(["mfr_n", "reg_no", "source", "product_code"]).size().rename("n").reset_index() for p in parts])
counts = counts.groupby(["mfr_n", "reg_no", "source", "product_code"]).n.sum().reset_index()
fk = firm_key_table(counts[["mfr_n", "reg_no", "source", "n"]])
# second pass (spec S2): unanchored names (misspellings from user-facility reports) -> best anchored key in the same code
pre = counts[counts.product_code != ""].merge(fk, on="mfr_n")[["firm_key", "product_code", "mfr_n"]].drop_duplicates()
# only names without evidence of their own (fewer than 3 manufacturer reports) may be attached; mode "min" so a generic
# anchored name cannot absorb other firms (final review C1)
mfr_n_reports = counts[counts.source == "Manufacturer report"].groupby("mfr_n").n.sum()
eligible = set(fk.mfr_n) - set(mfr_n_reports[mfr_n_reports >= 3].index)
matcher = IdfFirmMatcher(sorted(fk.mfr_n.unique()), mode="min", decay=NAME_DECAY_DEFAULT)
remap = attach_name_keys(pre, matcher, calibrated_cutoff("min"), eligible)
n_before = fk.firm_key.nunique()
fk["firm_key"] = [remap.get(n, k) for n, k in zip(fk.mfr_n, fk.firm_key)]
print(f"name attachment: {len(remap):,} names re-keyed, firm keys {n_before:,} -> {fk.firm_key.nunique():,}", flush=True)
# sites -> companies: two-sided name links (10% of the name's and of the site's manufacturer reports) resembling the
# site's main name, and recalling firms with several FEIs (each site via its main recalling name); thresholds checked against the judges' firm verdicts (docs/prediction-baselines-2026-10.md)
with zipfile.ZipFile(FREEZE / "raw_bulk" / "device-recall.json.zip") as zf, zf.open(zf.namelist()[0]) as fh:
    R = json.load(io.TextIOWrapper(fh, encoding="utf-8"))["results"]
rec = pd.DataFrame({"firm": [r.get("recalling_firm") or "" for r in R], "fei": [(r.get("firm_fei_number") or "").strip() for r in R]})
mr = counts[(counts.source == "Manufacturer report") & counts.reg_no.str.fullmatch(r"\d+") & (counts.mfr_n != "")]
name_reg = mr.groupby(["mfr_n", "reg_no"]).n.sum().reset_index()
sites = sorted(set(fk.firm_key) | {"F:" + r for r in name_reg.reg_no} | {"F:" + f.lstrip("0") for f in rec.fei if f.lstrip("0")})
site_matcher = IdfFirmMatcher(sorted(set(fk.mfr_n) | set(name_reg.mfr_n)), mode="max", decay=NAME_DECAY_DEFAULT)
comp = company_keys(name_reg, fk, rec, sites, min_reports=3, min_share=0.1, min_site_share=0.1,
                    site_matcher=site_matcher, site_cutoff=calibrated_cutoff("max"))
pd.DataFrame({"site_key": list(comp), "company_key": list(comp.values())}).to_parquet(PRED / "site_company.parquet", index=False)
fk["site_key"] = fk.firm_key
fk["firm_key"] = fk.site_key.map(comp)
print(f"companies: {fk.site_key.nunique():,} site keys -> {fk.firm_key.nunique():,} company keys", flush=True)
fk.to_parquet(PRED / "firm_keys.parquet", index=False)
boxes = counts.merge(fk, on="mfr_n")
boxes = boxes[boxes.product_code != ""]
dom = (boxes[boxes.source == "Manufacturer report"].groupby(["firm_key", "product_code", "reg_no"]).n.sum()
       .reset_index().sort_values("n", ascending=False).drop_duplicates(["firm_key", "product_code"])
       .rename(columns={"reg_no": "reg_no_dom"})[["firm_key", "product_code", "reg_no_dom"]])
bn = boxes[["firm_key", "product_code", "mfr_n"]].drop_duplicates().merge(dom, on=["firm_key", "product_code"], how="left")
bn.to_parquet(PRED / "box_names.parquet", index=False)
print(f"names {len(fk):,} -> firm keys {fk.firm_key.nunique():,} (F: {fk.firm_key.str.startswith('F:').mean():.1%}); "
      f"boxes {bn[['firm_key', 'product_code']].drop_duplicates().shape[0]:,}")
