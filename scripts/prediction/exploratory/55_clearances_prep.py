"""EXPLORATORY (new information source, 2026-10-27): new market clearances per device box. openFDA bulk 510(k) and PMA
(data/external/openfda_2026-10-27/, export 2026-10-26). A clearance = a 510(k) decision (substantially equivalent) or a
PMA original / supplement approval, visible 30 days after the decision.
Link to a device box (company key, product code), in this order:
1. learned from IDs, time-correct: MAUDE reports cite the 510(k) / PMA number of their device (report index pma_pmn).
   For a clearance of applicant A in product code P, the company whose reports (received before the clearance is
   visible) cite A's clearances in P most often; for a PMA supplement this includes its own P number. This follows
   the applicant to the unit of the group that actually reports on its devices (e.g. MEDTRONIC -> HEARTWARE).
   (Tried and dropped: the same over the applicant's clearances in any code when it has none in P yet: 78.8% correct,
   below the name fallback's 83.2%.)
2. registration & listing (openFDA snapshot 2026-10-26): sites that list the clearance's number with the role
   complaint file establishment (21 CFR 820.198, the unit that files the MDRs), manufacturer or specification developer
   (not contract manufacturers / sterilizers, relabelers, exporters) -> company keys via site_company, kept if the company
   has a box in the code; one company with the complaint-file role, else exactly one company, else no link.
3. fallback, names: IDF firm matcher restricted to the names of the same product code (box_names), mode "min" with its
   calibrated cutoff (mode "max" linked wrong firms in a spot check).
Order chosen on the check below: learned before listing (where both exist and disagree, learned is right more often).
Check (uses future reports, evaluation only): agreement with the companies that cite the clearance's own number
(>= 3 reports). For PMA supplements the learned link and the check share the P number, so the independent figure is
the one for 510(k)s. The openFDA registration / FEI numbers were tried and dropped: they are attached per product
(median 7, up to 126 sites per clearance), not per clearance.
Writes data/prediction/exploratory/clearances.parquet (firm_key, product_code, day, kind, number, link, reason, ...).
Usage: .venv/bin/python scripts/prediction/exploratory/55_clearances_prep.py"""
import glob
import json
import re
import sys
from datetime import date

import numpy as np
import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/linking")
from pred_rules import PRED, calibrated_cutoff  # noqa: E402
from rules import NAME_DECAY_DEFAULT, IdfFirmMatcher, norm_firm  # noqa: E402

X = ROOT + "/data/external/openfda_2026-10-27/"
day = lambda s: date(int(s[:4]), int(s[5:7]), int(s[8:10])).toordinal() if s and len(s) >= 10 else None
rows = []
for r in json.load(open(X + "device-510k-0001-of-0001.json"))["results"]:
    if (r.get("decision_code") or "").startswith("SE"):
        rows.append(("510k", r.get("k_number"), r.get("applicant") or "", r.get("product_code") or "", r.get("decision_date"),
                     r.get("clearance_type") or "", ""))
for r in json.load(open(X + "device-pma-0001-of-0001.json"))["results"]:
    if (r.get("decision_code") or "") in ("APPR", "APCB", "APRL", "APWD", "OK30"):
        kind = "pma_supp" if r.get("supplement_number") else "pma_orig"
        rows.append((kind, r.get("pma_number"), r.get("applicant") or "", r.get("product_code") or "", r.get("decision_date"),
                     r.get("supplement_type") or "", r.get("supplement_reason") or ""))
K = pd.DataFrame(rows, columns=["kind", "number", "applicant", "product_code", "decision_date", "supplement_type", "reason"])
K["day"] = K.decision_date.map(day)
K = K.dropna(subset=["day"]).reset_index(drop=True)
K["day"] = K.day.astype(int) + 30
K["app_n"] = K.applicant.map(norm_firm)
print("clearances:", K.kind.value_counts().to_dict(), flush=True)

# 2. name link (fallback)
bn = pd.read_parquet(PRED / "box_names.parquet")
matcher = IdfFirmMatcher(sorted(bn.mfr_n.unique()), mode="min", decay=NAME_DECAY_DEFAULT)
nid = {n: i for i, n in enumerate(matcher.names)}
cut = calibrated_cutoff("min")
name_key = {}
for code, g in bn.groupby("product_code"):
    apps = K.app_n[K.product_code == code].unique()
    if not len(apps):
        continue
    cand = [nid[n] for n in g.mfr_n.unique()]
    k_of = dict(zip(g.mfr_n, g.firm_key))
    for a in apps:
        m = matcher.match(a, ("box", code), cand, cut)[:1]
        if m:
            name_key[(code, a)] = k_of[m[0][1]]
K["name_key"] = [name_key.get((c, a)) for c, a in zip(K.product_code, K.app_n)]

# citations: reports naming a 510(k) / PMA number, with company key, box code and day received
parts = []
for f in sorted(glob.glob(ROOT + "/data/linking/report_index/*.csv.gz")):
    r = pd.read_csv(f, usecols=["mdr_report_key", "date_received", "product_code", "pma_pmn"], dtype=str, keep_default_na=False)
    parts.append(r[r.pma_pmn.str.match(r"^[KP]\d{6}$")])
I = pd.concat(parts)
rep = pd.concat([pd.read_parquet(f, columns=["mdr_report_key", "mfr_n"]) for f in sorted(glob.glob(str(PRED / "reports" / "*.parquet")))])
rep["mdr_report_key"] = rep.mdr_report_key.astype(str)
fk = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]]
I = I.merge(rep, on="mdr_report_key").merge(fk, on="mfr_n")
I["rday"] = pd.to_datetime(I.date_received, format="%Y%m%d", errors="coerce").map(lambda t: t.toordinal() if pd.notna(t) else np.nan)
I = I.dropna(subset=["rday"])
I["rday"] = I.rday.astype("int64")      # merge_asof below needs the same integer type as the clearance day
print(f"reports citing a 510(k) / PMA number: {len(I):,}", flush=True)

# 1. learned link: per clearance, the company with the most citations of the applicant's numbers in the same code
# among reports received before the clearance is visible
own = K[["number", "app_n", "product_code"]].drop_duplicates()
C = I.rename(columns={"pma_pmn": "number"}).merge(own, on=["number", "product_code"])[["app_n", "product_code", "firm_key", "rday"]]
C = C.sort_values("rday")
C["cum"] = C.groupby(["app_n", "product_code", "firm_key"]).cumcount() + 1
QC = K[["app_n", "product_code", "day"]].reset_index().merge(C[["app_n", "product_code", "firm_key"]].drop_duplicates(), on=["app_n", "product_code"])
QC = pd.merge_asof(QC.sort_values("day"), C, left_on="day", right_on="rday",
                   by=["app_n", "product_code", "firm_key"], direction="backward", allow_exact_matches=False)
QC = QC.dropna(subset=["cum"]).sort_values(["index", "cum"], ascending=[True, False]).drop_duplicates("index")
K["learned_key"] = QC.set_index("index").firm_key.reindex(K.index)

# 2. registration & listing crosswalk
ROLE = {"Complaint File Establishment per 21 CFR 820.198": "complaint", "Manufacture Medical Device": "mfr",
        "Remanufacture Medical Device": "mfr", "Develop Specifications But Do Not Manufacture At This Facility": "spec"}
rows = []
for f in sorted(glob.glob(X + "device-registrationlisting-*.json")):
    for r in json.load(open(f))["results"]:
        roles = {ROLE[t] for t in r.get("establishment_type") or [] if t in ROLE}
        num = re.sub(r"S\d+$", "", (r.get("k_number") or r.get("pma_number") or "").strip().upper())
        reg = ((r.get("registration") or {}).get("registration_number") or "").lstrip("0")
        if roles and num and reg:
            rows.append((num, reg, "complaint" in roles))
L = pd.DataFrame(rows, columns=["number", "reg", "complaint"]).drop_duplicates()
sc = pd.read_parquet(PRED / "site_company.parquet")
s2c = {k[2:].lstrip("0"): c for k, c in zip(sc.site_key, sc.company_key) if k.startswith("F:")}
L["co"] = L.reg.map(s2c)
L = L.dropna(subset=["co"])
boxes = set(zip(bn.firm_key, bn.product_code))
lk = {n: (set(d.co), set(d.co[d.complaint])) for n, d in L.groupby("number")}


def listing_key(num, code):
    if num not in lk:
        return None
    comp = sorted(c for c in lk[num][1] if (c, code) in boxes)
    allc = sorted(c for c in lk[num][0] if (c, code) in boxes)
    return comp[0] if len(comp) == 1 else (allc[0] if len(allc) == 1 else None)


K["list_key"] = [listing_key(n, c) for n, c in zip(K.number, K.product_code)]
K["link"] = np.select([K.learned_key.notna(), K.list_key.notna(), K.name_key.notna()], ["learned", "listing", "name"], None)
K["firm_key"] = K.learned_key.fillna(K.list_key).fillna(K.name_key)

# check against the companies citing the clearance's own number (future reports; evaluation only)
cite = I.groupby(["pma_pmn", "firm_key"]).size()
cos = cite[cite >= 3].reset_index().groupby("pma_pmn").firm_key.apply(set)
ev = K[K.number.isin(cos.index) & K.firm_key.notna()].copy()
for c in ("name_key", "learned_key", "list_key", "firm_key"):
    ev[c + "_ok"] = pd.Series([k in cos[n] if isinstance(k, str) else np.nan for k, n in zip(ev[c], ev.number)], index=ev.index, dtype=float)
print(f"check against own-number citations (n={len(ev):,} clearances; correct share, all / 510(k) only = independent):")
for c in ("name_key", "learned_key", "list_key", "firm_key"):
    print(f"  {c:12s} coverage {ev[c].notna().mean():.1%}  correct {ev[c + '_ok'].mean():.1%} / {ev[ev.kind == '510k'][c + '_ok'].mean():.1%}")
print("  final link by source:", ev.groupby("link").firm_key_ok.mean().round(3).to_dict())
t = (K.day >= date(2013, 1, 1).toordinal()) & (K.day < date(2021, 1, 1).toordinal()) & K.product_code.isin(set(bn.product_code))
print(f"linked 2013-2020 (codes with MAUDE boxes): {K[t].firm_key.notna().mean():.1%}; link source {K[t].link.value_counts(dropna=False, normalize=True).round(3).to_dict()}")
K = K.dropna(subset=["firm_key"])
K[["firm_key", "product_code", "day", "kind", "number", "link", "app_n", "name_key", "list_key", "supplement_type", "reason"]].to_parquet(
    ROOT + "/data/prediction/exploratory/clearances.parquet", index=False)
print(K.groupby("kind").size().to_dict())
