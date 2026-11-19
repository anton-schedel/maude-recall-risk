"""EXPLORATORY (watch-list iteration, Anton 2026-10-25): one cached device-month table per feature family, keyed by
firm_key, product_code, T (2013-07 .. 2020-12), every feature visible before T. Families:
  extra     unused MAUDE fields (as 25_extra_fields_eval: shares over [T-12, T), rule D visibility)
  contag    best match of the device's reports against other-firm recalls of the code (as 30_contagion_eval)
  insp      FDA inspections, 483 citations, warning letters of the company (as 34_inspections_eval, 180-day embargo)
  mfr       distilled manufacturer reader (as 46: 3/6-month counts and means, rise against [T-30, T-6))
  emerg     emergent failure modes over 3/12/36 months (as 46)
  text      cross-fitted TF-IDF precursor scores (18_text_crossfit, copied)
  code      product-code level: openFDA classification (device class, implant, life-sustaining, third-party review,
            summary malfunction reporting eligibility, specialty), recalls of the code public in [T-60, T) and firms
            recalled, companies with reports in the code over 12 months, code report volume 12 months
  company   company level: product codes with reports over 12 months, company reports 12 / 60 months, recalls of the
            company in OTHER codes public in 36 / 60 months, months since the company's first report
  long      device level, long windows: reports 36 / 60 months, deaths / injuries 36 months, yearly slope over 3 years,
            months since the device's first report
Writes data/prediction/exploratory/feat_cache/<family>.parquet.
Usage: .venv/bin/python scripts/prediction/exploratory/52_feat_cache.py [family ...]   (default: all)"""
import glob
import json
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
sys.path.insert(0, ROOT + "/scripts/prediction")
from pred_rules import PRED, VAL_END_MI, day_to_mi, mi_to_day  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
OUT = S + "feat_cache/"
BOX = ["firm_key", "product_code"]
T0, T1 = 2013 * 12 + 6, VAL_END_MI
MI0, MI1 = 2008 * 12, VAL_END_MI + 1


def roll(df, keys, cols):
    """dense month grid per key; returns (keys frame, window(T, a, b) -> sums over months [T+a, T+b))"""
    k = df[keys].drop_duplicates().reset_index(drop=True)
    k["_i"] = np.arange(len(k))
    m = df.groupby([*keys, "mi"])[cols].sum().reset_index().merge(k, on=keys)
    m = m[(m.mi >= MI0) & (m.mi < MI1)]
    g = np.zeros((len(k), MI1 - MI0 + 1, len(cols)), dtype=np.float32)
    g[m._i.values, m.mi.values - MI0 + 1, :] = m[cols].values
    cs = g.cumsum(axis=1)
    del g
    return k.drop(columns="_i"), (lambda T, a, b: cs[:, T + b - MI0] - cs[:, max(T + a - MI0, 0)])


def save(name, F):
    F.to_parquet(OUT + name + ".parquet", index=False)
    print(f"{name}: {len(F):,} rows, {len([c for c in F.columns if c not in (*BOX, 'T')])} features", flush=True)


def fam_extra():
    FLAGS = ["fda_req", "src_foreign", "src_consumer", "src_hp", "src_userfac", "src_voluntary", "rep_us", "occ_physician",
             "occ_patient", "op_lay", "returned", "evaluated", "reprocessed", "out_hosp", "out_reqint", "out_lifethr", "out_disab"]
    R = pd.concat([pd.read_parquet(f, columns=["mdr_report_key", "day_received", "day_last", "n_suppl", "product_code", "mfr_n"])
                   for f in sorted(glob.glob(str(PRED / "reports" / "*.parquet")))])
    R = R.merge(pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]], on="mfr_n")
    R = R[R.product_code != ""]
    vis = R.day_received.where(R.n_suppl == 0, R.day_last)
    mp = {d: day_to_mi(d) for d in np.unique(vis)}
    R["mi"] = vis.map(mp).astype(int)
    R = R[(R.mi >= MI0) & (R.mi < MI1)][["mdr_report_key", *BOX, "mi"]]
    X = pd.concat([pd.read_parquet(f, columns=["mdr_report_key", *FLAGS]) for f in sorted(glob.glob(S + "extra_fields/*.parquet"))]).drop_duplicates("mdr_report_key")
    R = R.merge(X, on="mdr_report_key")
    R["n"] = 1
    k, w = roll(R, BOX, ["n", *FLAGS])
    out = []
    for T in range(T0, T1 + 1):
        s = w(T, -12, 0)
        f = k.copy()
        with np.errstate(invalid="ignore", divide="ignore"):
            for i, c in enumerate(FLAGS):
                f["x_" + c] = np.where(s[:, 0] > 0, s[:, 1 + i] / s[:, 0], -1)
        f["T"] = T
        out.append(f[s[:, 0] > 0])
    save("extra", pd.concat(out))


def fam_contag():
    R = pd.read_parquet(S + "matcher_reports.parquet", columns=["mdr_report_key", *BOX, "mi"]).merge(pd.read_parquet(S + "matcher_scores.parquet"), on="mdr_report_key")
    for t in (7, 9):
        R[f"m{t}"] = (R.max_sim >= t / 10).astype(np.float32)
    R["msum"] = R.max_sim.clip(lower=0)
    R["n"] = 1
    k, w = roll(R, BOX, ["n", "m7", "m9", "msum"])
    mx = R.groupby([*BOX, "mi"]).max_sim.max().rename("mx").reset_index()
    out = []
    for T in range(T0, T1 + 1):
        s = w(T, -12, 0)
        f = k.copy()
        f["c_match7"], f["c_match9"] = s[:, 1], s[:, 2]
        f["c_match_mean"] = np.where(s[:, 0] > 0, s[:, 3] / np.maximum(s[:, 0], 1), -1)
        m = mx[(mx.mi >= T - 12) & (mx.mi < T)].groupby(BOX).mx.max()
        f = f.merge(m.rename("c_match_max").reset_index(), on=BOX, how="left")
        f["T"] = T
        out.append(f[s[:, 0] > 0])
    save("contag", pd.concat(out))


def fam_insp():
    X = ROOT + "/data/external/fda_dashboard_2026-10-25/"
    EMB = 180
    sc = pd.read_parquet(PRED / "site_company.parquet")
    fei2co = {}
    for a, b in zip(sc.site_key, sc.company_key):
        if a.startswith("F:") and a[2:].lstrip("0"):
            fei2co.setdefault(a[2:].lstrip("0"), b)
    co = lambda s: s.astype(str).str.lstrip("0").map(fei2co)
    od = lambda c: pd.to_datetime(c, errors="coerce").map(lambda t: t.toordinal() if pd.notna(t) else np.nan)
    I = pd.read_excel(X + "inspections_classifications.xlsx")
    I = I[I["Product Type"].astype(str).str.contains("Device")]
    I["company"], I["end"] = co(I["FEI Number"]), od(I["Inspection End Date"])
    I["oai"] = I.Classification.astype(str).str.contains("OAI")
    I["cited"] = I["Posted Citations"].astype(str).eq("Yes")
    I = I.dropna(subset=["company", "end"]).groupby(["company", "Inspection ID"]).agg(end=("end", "first"), oai=("oai", "any"), cited=("cited", "any")).reset_index()
    A = pd.read_excel(X + "compliance_actions.xlsx")
    A = A[A["Product Type"].astype(str).str.contains("Device")]
    A["company"], A["day"] = co(A["FEI Number"]), od(A["Action Taken Date"])
    A = A.dropna(subset=["company", "day"])
    out = []
    for T in range(T0, T1 + 1):
        t0 = mi_to_day(T)
        v = I[I.end < t0 - EMB]
        w = v[v.end >= t0 - EMB - 730]
        f = w.groupby("company").agg(i_insp24=("end", "size"), i_oai24=("oai", "sum"), i_cited24=("cited", "sum"))
        f = f.join(((t0 - v.groupby("company").end.max()) / 30.44).rename("i_m_since_insp"), how="outer")
        f = f.join(((t0 - v[v.cited].groupby("company").end.max()) / 30.44).rename("i_m_since_cited"), how="outer")
        va = A[A.day < t0 - EMB]
        f = f.join(va[va.day >= t0 - EMB - 730].groupby("company").size().rename("i_wl24"), how="outer")
        f["T"] = T
        out.append(f.reset_index().rename(columns={"index": "company", "company": "company"}))
    F = pd.concat(out).rename(columns={"company": "firm_key"})
    save("insp", F)   # company level: merged on firm_key, T


def fam_mfr_emerg():
    LAB = ["confirmed", "confirmed_cause", "manufacturing", "beyond", "action"]
    A = pd.read_parquet(S + "mfr_scores.parquet")
    A["n"] = 1.0
    for l in LAB:
        A[l] = A["p_" + l].astype(np.float32)
    kA, wA = roll(A, BOX, ["n", *LAB])
    del A
    B = pd.read_parquet(S + "emergence_scores_all.parquet")
    B["n"] = 1.0
    B["em"] = ((B.max_past < 0.7) & (B.rec7 >= 2)).astype(np.float32)
    kB, wB = roll(B, BOX, ["n", "em"])
    del B
    oa, ob = [], []
    for T in range(T0, T1 + 1):
        w6, wb, w12 = wA(T, -6, 0), wA(T, -30, -6), wA(T, -12, 0)
        f = kA.copy()
        with np.errstate(invalid="ignore", divide="ignore"):
            for i, l in enumerate(LAB):
                f[f"a_{l}_n12"] = w12[:, 1 + i]
                f[f"a_{l}_mean12"] = np.where(w12[:, 0] > 0, w12[:, 1 + i] / w12[:, 0], -1)
                m6 = np.where(w6[:, 0] > 0, w6[:, 1 + i] / w6[:, 0], np.nan)
                mb = np.where(wb[:, 0] > 0, wb[:, 1 + i] / wb[:, 0], np.nan)
                f[f"a_{l}_rise"] = np.nan_to_num((m6 + 0.01) / (mb + 0.01), nan=-1)
        f["T"] = T
        oa.append(f[w12[:, 0] > 0])
        g = kB.copy()
        for a, tag in ((-12, "12"), (-36, "36")):
            g["b_em" + tag] = wB(T, a, 0)[:, 1]
        g["T"] = T
        ob.append(g[g.b_em36 > 0])
    save("mfr", pd.concat(oa))
    save("emerg", pd.concat(ob))


def fam_text():
    save("text", pd.read_parquet(S + "text_crossfit_devmonth.parquet").query("T >= @T0 and T <= @T1"))


def fam_code():
    z = zipfile.ZipFile(ROOT + "/data/external/openfda_2026-10-12/device-classification-0001-of-0001.json.zip")
    cl = pd.DataFrame(json.load(z.open(z.namelist()[0]))["results"])
    cl = cl.drop_duplicates("product_code").assign(
        k_class=lambda d: pd.to_numeric(d.device_class, errors="coerce").fillna(0),
        k_implant=lambda d: d.implant_flag.eq("Y").astype(int), k_life=lambda d: d.life_sustain_support_flag.eq("Y").astype(int),
        k_third=lambda d: d.third_party_flag.eq("Y").astype(int), k_vmsr=lambda d: d.summary_malfunction_reporting.eq("Eligible").astype(int),
        k_specialty=lambda d: d.medical_specialty.astype("category").cat.codes)[["product_code", "k_class", "k_implant", "k_life", "k_third", "k_vmsr", "k_specialty"]]
    rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_public"])
    rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
    rb["mi"] = rb.day_public.map(day_to_mi)
    rb["one"] = 1.0
    ev = rb.drop_duplicates(["res_event_number", "product_code"])
    kc, wc = roll(ev, ["product_code"], ["one"])
    bd = pd.read_parquet(PRED / "box_dev_D.parquet")
    kv, wv = roll(bd, ["product_code"], ["n"])
    firms = bd[bd.n > 0][["product_code", "firm_key", "mi"]]
    out = []
    for T in range(T0, T1 + 1):
        f = kc.copy()
        f["k_code_recalls60"] = wc(T, -60, 0)[:, 0]
        f["k_code_recalls12"] = wc(T, -12, 0)[:, 0]
        g = kv.copy()
        g["k_code_reports12"] = wv(T, -12, 0)[:, 0]
        nf = firms[(firms.mi >= T - 12) & (firms.mi < T)].groupby("product_code").firm_key.nunique().rename("k_code_firms12")
        f = g.merge(f, on="product_code", how="outer").merge(nf.reset_index(), on="product_code", how="left")
        f["T"] = T
        out.append(f)
    F = pd.concat(out).merge(cl, on="product_code", how="left").fillna(0)
    F["k_code_recall_per_firm"] = F.k_code_recalls60 / (F.k_code_firms12 + 1)
    save("code", F)   # product-code level: merged on product_code, T


def fam_company():
    bd = pd.read_parquet(PRED / "box_dev_D.parquet")
    kc, wc = roll(bd, ["firm_key"], ["n"])
    first = bd[bd.n > 0].groupby("firm_key").mi.min()
    rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_public"])
    rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
    rb["mi"] = rb.day_public.map(day_to_mi)
    out = []
    for T in range(T0, T1 + 1):
        f = kc.copy()
        f["co_reports12"], f["co_reports60"] = wc(T, -12, 0)[:, 0], wc(T, -60, 0)[:, 0]
        f["co_codes12"] = f.firm_key.map(bd[(bd.mi >= T - 12) & (bd.mi < T) & (bd.n > 0)].groupby("firm_key").product_code.nunique()).fillna(0)
        f["co_age"] = (T - f.firm_key.map(first)).clip(lower=0).fillna(0)
        f["T"] = T
        out.append(f[f.co_reports60 > 0])
    F = pd.concat(out)
    # recalls of the company in OTHER product codes (needs the device's code): computed per device below
    R36 = []
    for T in range(T0, T1 + 1):
        r = rb[(rb.mi < T) & (rb.mi >= T - 60)][["firm_key", "product_code", "res_event_number", "mi"]]
        R36.append(r.assign(T=T))
    R36 = pd.concat(R36)
    save("company", F)   # company level
    R36.to_parquet(OUT + "company_recalls_raw.parquet", index=False)


def fam_long():
    bd = pd.read_parquet(PRED / "box_dev_D.parquet")
    k, w = roll(bd, BOX, ["n", "n_death", "n_injury"])
    first = bd[bd.n > 0].groupby(BOX).mi.min().rename("first").reset_index()
    out = []
    for T in range(T0, T1 + 1):
        f = k.copy()
        s36, s60 = w(T, -36, 0), w(T, -60, 0)
        y1, y2, y3 = w(T, -12, 0)[:, 0], w(T, -24, -12)[:, 0], w(T, -36, -24)[:, 0]
        f["l_n36"], f["l_n60"] = s36[:, 0], s60[:, 0]
        f["l_death36"], f["l_injury36"] = s36[:, 1], s36[:, 2]
        f["l_slope3y"] = (y1 - y3) / 2
        f["l_ratio_y1_y2"] = (y1 + 1) / (y2 + 1)
        f["T"] = T
        out.append(f[s60[:, 0] > 0])
    F = pd.concat(out).merge(first, on=BOX, how="left")
    F["l_age"] = (F["T"] - F["first"]).clip(lower=0)
    save("long", F.drop(columns="first"))


FAMS = {"extra": fam_extra, "contag": fam_contag, "insp": fam_insp, "mfr": fam_mfr_emerg, "text": fam_text,
        "code": fam_code, "company": fam_company, "long": fam_long}
if __name__ == "__main__":
    import os
    os.makedirs(OUT, exist_ok=True)
    for name in (sys.argv[1:] or list(FAMS)):
        FAMS[name]()
