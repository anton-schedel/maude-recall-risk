"""Shared definitions of the prediction study (design: docs/prediction-design-2026-10-14.md).

Day ordinals (date.toordinal) everywhere, as `day` in the linking tables; month index mi = year*12 + month - 1.
Rule D (spec S3) decides when each piece of a report becomes visible in the replay."""
import os
import pathlib
import re
from datetime import date

ROOT = pathlib.Path(__file__).resolve().parents[2]
FREEZE = ROOT / "data" / "freeze" / "2026-08-31"
CAND = ROOT / "data" / "linking" / "candidates"
PRED = ROOT / "data" / "prediction"
DESC, MFR = "Description of Event or Problem", "Additional Manufacturer Narrative"
END_DAY = date(2026, 6, 30).toordinal()          # last complete report quarter; outcomes censored after
MDY = re.compile(r"(\d{2})/(\d{2})/(\d{4})")


def ymd_to_day(s):
    s = str(s or "").replace("-", "")[:8]
    if len(s) != 8 or not s.isdigit():
        return None
    try:
        return date(int(s[:4]), int(s[4:6]), int(s[6:8])).toordinal()
    except ValueError:
        return None


def mdy_dates(s):
    out = []
    for m, d, y in MDY.findall(str(s or "")):
        try:
            out.append(date(int(y), int(m), int(d)).toordinal())
        except ValueError:
            pass
    return sorted(out)


def day_to_mi(day):
    d = date.fromordinal(int(day))
    return d.year * 12 + d.month - 1


def mi_to_day(mi):
    return date(int(mi) // 12, int(mi) % 12 + 1, 1).toordinal()


VAL_START_MI, VAL_END_MI = 2018 * 12, 2020 * 12 + 11
TEST_START_MI = 2021 * 12


def assert_not_test(mi_max):
    if mi_max >= TEST_START_MI and os.environ.get("TEST_REPLAY") != "1":
        raise RuntimeError("months >= 2021-01 are the test years (spec S6): set TEST_REPLAY=1 only for the single test run")


def _days(rec):
    receipt = ymd_to_day(rec.get("date_received"))
    sup = mdy_dates(rec.get("suppl_dates_fda_received"))
    sup = [d for d in sup if receipt is None or d >= receipt]
    return receipt, sup


def report_days(rec, mode="D"):
    receipt, sup = _days(rec)
    last = sup[-1] if sup else receipt
    codes_day = receipt if mode == "A" or not sup else last
    return {"receipt": receipt, "last": last, "codes_day": codes_day}


def version_texts(rec, mode="D"):
    """Rule D: each text entry with the day it became visible. Entries ordered by mdr_text_key."""
    receipt, sup = _days(rec)
    last = sup[-1] if sup else receipt
    out = []
    for kind, code in (("desc", DESC), ("mfr", MFR)):
        ents = sorted((t for t in (rec.get("mdr_text") or [])
                       if t.get("text_type_code") == code and (t.get("text") or "").strip()),
                      key=lambda t: int(t.get("mdr_text_key") or 0))
        for i, t in enumerate(ents):
            if mode == "A" or not sup:
                day = receipt
            elif mode == "B":
                day = last
            elif kind == "desc":
                day = receipt if i == 0 else (sup[i - 1] if len(ents) == len(sup) + 1 else last)
            else:
                day = last
            out.append({"kind": kind, "seq": i, "day": day, "text": t["text"].strip()})
    return out


def firm_key_table(df, min_share=0.5, min_reports=3):
    """mfr_n -> firm_key. A name is anchored on the registration number (report_number prefix) that carries the
    majority of its MANUFACTURER reports; otherwise it stays its own key. No hand lists (spec S2).
    df: mfr_n, reg_no, source and optionally a count column n (default 1 per row)."""
    import pandas as pd
    names = pd.DataFrame({"mfr_n": df.mfr_n[df.mfr_n != ""].unique()})
    m = df[(df.source == "Manufacturer report") & (df.reg_no.str.fullmatch(r"\d+")) & (df.mfr_n != "")]
    m = m.assign(n=m["n"] if "n" in m.columns else 1)
    c = m.groupby(["mfr_n", "reg_no"]).n.sum().reset_index()
    tot = c.groupby("mfr_n").n.transform("sum")
    c = c[(c.n >= min_reports) & (c.n / tot >= min_share)].sort_values("n", ascending=False).drop_duplicates("mfr_n")
    names = names.merge(c[["mfr_n", "reg_no"]], on="mfr_n", how="left")
    names["firm_key"] = ["F:" + r if isinstance(r, str) else "N:" + n for n, r in zip(names.mfr_n, names.reg_no)]
    return names[["mfr_n", "firm_key"]]


def calibrated_cutoff(mode="min"):
    """Lowest firm-name cutoff with zero judged negatives for `mode` (data/linking/name_cutoff_calibration.json)."""
    import json
    c = json.loads((ROOT / "data" / "linking" / "name_cutoff_calibration.json").read_text())
    return next(r["cutoff"] for r in c["lowest_cutoff_with_zero_judged_negatives"] if r["mode"] == mode)


MEDIAN_PUBLIC_LAG = 51   # days, enforcement report_date - initiation, median over 13,879 events (spec S3)


def public_day(report_dates, class_dates, posted, init):
    """Day a recall became public (spec S3), never before its initiation."""
    for vals, src in ((report_dates, "report_date"), (class_dates, "center_classification_date")):
        vals = [v for v in vals if v]
        if vals:
            return max(min(vals), init), src
    if posted:
        return max(posted, init), "event_date_posted"
    return init + MEDIAN_PUBLIC_LAG, "init_plus_median_lag"


def attach_name_keys(box_names, matcher, cutoff, eligible):
    """Unanchored names without evidence of their own (`eligible`: fewer manufacturer reports than the anchoring rule
    needs) -> the anchored firm key (F:) whose names they match best within the same product code (spec S2).
    The matcher should score in mode "min" (both names mostly explained), so a generic anchored name such as
    HEALTHCARE cannot absorb other firms; names whose evidence is split over registration numbers are never attached.
    Returns {mfr_n: firm_key} for the names to re-key."""
    name_id = {n: i for i, n in enumerate(matcher.names)}
    best = {}
    for code, g in box_names.groupby("product_code"):
        anchored = g[g.firm_key.str.startswith("F:")]
        if anchored.empty:
            continue
        ids = [name_id[n] for n in anchored.mfr_n.unique() if n in name_id]
        key_of = dict(zip(anchored.mfr_n, anchored.firm_key))
        for n in g.mfr_n[g.firm_key.str.startswith("N:") & g.mfr_n.isin(eligible)].unique():
            for _, cand, s in matcher.match(n, ("anchored", code), ids, cutoff)[:1]:
                if s > best.get(n, ("", -1.0))[1]:
                    best[n] = (key_of[cand], s)
    return {n: k for n, (k, _) in best.items()}


def box_rows(rep, fk, mode):
    """Device and problem counts per box and month; visibility per rule D / bounds A, B (spec S3).
    A problem code counts once per report even if the report lists it several times."""
    import numpy as np
    import pandas as pd
    r = rep.merge(fk, on="mfr_n", how="inner")
    r = r[r.product_code != ""]
    to_mi = np.vectorize(day_to_mi, otypes=[int])
    dev_day = r.day_last if mode == "B" else r.day_received      # B: the whole report at its last follow-up
    r = r.assign(mi=to_mi(dev_day) if len(r) else [],
                 death=(r.event_type == "Death").astype(int), injury=(r.event_type == "Injury").astype(int))
    dev = (r.groupby(["firm_key", "product_code", "mi"])
           .agg(n=("mdr_report_key", "size"), n_death=("death", "sum"), n_injury=("injury", "sum")).reset_index())
    codes_day = r.day_received if mode == "A" else (r.day_last if mode == "B" else r.day_received.where(r.n_suppl == 0, r.day_last))
    p = r.assign(cmi=to_mi(codes_day) if len(r) else [], problem=r.problems.str.split("|")).explode("problem")
    p = p[p.problem.fillna("") != ""].drop_duplicates(["mdr_report_key", "problem"])
    prob = p.groupby(["firm_key", "product_code", "problem", "cmi"]).size().rename("n").reset_index().rename(columns={"cmi": "mi"})
    return dev, prob


def precursor_labels(pairs, t4_only, cutoff_day, window_days):
    """Report labels for the precursor model as known at cutoff_day (spec S3 'past labels', S4.1), one horizon H =
    window_days for both classes. pairs: mdr_report_key, day_received, day_init, day_public, strict, repeat.
    Only reports whose window is closed (day_received + H <= cutoff) are labelled.
    Positive: a strict pair whose recall was initiated within H after receipt and public by the cutoff.
    Negative: no strict pair public by the cutoff (later ones are invisible at the cutoff), not T4-only.
    Reports with a known strict pair at a lead > H are unresolved and dropped."""
    import pandas as pd
    p = pairs[pairs.day_received + window_days <= cutoff_day]
    known = p[p.strict & (p.day_public <= cutoff_day)]
    lead = known.day_init - known.day_received
    hit = known[(lead >= 0) & (lead <= window_days)]
    pos = hit.groupby("mdr_report_key").repeat.any().rename("repeat").reset_index().assign(label=1)
    rest = p[~p.mdr_report_key.isin(set(known.mdr_report_key)) & ~p.mdr_report_key.isin(t4_only)]
    neg = pd.DataFrame({"mdr_report_key": rest.mdr_report_key.unique()}).assign(label=0, repeat=False)
    return pd.concat([pos, neg], ignore_index=True)[["mdr_report_key", "label", "repeat"]]


def company_keys(name_reg, fk, rec, site_keys, min_reports=3, min_share=0.1, min_site_share=0.1, site_matcher=None, site_cutoff=0.3):
    """Site keys -> company keys (spec S2 amendment 2026-10-18). A firm key is a registration site; one company files
    under many sites, and recalls are often filed under another site than the reports. Links, no hand lists:
    (0) registration numbers equal up to leading zeros are one site; (1) a manufacturer name joins the sites it files
    under with >= min_reports reports, >= min_share of the name's reports AND >= min_site_share of the site's reports
    (two-sided, so a contract manufacturer filing for many firms joins none of them), plus the name's own key;
    (2) a recalling firm (normalised name) with several FEIs joins those sites, each site only via its main
    recalling name (most recall records), so a site that changed owner bridges nothing. With site_matcher, a name joins a site
    only if it is the site's main name or resembles it (score >= site_cutoff), so partner filings join nothing.
    Links are transitive (union-find); the smallest member key represents the company.
    name_reg: mfr_n, reg_no, n (manufacturer reports); fk: mfr_n -> firm_key; rec: firm, fei.
    Returns {site_key: company_key} for every key in site_keys."""
    from rules import norm_firm
    parent = {k: k for k in site_keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def union(keys):
        keys = [find(k) for k in keys if k in parent]
        if len(keys) > 1:
            root = min(keys)
            for k in keys:
                parent[k] = root

    same_site = {}
    for k in site_keys:
        if k.startswith("F:"):
            same_site.setdefault(k[2:].lstrip("0"), []).append(k)
    for keys in same_site.values():
        union(keys)
    if len(name_reg):
        tot = name_reg.groupby("mfr_n").n.transform("sum")
        site_tot = name_reg.groupby("reg_no").n.transform("sum")
        ok = name_reg[(name_reg.n >= min_reports) & (name_reg.n / tot >= min_share) & (name_reg.n / site_tot >= min_site_share)]
        if site_matcher is not None:
            # a site files reports on partners' devices under the partner's name; such a name joins nothing: it must be
            # the site's main name (most manufacturer reports) or resemble it at the calibrated cutoff
            main = name_reg.sort_values("n", ascending=False).drop_duplicates("reg_no").set_index("reg_no").mfr_n
            ok = ok[[n == main[r] or site_matcher.score_names(n, main[r]) >= site_cutoff for n, r in zip(ok.mfr_n, ok.reg_no)]]
        own = dict(zip(fk.mfr_n, fk.firm_key))
        for name, regs in ok.groupby("mfr_n").reg_no:
            keys = ["F:" + str(r) for r in regs]
            if own.get(name, "").startswith("N:"):          # an anchored own key joins only through its own row in ok
                keys.append(own[name])
            union(keys)
    strip = lambda x: str(x or "").strip().lstrip("0")
    # a site whose recalls carry several firm names changed owner (takeover, sold product line); it joins only via its
    # main recalling name (most recall records), so it cannot chain two companies' histories together
    by_site = {}
    for firm, fei in zip(rec.firm, rec.fei):
        if strip(fei):
            c = by_site.setdefault("F:" + strip(fei), {})
            c[norm_firm(firm)] = c.get(norm_firm(firm), 0) + 1
    feis = {}
    for site, c in by_site.items():
        feis.setdefault(max(sorted(c), key=c.get), set()).add(site)
    for keys in feis.values():
        union(sorted(keys))
    return {k: find(k) for k in site_keys}


def map_recall_boxes(rec, box_names, matcher, cutoff, site_company=None):
    """Recall events -> (firm_key, product_code) boxes (spec S2, review C2). Per event and code: the boxes whose
    dominant registration number equals the recall's FEI (leading zeros ignored), or, with company keys, the box of
    the company the FEI site belongs to (site_company: {site_key: company_key}); if none, the single best name
    match under the matcher's mode ("min") at >= cutoff. No spreading onto every box sharing a generic word."""
    import pandas as pd
    from rules import norm_firm
    name_id = {n: i for i, n in enumerate(matcher.names)}
    by_code = {c: g for c, g in box_names.groupby("product_code")}
    strip = lambda x: str(x or "").lstrip("0")
    out = []
    for r in rec.itertuples(index=False):
        for code in str(r.codes).split(";"):
            g = by_code.get(code)
            if g is None:
                continue
            fei = strip(r.fei)
            hit = g[g.reg_no_dom.map(strip) == fei] if fei else g.iloc[0:0]
            if fei and not len(hit) and site_company:
                hit = g[g.firm_key == site_company.get("F:" + fei, "")]
            if len(hit):
                out += [(r.res_event_number, fk, code, "fei") for fk in hit.firm_key.unique()]
                continue
            ids = [name_id[n] for n in g.mfr_n.unique() if n in name_id]
            m = matcher.match(norm_firm(r.firm), ("recall", code), ids, cutoff)
            if m:
                best = m[0][2]
                names = {n for _, n, sc in m if sc == best}
                out += [(r.res_event_number, fk, code, "name") for fk in g[g.mfr_n.isin(names)].firm_key.unique()[:1]]
    return pd.DataFrame(out, columns=["res_event_number", "firm_key", "product_code", "via"])
