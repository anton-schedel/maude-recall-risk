#!/usr/bin/env python3
"""Can pre-recall reports be used reliably, and which reports are recall responses?

Joins the report-integrity index (10) with the candidate table (03, EVENTS=all) and the
recall events, and answers:

 A. Corpus: how common are follow-ups, late modifications (date_changed), the remedial
    'Recall' flag, a filled removal_correction_number, and recall language in the event
    description vs the manufacturer narrative - by year.
 B. Candidate pairs (report received BEFORE the matched recall's initiation):
    share whose record was modified after initiation (date_changed > init), share with
    the remedial 'Recall' flag, share whose EVENT DESCRIPTION mentions a recall (the text
    we embed), share whose manufacturer narrative does - by tier.
    -> if desc_recall is ~0 before initiation, the embedded text is clean.
 C. Recall flag semantics: among flagged reports matched to a recall by exact key
    (GTIN / premarket number), how many were received before vs after initiation
    (trigger reports vs echo), and how well the flag + removal_correction_number cover
    the post-initiation echo.
 D. removal_correction_number: fill, format (Z-xxxx-yyyy vs other), and whether it names
    the matched recall (direct report->recall link).
 E. Echo attribution by time alone: share of candidate pairs received after an earlier
    same-firm+code recall (rules.prior_recalls), recall-mark rates with vs without such a prior,
    first-recall event count.
 F. (echo design E1, docs/echo-attribution-2026-09-13.md) REPORT -> RECALL LINKS from the
    correction number and from recall ids in the text blocks (rules.parse_recall_ids):
    Z number -> product_res_number -> event; 'RES n' -> event; firm 806 number (registration
    number + report date) -> the firm's recall initiated within +-45 days of that date.
    A link whose recall was initiated on/before date_received = the report is a recall response
    or continuation of that recall ('echo'); initiated after date_received = the manufacturer's
    own retrospective attribution ('precursor_label', evaluation label only, never a feature).
    -> data/linking/report_recall_links.parquet + section F of the summary.
    ONLY=links runs section F alone.

Output: data/linking/report_integrity_summary.json (+ printed tables)
Run: .venv/bin/python scripts/linking/11_report_integrity_analysis.py
     ONLY=links .venv/bin/python scripts/linking/11_report_integrity_analysis.py
"""
import glob
import gzip
import json
import os
import pathlib
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rules import IDX, LINK, load_recalls, parse_recall_ids, prior_recalls, to_ord  # noqa: E402

INT = LINK / "report_integrity"
CAND = LINK / "candidates" / "candidate_table.parquet"
ZPAT = re.compile(r"Z-?\d{4}-?\d{4}", re.I)   # legacy pattern for sections C/D (names-this-recall check); section F uses rules.parse_recall_ids
ONLY = os.environ.get("ONLY", "")
SUMMARY = LINK / "report_integrity_summary.json"


def to_day(s):
    d = pd.to_datetime(s, format="%Y%m%d", errors="coerce")
    return ((d - pd.Timestamp("1970-01-01")).dt.days + pd.Timestamp("1970-01-01").toordinal()).fillna(-1).astype(np.int64)


print("loading integrity index ...", flush=True)
use = ["mdr_report_key", "date_received", "date_changed", "report_source_code", "n_suppl_fda", "followup", "remedial_recall",
       "removal_correction_number", "desc_recall", "desc_recall_broad", "mfr_recall", "mfr_recall_broad", "n_text_mfr", "desc_len"]
HAS_TEXT_IDS = "text_recall_ids" in pd.read_csv(sorted(glob.glob(str(INT / "*.csv.gz")))[0], nrows=0).columns
if HAS_TEXT_IDS:
    use.append("text_recall_ids")
parts = []
for f in sorted(glob.glob(str(INT / "*.csv.gz"))):
    sh = pd.read_csv(f, dtype={"mdr_report_key": str, "removal_correction_number": str, "text_recall_ids": str, "date_received": str, "date_changed": str, "report_source_code": "category"},
                     usecols=use, keep_default_na=False)
    sh["day"] = to_day(sh.date_received)
    sh["changed"] = to_day(sh.date_changed)
    sh["year"] = sh.date_received.str[:4]
    rcn = sh.removal_correction_number.str.strip().str.upper()
    sh["rcn_filled"] = (~rcn.isin(["", "NA", "N/A", "NONE", "UNK", "UNKNOWN", "N.A.", "NOT APPLICABLE", "0"])).astype(np.int8)
    sh["rcn_z"] = sh.removal_correction_number.str.contains(ZPAT, regex=True).astype(np.int8)
    parts.append(sh.drop(columns=["date_received", "date_changed"]))
R = pd.concat(parts, ignore_index=True)
del parts
R = R[R.day > 0]
print(f"  {len(R):,} reports", flush=True)

out = json.load(open(SUMMARY)) if SUMMARY.exists() else {}

# ---------------------------------------------------------------- F. report -> recall links (E1)
if ONLY in ("", "links"):
    print("F. report -> recall links ...", flush=True)
    by_event, res2ev = load_recalls()
    ev_init = {ev: to_ord(min((r.get("event_date_initiated") or "9") for r in rs)) for ev, rs in by_event.items()}
    ev_class = {}
    cov = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
    ev_class.update(dict(zip(cov.res_event_number, cov["class"])))
    # firm registration/FEI -> [(init, ev)] for the 806-number date match
    fei_ev = {}
    for ev, rs in by_event.items():
        for r in rs:
            fei = re.sub(r"\D", "", r.get("firm_fei_number") or "")
            if fei:
                fei_ev.setdefault(fei, set()).add((ev_init[ev], ev))
    F806_TOL = int(os.environ.get("F806_TOL", 45))
    src = R[(R.rcn_filled == 1) | (R.text_recall_ids != "" if HAS_TEXT_IDS else False)]
    print(f"  reports with a correction number or text recall id: {len(src):,}", flush=True)
    rows = []
    parse_cache = {}
    stats = {"rcn_z": 0, "rcn_res": 0, "rcn_806": 0, "rcn_806_resolved": 0, "rcn_806_unmatched_fei": 0, "rcn_806_no_recall_near_date": 0,
             "rcn_unparsed": 0, "text_z": 0, "text_res": 0, "z_unknown_in_recall_db": 0}
    unparsed = {}
    near_dist = {}   # distinct 806 number -> days between its date and the nearest recall initiation of that firm (data for the tolerance)
    for key, day, rcn, tids in zip(src.mdr_report_key, src.day, src.removal_correction_number, (src.text_recall_ids if HAS_TEXT_IDS else [""] * len(src))):
        links = {}   # ev -> (link_type, source)
        if rcn not in parse_cache:
            parse_cache[rcn] = parse_recall_ids(rcn)
        p = parse_cache[rcn]
        if rcn.strip() and not (p["z"] or p["res"] or p["f806"]):
            stats["rcn_unparsed"] += 1
            u = rcn.strip().upper()
            if u not in ("", "NA", "N/A", "NONE", "UNK", "UNKNOWN", "N.A.", "NOT APPLICABLE", "0"):
                unparsed[u] = unparsed.get(u, 0) + 1
        for z in p["z"]:
            stats["rcn_z"] += 1
            ev = res2ev.get(z)
            if ev:
                links.setdefault(ev, ("z", "rcn"))
            else:
                stats["z_unknown_in_recall_db"] += 1
        for rr in p["res"]:
            stats["rcn_res"] += 1
            if rr in by_event:
                links.setdefault(rr, ("res", "rcn"))
        for reg, d806, seq, typ in p["f806"]:
            stats["rcn_806"] += 1
            cands = fei_ev.get(reg)
            if not cands:
                stats["rcn_806_unmatched_fei"] += 1
                continue
            if d806 is None:
                continue
            near_dist[(reg, d806, seq)] = min((i - d806 for i, ev in cands), key=abs)   # signed distance to the NEAREST initiation (negative = recall initiated before the 806 report)
            near = sorted((abs(i - d806), i, ev) for i, ev in cands if abs(i - d806) <= F806_TOL)
            if near:
                stats["rcn_806_resolved"] += 1
                links.setdefault(near[0][2], ("f806", "rcn"))
            else:
                stats["rcn_806_no_recall_near_date"] += 1
        if tids:
            for t in tids.split(";"):
                if t.startswith("RES"):
                    stats["text_res"] += 1
                    if t[3:] in by_event:
                        links.setdefault(t[3:], ("res", "text"))
                else:
                    stats["text_z"] += 1
                    ev = res2ev.get(t)
                    if ev:
                        links.setdefault(ev, ("z", "text"))
        for ev, (lt, srcname) in links.items():
            init = ev_init[ev]
            rows.append((key, day, ev, lt, srcname, init, "echo" if init <= day else "precursor_label"))
    L = pd.DataFrame(rows, columns=["mdr_report_key", "day", "res_event_number", "link_type", "source", "init", "relation"])
    L["class"] = L.res_event_number.map(ev_class).fillna("")
    L["months_from_init"] = ((L.day - L.init) / 30.44).round(1)
    L.to_parquet(LINK / "report_recall_links.parquet", index=False)
    stats["unparsed_examples"] = dict(sorted(unparsed.items(), key=lambda kv: -kv[1])[:15])
    if near_dist:
        nd = pd.Series(list(near_dist.values()))
        stats["f806_tolerance_days"] = F806_TOL
        stats["f806_distinct_numbers_with_firm_match"] = int(len(nd))
        stats["f806_signed_days_init_minus_806date_quantiles"] = {q: int(nd.quantile(q)) for q in (.05, .1, .25, .5, .75, .9, .95)}
        stats["f806_share_within_days_pct"] = {d: round(100 * float((nd.abs() <= d).mean()), 1) for d in (14, 30, 45, 60, 90, 180, 365)}
    n_rep = L.mdr_report_key.nunique()
    echo, lab = L[L.relation == "echo"], L[L.relation == "precursor_label"]
    F = {"parse_counts": stats, "links": int(len(L)), "reports_linked": int(n_rep), "events_linked": int(L.res_event_number.nunique()),
         "links_by_type": L.link_type.value_counts().to_dict(), "links_by_source": L.source.value_counts().to_dict(),
         "links_by_relation": L.relation.value_counts().to_dict(),
         "echo": {"links": int(len(echo)), "events": int(echo.res_event_number.nunique()),
                  "months_after_init_quantiles": {q: float(echo.months_from_init.quantile(q)) for q in (.1, .25, .5, .75, .9)} if len(echo) else None,
                  "share_within_12m_pct": round(100 * float((echo.months_from_init <= 12).mean()), 1) if len(echo) else None,
                  "share_within_24m_pct": round(100 * float((echo.months_from_init <= 24).mean()), 1) if len(echo) else None,
                  "top_events": echo.res_event_number.value_counts().head(10).to_dict()},
         "precursor_labels": {"links": int(len(lab)), "reports": int(lab.mdr_report_key.nunique()), "events": int(lab.res_event_number.nunique()),
                              "events_by_class": lab.drop_duplicates("res_event_number")["class"].value_counts().to_dict(),
                              "lead_months_quantiles": {q: float((-lab.months_from_init).quantile(q)) for q in (.1, .25, .5, .75, .9)} if len(lab) else None,
                              "share_more_than_12m_before_pct": round(100 * float((lab.months_from_init < -12).mean()), 1) if len(lab) else None,
                              "labels_per_event_quantiles": {q: int(lab.groupby("res_event_number").size().quantile(q)) for q in (.5, .75, .9)} if len(lab) else None,
                              "top_events": lab.res_event_number.value_counts().head(10).to_dict()}}
    # cross with the candidate table: which candidate pairs carry a manufacturer label for their own recall B,
    # and which are hard-attributed to an EARLIER recall (echo of A inside B's window)
    C = pd.read_parquet(CAND, columns=["res_event_number", "tier", "mdr_report_key", "day"]).sort_values("tier").drop_duplicates(["res_event_number", "mdr_report_key"])
    lab_pairs = C.merge(lab[["mdr_report_key", "res_event_number"]].drop_duplicates(), on=["mdr_report_key", "res_event_number"])
    F["candidate_pairs_labelled_for_own_recall"] = {"pairs": int(len(lab_pairs)), "events": int(lab_pairs.res_event_number.nunique()),
                                                    "by_tier": lab_pairs.tier.value_counts().to_dict(),
                                                    "share_of_candidate_pairs_pct": round(100 * len(lab_pairs) / len(C), 3)}
    echo_keys = echo[["mdr_report_key", "res_event_number", "init"]].rename(columns={"res_event_number": "A", "init": "init_A"})
    ce = C.merge(echo_keys, on="mdr_report_key")
    ce = ce[(ce.A != ce.res_event_number) & (ce.init_A <= ce.day)]
    F["candidate_pairs_hard_attributed_to_earlier_recall"] = {"pairs": int(ce.drop_duplicates(["res_event_number", "mdr_report_key"]).shape[0]),
                                                              "share_of_candidate_pairs_pct": round(100 * ce.drop_duplicates(["res_event_number", "mdr_report_key"]).shape[0] / len(C), 2),
                                                              "events_B_affected": int(ce.res_event_number.nunique()),
                                                              "by_tier_pct": {t: round(100 * float(ce.drop_duplicates(["res_event_number", "mdr_report_key"]).tier.eq(t).sum() / (C.tier == t).sum()), 2) for t in ["T1", "T2", "T3", "T4"]}}
    out["F_report_recall_links"] = F
    json.dump(out, open(SUMMARY, "w"), indent=1, default=str)
    print(json.dumps(F, indent=1, default=str), flush=True)
    print("links ->", LINK / "report_recall_links.parquet", flush=True)
    if ONLY == "links":
        sys.exit(0)
# ---------------------------------------------------------------- A. corpus
flags = ["followup", "remedial_recall", "rcn_filled", "rcn_z", "desc_recall", "desc_recall_broad", "mfr_recall", "mfr_recall_broad"]
R["changed_after_1y"] = ((R.changed - R.day) > 365).astype(np.int8)
R["has_suppl"] = (R.n_suppl_fda > 0).astype(np.int8)
A = {"n_reports": int(len(R)),
     "share_pct": {c: round(100 * float(R[c].mean()), 2) for c in flags + ["changed_after_1y", "has_suppl"]},
     "by_year_pct": {y: {c: round(100 * float(g[c].mean()), 2) for c in ["followup", "remedial_recall", "rcn_filled", "desc_recall", "mfr_recall", "changed_after_1y"]}
                     for y, g in R.groupby("year") if y >= "2013"},
     "by_source_pct": {str(s): {c: round(100 * float(g[c].mean()), 2) for c in ["remedial_recall", "rcn_filled", "desc_recall", "mfr_recall"]}
                       for s, g in R.groupby("report_source_code", observed=True) if len(g) > 10000},
     "desc_recall_given_remedial_recall_pct": round(100 * float(R.loc[R.remedial_recall == 1, "desc_recall"].mean()), 2),
     "mfr_recall_given_remedial_recall_pct": round(100 * float(R.loc[R.remedial_recall == 1, "mfr_recall"].mean()), 2),
     "days_received_to_changed_quantiles": {q: int((R.changed - R.day)[R.changed > 0].quantile(q)) for q in (.25, .5, .75, .9)},
     # is date_changed informative, or does a bulk re-touch stamp most records with the same recent date?
     "share_changed_gt_received_pct": round(100 * float((R.changed > R.day).mean()), 2),
     "top_date_changed_values_pct": {str(pd.Timestamp.fromordinal(int(d)).date()): round(100 * n / len(R), 2) for d, n in R.changed.value_counts().head(6).items() if d > 0},
     "share_changed_gt_received_by_year_pct": {y: round(100 * float((g.changed > g.day).mean()), 1) for y, g in R.groupby("year") if y >= "2013"}}
out["A_corpus"] = A
print(json.dumps(A["share_pct"], indent=1), flush=True)

# ---------------------------------------------------------------- B. candidate pairs (pre-initiation by construction)
print("joining candidate table ...", flush=True)
C = pd.read_parquet(CAND, columns=["res_event_number", "tier", "subtier", "mdr_report_key", "day", "days_before_recall"])
C["init"] = C.day + C.days_before_recall
C = C.merge(R[["mdr_report_key", "changed", "remedial_recall", "rcn_filled", "rcn_z", "removal_correction_number", "desc_recall", "desc_recall_broad", "mfr_recall", "mfr_recall_broad", "report_source_code"]],
            on="mdr_report_key", how="left")
C["changed_after_init"] = (C.changed > C.init).astype(np.int8)
pairs = C.drop_duplicates(["res_event_number", "mdr_report_key"])
B = {"n_pairs": int(len(pairs)),
     "share_pct_all": {c: round(100 * float(pairs[c].mean()), 2) for c in ["changed_after_init", "remedial_recall", "rcn_filled", "desc_recall", "desc_recall_broad", "mfr_recall", "mfr_recall_broad"]},
     "share_pct_by_tier": {t: {c: round(100 * float(g[c].mean()), 2) for c in ["changed_after_init", "remedial_recall", "rcn_filled", "desc_recall", "mfr_recall"]}
                           for t, g in pairs.groupby("tier")},
     # pre-initiation reports that already carry the recall flag: was the record modified after initiation (overwrite) or not?
     "flagged_pre_init_pairs": int(pairs.remedial_recall.sum()),
     "flagged_pre_init_modified_after_init_pct": round(100 * float(pairs.loc[pairs.remedial_recall == 1, "changed_after_init"].mean()), 1) if pairs.remedial_recall.sum() else None,
     "desc_recall_pre_init_modified_after_init_pct": round(100 * float(pairs.loc[pairs.desc_recall == 1, "changed_after_init"].mean()), 1) if pairs.desc_recall.sum() else None,
     # lead time of flagged pre-init pairs (are they clustered right before initiation?)
     "flagged_pre_init_days_before_quantiles": {q: int(pairs.loc[pairs.remedial_recall == 1, "days_before_recall"].quantile(q)) for q in (.25, .5, .75)} if pairs.remedial_recall.sum() else None,
     "events_with_any_flagged_pre_init_candidate_pct": round(100 * float(pairs.groupby("res_event_number").remedial_recall.max().mean()), 1)}
# overwrite vs echo: a pre-initiation report whose description mentions a recall either had that text
# from its initial submission (-> echo of an EARLIER recall) or received it through a follow-up (-> overwrite)
pairs = pairs.merge(R[["mdr_report_key", "n_suppl_fda"]], on="mdr_report_key", how="left")
B["desc_recall_pre_init_with_followup_pct"] = round(100 * float((pairs.loc[pairs.desc_recall == 1, "n_suppl_fda"] > 0).mean()), 1) if pairs.desc_recall.sum() else None
B["flagged_pre_init_with_followup_pct"] = round(100 * float((pairs.loc[pairs.remedial_recall == 1, "n_suppl_fda"] > 0).mean()), 1) if pairs.remedial_recall.sum() else None
B["all_pre_init_with_followup_pct"] = round(100 * float((pairs.n_suppl_fda > 0).mean()), 1)
out["B_candidate_pairs_pre_initiation"] = B

# ---------------------------------------------------------------- E. echo attribution: candidates received after an EARLIER recall of the same device
print("echo attribution ...", flush=True)
with gzip.open(LINK / "event_keys.json.gz", "rt", encoding="utf-8") as fh:
    K = json.load(fh)
first_prior = prior_recalls(K).groupby("ev").init_p.min()          # earliest same-firm+code recall inside the 36m window
pairs["first_prior_init"] = pairs.res_event_number.map(first_prior)
pairs["has_prior"] = pairs.first_prior_init.notna()
pairs["after_prior_recall"] = (pairs.has_prior & (pairs.day >= pairs.first_prior_init.fillna(10**9))).astype(np.int8)
ev_has_prior = pairs.groupby("res_event_number").has_prior.first()
E = {"events_with_prior_same_firm_code_recall_in_36m_pct": round(100 * float(ev_has_prior.mean()), 1),
     "candidate_pairs_after_a_prior_recall_pct": round(100 * float(pairs.after_prior_recall.mean()), 1),
     "candidate_pairs_after_prior_by_tier_pct": {t: round(100 * float(g.after_prior_recall.mean()), 1) for t, g in pairs.groupby("tier")},
     "flag_rate_pct_after_prior_vs_not": {"after_prior": round(100 * float(pairs.loc[pairs.after_prior_recall == 1, "remedial_recall"].mean()), 2),
                                          "no_prior_recall_before_report": round(100 * float(pairs.loc[pairs.after_prior_recall == 0, "remedial_recall"].mean()), 2)},
     "desc_recall_rate_pct_after_prior_vs_not": {"after_prior": round(100 * float(pairs.loc[pairs.after_prior_recall == 1, "desc_recall"].mean()), 2),
                                                 "no_prior_recall_before_report": round(100 * float(pairs.loc[pairs.after_prior_recall == 0, "desc_recall"].mean()), 2)},
     "share_of_flagged_pre_init_pairs_that_follow_a_prior_recall_pct": round(100 * float(pairs.loc[pairs.remedial_recall == 1, "after_prior_recall"].mean()), 1) if pairs.remedial_recall.sum() else None,
     "share_of_desc_recall_pre_init_pairs_that_follow_a_prior_recall_pct": round(100 * float(pairs.loc[pairs.desc_recall == 1, "after_prior_recall"].mean()), 1) if pairs.desc_recall.sum() else None,
     "first_recall_events_n": int((~ev_has_prior).sum()), "first_recall_events_pairs": int((~pairs.has_prior).sum())}
out["E_echo_attribution"] = E
print(json.dumps(E, indent=1), flush=True)
print(json.dumps({k: v for k, v in B.items() if k != "share_pct_by_tier"}, indent=1), flush=True)

# ---------------------------------------------------------------- C/D. exact-key matched reports before vs after initiation
print("exact-key before/after view ...", flush=True)
by_event, res2ev = load_recalls()
ev_res = {}   # event -> its Z numbers and its RES event number (both appear in removal_correction_number)
for res, ev in res2ev.items():
    ev_res.setdefault(ev, set()).add(res.replace("-", "").upper())
    ev_res[ev].add(f"RES{ev}")
RESPAT = re.compile(r"RES\s*-?\s*(\d{4,7})", re.I)


def rcn_ids(r):
    ids = {m.group(0).replace("-", "").upper() for m in ZPAT.finditer(r or "")}
    ids |= {f"RES{m.group(1)}" for m in RESPAT.finditer(r or "")}
    return ids
udi = pd.DataFrame([(g, ev) for ev, e in K.items() for g in e["gtins"]], columns=["udi", "ev"]).drop_duplicates()
pma = pd.DataFrame([(k, ev) for ev, e in K.items() for k in e["ks"]], columns=["pma_pmn", "ev"]).drop_duplicates()
init = pd.Series({ev: e["init"] for ev, e in K.items()}, name="init")
udi_set, pma_set = set(udi.udi), set(pma.pma_pmn)
mparts = []
for f in sorted(glob.glob(str(IDX / "*.csv.gz"))):
    sh = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=["mdr_report_key", "udi", "pma_pmn"])
    sh = sh[sh.udi.isin(udi_set) | sh.pma_pmn.isin(pma_set)]
    m = pd.concat([sh.merge(udi, on="udi")[["mdr_report_key", "ev"]], sh.merge(pma, on="pma_pmn")[["mdr_report_key", "ev"]]]).drop_duplicates()
    mparts.append(m)
M = pd.concat(mparts, ignore_index=True).join(init, on="ev")
M = M.merge(R[["mdr_report_key", "day", "changed", "remedial_recall", "rcn_filled", "rcn_z", "removal_correction_number", "desc_recall", "mfr_recall", "report_source_code"]], on="mdr_report_key")
M["rel"] = M.day - M.init
M = M[(M.rel >= -730) & (M.rel < 730)]
M["phase"] = np.where(M.rel < 0, "before", "after")
M["rcn_names_this_recall"] = [int(bool(rcn_ids(r) & ev_res.get(ev, set()))) for r, ev in zip(M.removal_correction_number, M.ev)]
M["rcn_names_any_recall"] = [int(bool(rcn_ids(r))) for r in M.removal_correction_number]
Cc = {"n_report_event_pairs_within_2y": int(len(M)),
      "by_phase_pct": {p: {c: round(100 * float(g[c].mean()), 2) for c in ["remedial_recall", "rcn_filled", "rcn_z", "rcn_names_any_recall", "rcn_names_this_recall", "desc_recall", "mfr_recall"]}
                       for p, g in M.groupby("phase")},
      "flagged_reports_split_pct": {p: round(100 * float(n / M.remedial_recall.sum()), 1) for p, n in M[M.remedial_recall == 1].groupby("phase").size().items()} if M.remedial_recall.sum() else None,
      "flagged_before_init_modified_after_init_pct": round(100 * float((M[(M.remedial_recall == 1) & (M.phase == "before")].changed > M[(M.remedial_recall == 1) & (M.phase == "before")].init).mean()), 1),
      "after_init_share_caught_by_flag_or_rcn_pct": round(100 * float(((M.remedial_recall == 1) | (M.rcn_filled == 1))[M.phase == "after"].mean()), 1),
      "after_init_by_source_pct_flagged": {str(s): round(100 * float(g.remedial_recall.mean()), 1) for s, g in M[M.phase == "after"].groupby("report_source_code", observed=True) if len(g) > 1000},
      "monthly_flag_rate_pct": {str(int(m)): round(100 * float(g.remedial_recall.mean()), 1) for m, g in M.groupby(np.floor(M.rel / 30.44)) if -12 <= m < 12}}
out["C_exact_key_before_after"] = Cc
D = {"corpus_rcn_filled_pct": A["share_pct"]["rcn_filled"], "corpus_rcn_z_format_pct": A["share_pct"]["rcn_z"],
     "rcn_examples_non_z": R.loc[(R.rcn_filled == 1) & (R.rcn_z == 0), "removal_correction_number"].value_counts().head(10).to_dict(),
     "exact_key_pairs_after_init_rcn_names_matched_recall_pct": Cc["by_phase_pct"].get("after", {}).get("rcn_names_this_recall"),
     "exact_key_pairs_before_init_rcn_names_matched_recall_pct": Cc["by_phase_pct"].get("before", {}).get("rcn_names_this_recall")}
out["D_removal_correction_number"] = D
json.dump(out, open(LINK / "report_integrity_summary.json", "w"), indent=1, default=str)
print(json.dumps(Cc, indent=1))
print(json.dumps(D, indent=1, default=str))
print("DONE ->", LINK / "report_integrity_summary.json")
