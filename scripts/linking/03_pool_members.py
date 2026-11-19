#!/usr/bin/env python3
"""Materialise identifier pools at REPORT level: one row per (recall event, report,
sub-tier) for reports received in the 36 months before initiation.

Two modes (env EVENTS):
  sample (default)  the 10 hand-verified Class I anchors + 60 random events per best
                    tier T1..T5 (~310 events), incl. a T5 same-category background sample
                    -> data/linking/semantic/pool_members.csv.gz (+ events_meta.json,
                    graded_report_numbers.json) for the semantic scripts 04-05.
  all               every 2013+ recall event, T1-T4 only (T5 is the haystack)
                    -> data/linking/candidates/candidate_table.parquet (+ events_meta.json,
                    candidate_table_summary.json): the frozen candidate universe.

Keys come from 02_identifier_coverage.py (event_keys.json.gz: GTINs, premarket numbers,
lot tokens, brand names, catalog/model values, FEIs, matched firm names, GS1 prefixes -
all as exact values of the report index), so every rule is a plain merge per shard:
  udi/premarket    exact, no firm guard (globally unique identifiers)
  token/catmodel/brand   same code AND same firm (reg_no == FEI or mfr name in matched names)
  xcatmodel (v7)   catalog/model value AND same firm, report code NOT in the recall's codes but a SIBLING code
                   (same FDA review panel; `sib_codes` in event_keys) -> T4
  fei/gs1/name     same code AND firm key
Windows: forward 36 months (FORWARD_WINDOW), earlier recalls / exposure 60 months (BACK_WINDOW, v7), see rules.py.
Per (event, sub-tier) at most CAP rows are kept as a uniform random sample (order
statistics on a random key); exact pool sizes live in identifier_coverage_events.csv.

DIRECTION=post (with EVENTS=all): the EXPOSURE table, mirror of the candidate table for the echo
design (docs/echo-attribution-2026-09-13.md, step E0): the same identifier-matched reports, but
received FROM initiation until the later of the recall's termination date and initiation + 36
months. One lookup from report -> recalls of its device already initiated at receipt ("known
recalls"), plus the per-recall echo diagnostic. -> data/linking/candidates/exposure_table.parquet
(+ exposure_table_summary.json). `before_termination` marks rows inside [initiation, termination].

DIRECTION=report (with EVENTS=all): REPORT-side coverage, echo-aware. For every one of the 22.7 M
reports: exposure (a recall of the device initiated in the 36 months BEFORE receipt: `prior_sub`,
`n_prior`, `days_since_prior`), the best tier to any recall initiated 0-36 months AFTER receipt
(`best_sub`, `n_events`, `min_lead`; uncapped), category-only flag `t5_any`, `censored` (follow-up
incomplete at the freeze), `hard_echo` (names an earlier recall, from 11 section F) and the class
exposed_hard_echo / exposed / clean_linked / category_only / none -> report_coverage.parquet
(+ report_coverage_summary.json, per year). Figure: 12_report_coverage_plot.py.
  PAIRS_SAMPLE=<n per year>: the individual matches in both directions for a stratified report sample plus the
  hard-labelled validation reports -> report_pairs_sample.parquet + report_sample_keys.parquet (input of 05
  SET=report_sample, the text attribution echo-vs-recall-ahead; see the PAIRS_SAMPLE comment below).

Run: .venv/bin/python scripts/linking/03_pool_members.py                # sample
     EVENTS=all CAP=5000 .venv/bin/python scripts/linking/03_pool_members.py
     EVENTS=all DIRECTION=post .venv/bin/python scripts/linking/03_pool_members.py
     EVENTS=all DIRECTION=report .venv/bin/python scripts/linking/03_pool_members.py
     EVENTS=all DIRECTION=report PAIRS_SAMPLE=50000 .venv/bin/python scripts/linking/03_pool_members.py
"""
import glob
import gzip
import json
import os
import pathlib
import random
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rules import BACK_WINDOW, FORWARD_WINDOW, IDX, LINK, SEM, SUB2TIER, SUBTIERS, GS1_LEN, load_recalls, norm_firm, sibling_codes, to_ord  # noqa: E402

MODE = os.environ.get("EVENTS", "sample")
# pre = candidate table (reports before initiation), post = exposure table (after initiation),
# report = REPORT-side coverage: for every report, the best identifier tier to ANY recall initiated in the 36 months
#          after receipt (uncapped, aggregated per report) + category-only flag + censoring -> report_coverage.parquet
DIRECTION = os.environ.get("DIRECTION", "pre")
if DIRECTION in ("post", "report") and MODE != "all":
    sys.exit(f"DIRECTION={DIRECTION} needs EVENTS=all")
# PAIRS_SAMPLE=<n reports per receipt year> (DIRECTION=report only): instead of the aggregated coverage table, write
# the individual (report, recall) identifier matches in BOTH directions (recalls initiated in the 36 months before
# receipt = the report's known recalls; recalls in the 36 months after = the links the pipeline looks for) for a
# stratified random sample of reports, plus the hard-labelled reports needed to validate a text attribution
# (reports that name an earlier recall = truth "echo"; manufacturer precursor labels = truth "recall ahead").
# -> candidates/report_pairs_sample.parquet + report_sample_keys.parquet; consumed by 05 SET=report_sample.
PAIRS_SAMPLE = int(os.environ.get("PAIRS_SAMPLE", 0))
if PAIRS_SAMPLE and DIRECTION != "report":
    sys.exit("PAIRS_SAMPLE needs DIRECTION=report")
FREEZE_DAY = to_ord("2026-08-31")   # corpus freeze: a report needs day + WINDOW <= FREEZE_DAY for a complete follow-up
WINDOW = FORWARD_WINDOW             # 36 months: reports before initiation (candidate pairs), recalls after receipt (report view)
BACK = BACK_WINDOW                  # 60 months (v7): exposure / earlier recalls of the device at receipt (rules.py for the data)
CAP = int(os.environ.get("CAP", 5000 if MODE == "all" else 3000))
CAP_BY_SUB = {"code": 300} if MODE == "sample" else {}
if MODE == "sample":
    CAP_BY_SUB.update({"fei": 600, "gs1": 600, "name": 600})
PER_TIER = 60
ANCHORS = ["Z-1667-2025", "Z-1609-2024", "Z-0427-2026", "Z-2334-2025", "Z-0120-2021",
           "Z-0610-2020", "Z-1285-2024", "Z-0094-2024", "Z-0002-2025", "Z-0154-2023"]
OUT_DIR = SEM if MODE == "sample" else LINK / "candidates"
if os.environ.get("OUT_DIR"):   # smoke runs (e.g. SHARDS=8) write elsewhere so the live tables are never overwritten
    OUT_DIR = pathlib.Path(os.environ["OUT_DIR"])
OUT_DIR.mkdir(parents=True, exist_ok=True)
random.seed(20260903)
rng = np.random.default_rng(20260903)
SUB_ID = {s: i for i, s in enumerate(SUBTIERS)}

# ---------------------------------------------------------------- events
with gzip.open(LINK / "event_keys.json.gz", "rt", encoding="utf-8") as fh:
    KEYS = json.load(fh)
cov = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
by_event, res2ev = load_recalls()

if MODE == "sample":
    chosen = {res2ev[a]: "anchor" for a in ANCHORS if a in res2ev}
    for t in ("T1", "T2", "T3", "T4", "T5"):
        pool = [e for e in cov[cov["36m_best_tier"] == t].res_event_number if e not in chosen and e in KEYS]
        for e in random.sample(pool, min(PER_TIER, len(pool))):
            chosen[e] = t
else:
    best = dict(zip(cov.res_event_number, cov["36m_best_tier"]))
    chosen = {ev: best.get(ev, "") for ev in KEYS}
E = {ev: KEYS[ev] for ev in chosen if ev in KEYS}
print(f"mode={MODE} events={len(E)} cap={CAP}", flush=True)

# ---------------------------------------------------------------- key tables (exact merge keys)
def table(rows, cols):
    df = pd.DataFrame(rows, columns=cols).drop_duplicates()
    return df if len(df) else pd.DataFrame(columns=cols)

K = {
    "udi": table([(g, ev) for ev, e in E.items() for g in e["gtins"]], ["udi", "ev"]),
    "premarket": table([(k, ev) for ev, e in E.items() for k in e["ks"]], ["pma_pmn", "ev"]),
    "cat": table([(c, v, ev) for ev, e in E.items() for c in e["codes"] for v in e["cats"]], ["product_code", "catalog", "ev"]),
    "model": table([(c, v, ev) for ev, e in E.items() for c in e["codes"] for v in e["models"]], ["product_code", "model", "ev"]),
    "brand": table([(c, b, ev) for ev, e in E.items() for c in e["codes"] for b in e["brands"]], ["product_code", "brand", "ev"]),
    "fei": table([(c, f, ev) for ev, e in E.items() for c in e["codes"] for f in e["feis"]], ["product_code", "reg_no", "ev"]),
    "gs1": table([(c, g, ev) for ev, e in E.items() for c in e["codes"] for g in e["gs1"]], ["product_code", "gs1", "ev"]),
    "name": table([(c, n, ev) for ev, e in E.items() for c in e["codes"] for n in e["names"]], ["product_code", "mfr_n", "ev"]),
}
# v7: catalog/model values without the product code in the key; the code check happens after the merge against the
# recall's SIBLING codes (same FDA review panel, not its own) via EVSIB, then the firm guard -> sub-tier xcatmodel (T4).
# event_keys.json.gz from 02 v7 carries `sib_codes`; older key files get them computed here.
for e in E.values():
    if "sib_codes" not in e:
        e["sib_codes"] = sorted(sibling_codes(set(e["codes"])))
K["xcat"] = table([(v, ev) for ev, e in E.items() if e["sib_codes"] for v in e["cats"]], ["catalog", "ev"])
K["xmodel"] = table([(v, ev) for ev, e in E.items() if e["sib_codes"] for v in e["models"]], ["model", "ev"])
EVSIB = table([(ev, c) for ev, e in E.items() for c in e["sib_codes"]], ["ev", "product_code"])
if MODE == "sample":
    K["code"] = table([(c, ev) for ev, e in E.items() for c in e["codes"]], ["product_code", "ev"])
# lot/serial tokens: some recalls list ~900k serials, so (code, lot, ev) would be 100M+ rows.
# Keep a sorted (lot -> ev) series (22.7M rows), probe it with the shard's lot values, and
# apply the code check afterwards via EVCODE.
LOT = pd.Series([ev for ev, e in E.items() for _ in e["lots"]], index=[t for e in E.values() for t in e["lots"]], name="ev").sort_index()
EVCODE = table([(ev, c) for ev, e in E.items() for c in e["codes"]], ["ev", "product_code"])
G_fei = table([(ev, f) for ev, e in E.items() for f in e["feis"]], ["ev", "reg_no"])
G_name = table([(ev, n) for ev, e in E.items() for n in e["names"]], ["ev", "mfr_n"])
EV = pd.DataFrame({"ev": list(E), "init": [E[ev]["init"] for ev in E]})
EV["lo"] = EV.init - WINDOW
# termination = latest event_date_terminated over the event's products (-1 if none); exposure window ends at
# the later of termination and initiation + WINDOW
TERM = {ev: max([to_ord(r.get("event_date_terminated")) for r in by_event.get(ev, []) if r.get("event_date_terminated")] or [-1]) for ev in E}
EV["term"] = EV.ev.map(TERM)
EV["hi"] = np.maximum(EV.term, EV.init + BACK)
if DIRECTION == "post":
    print(f"exposure window: initiation -> max(termination, +{BACK} d); events with termination date: {(EV.term > 0).mean():.1%}", flush=True)
print("key rows: " + " ".join(f"{k}={len(v):,}" for k, v in K.items()) + f" lot={len(LOT):,}", flush=True)

GUARDED = {"token", "cat", "model", "brand", "xcat", "xmodel"}
SUB_OF = {"cat": "catmodel", "model": "catmodel", "xcat": "xcatmodel", "xmodel": "xcatmodel"}
XCODE = {"xcat", "xmodel"}   # merged without product code, then restricted to the recall's sibling codes


def guard(m):
    """keep rows whose report belongs to the event's firm (reg_no == FEI or mfr name matched)"""
    a = m.merge(G_fei, on=["ev", "reg_no"])
    b = m.merge(G_name, on=["ev", "mfr_n"])
    return pd.concat([a, b]).drop_duplicates(["ev", "mdr_report_key"])


def trim(df):
    """uniform sample of at most CAP rows per (event, sub-tier): keep the smallest random keys"""
    if not len(df):
        return df
    df = df.sort_values("u", kind="stable")
    rank = df.groupby(["ev", "sub"]).cumcount().to_numpy()
    cap = np.array([CAP_BY_SUB.get(s, CAP) for s in SUBTIERS])[df["sub"].to_numpy()]
    return df[rank < cap]


parts, acc = [], None
REP = []
# report mode: per product code the sorted initiation days of all events (category-only "T5" flag per report)
CODE_INITS = {}
if DIRECTION == "report":
    for ev, e in E.items():
        for c in e["codes"]:
            CODE_INITS.setdefault(c, []).append(e["init"])
    CODE_INITS = {c: np.sort(np.array(v)) for c, v in CODE_INITS.items()}
PAIRS, SKEYS = [], []
if PAIRS_SAMPLE:
    # sampling fraction per receipt year from the year totals of the last full report-mode run; a report is drawn
    # by a stable hash of its key, so the sample is reproducible and independent of shard order
    tot = {int(y): b["reports"] for y, b in json.load(open(OUT_DIR / "report_coverage_summary.json"))["by_year"].items()}
    FRAC = {y: min(1.0, PAIRS_SAMPLE / n) for y, n in tot.items()}
    lk = pd.read_parquet(LINK / "report_recall_links.parquet", columns=["mdr_report_key", "res_event_number", "relation"])
    echo_keys = lk[lk.relation == "echo"].mdr_report_key.unique()
    VAL = {k: "echo" for k in rng.choice(echo_keys, size=min(30_000, len(echo_keys)), replace=False)}
    pl = lk[lk.relation == "precursor_label"]
    top = pl.res_event_number.value_counts().index[0]          # one Medtronic event holds 84% of the labels: cap it
    pk = np.concatenate([pl[pl.res_event_number != top].mdr_report_key.unique(),
                         rng.choice(pl[pl.res_event_number == top].mdr_report_key.unique(), size=6_000, replace=False)])
    VAL.update({k: "precursor" for k in pk})
    print(f"pairs sample: {PAIRS_SAMPLE:,} reports per year (fraction {min(FRAC.values()):.3f}-{max(FRAC.values()):.3f}) "
          f"+ {sum(v == 'echo' for v in VAL.values()):,} hard-echo and {sum(v == 'precursor' for v in VAL.values()):,} precursor-label reports", flush=True)
shards = sorted(glob.glob(str(IDX / "*.csv.gz")))
if os.environ.get("SHARDS"):   # smoke test: first N shards only
    shards = shards[: int(os.environ["SHARDS"])]
if DIRECTION == "report" and os.environ.get("SUMMARY_ONLY"):   # recompute classes + summary from the existing parquet
    shards = []
for i, f in enumerate(shards):
    sh = pd.read_csv(f, dtype=str, keep_default_na=False,
                     usecols=["mdr_report_key", "date_received", "product_code", "pma_pmn", "udi", "reg_no", "mfr", "brand", "model", "catalog", "lot"])
    sh["day"] = pd.to_datetime(sh.date_received, format="%Y%m%d", errors="coerce").map(lambda d: d.toordinal() if pd.notna(d) else -1).astype(np.int64)
    sh = sh[sh.day > 0]
    sh["mfr_n"] = sh.mfr.map({c: norm_firm(c) for c in sh.mfr.unique()})
    sh["gs1"] = np.where(sh.udi.str.len() == 14, sh.udi.str[:GS1_LEN], "")
    out = []
    lots = sh.lot[sh.lot != ""].unique()
    if len(lots) and len(LOT):
        hits = LOT[LOT.index.isin(lots)]
        if len(hits):
            m = sh.merge(hits.reset_index().rename(columns={"index": "lot"}), on="lot").merge(EVCODE, on=["ev", "product_code"])
            m = guard(m)[["mdr_report_key", "ev", "day"]].copy()
            m["sub"] = SUB_ID["token"]
            out.append(m)
    for name, kt in K.items():
        if not len(kt):
            continue
        on = [c for c in kt.columns if c != "ev"]
        m = sh.merge(kt, on=on)
        if name in XCODE and len(m):
            m = m.merge(EVSIB, on=["ev", "product_code"])
        if not len(m):
            continue
        if name in GUARDED:
            m = guard(m)
        m = m[["mdr_report_key", "ev", "day"]].copy()
        m["sub"] = SUB_ID[SUB_OF.get(name, name)]
        out.append(m)
    if DIRECTION == "report":
        # per report: best sub-tier to any recall initiated within (day, day + WINDOW], number of such recalls,
        # shortest lead; category-only flag; censoring (follow-up window not complete at the freeze)
        rep = sh[["mdr_report_key", "day", "product_code"]].copy()
        if PAIRS_SAMPLE:
            year = sh.date_received.str[:4].astype(int)
            u = pd.util.hash_pandas_object(sh.mdr_report_key, index=False).to_numpy() / np.float64(2 ** 64)
            in_pop = u < year.map(FRAC).fillna(0).to_numpy()
            val = sh.mdr_report_key.map(VAL).fillna("")
            pick = in_pop | (val != "")
            SKEYS.append(pd.DataFrame({"mdr_report_key": sh.mdr_report_key[pick].to_numpy(), "day": sh.day[pick].to_numpy(),
                                       "year": year[pick].to_numpy().astype(np.int16), "in_pop": in_pop[pick], "val": val[pick].to_numpy()}))
            if out:
                mm = pd.concat(out).merge(EV[["ev", "init"]], on="ev")
                mm = mm[mm.mdr_report_key.isin(sh.mdr_report_key[pick])]
                mm = mm[(mm.init > mm.day - BACK) & (mm.init <= mm.day + WINDOW)].copy()
                mm["direction"] = np.where(mm.init <= mm.day, "prior", "forward")
                PAIRS.append(mm.drop_duplicates(["mdr_report_key", "ev", "sub"])[["mdr_report_key", "day", "ev", "init", "sub", "direction"]])
            if (i + 1) % 20 == 0 or i == len(shards) - 1:
                print(f"  [{i+1}/{len(shards)}] sampled reports {sum(len(r) for r in SKEYS):,}, pairs {sum(len(p) for p in PAIRS):,}", flush=True)
            continue
        if out:
            mm = pd.concat(out).merge(EV[["ev", "init"]], on="ev")
            # forward: recalls of the device initiated in the 36 months AFTER receipt (the link the pipeline looks for)
            m = mm[(mm.init > mm.day) & (mm.init <= mm.day + WINDOW)]
            agg = m.groupby("mdr_report_key").agg(best_sub=("sub", "min"), n_events=("ev", "nunique"), min_lead=("init", "min"))
            rep = rep.merge(agg, left_on="mdr_report_key", right_index=True, how="left")
            rep["min_lead"] = (rep.min_lead - rep.day)
            # exposure: recalls of the device initiated in the 36 months BEFORE (or on) receipt -> the report may be echo
            p = mm[(mm.init <= mm.day) & (mm.init > mm.day - BACK)]
            aggp = p.groupby("mdr_report_key").agg(prior_sub=("sub", "min"), n_prior=("ev", "nunique"), last_prior=("init", "max"))
            rep = rep.merge(aggp, left_on="mdr_report_key", right_index=True, how="left")
            rep["days_since_prior"] = rep.day - rep.last_prior
        else:
            rep["best_sub"], rep["n_events"], rep["min_lead"] = np.nan, np.nan, np.nan
            rep["prior_sub"], rep["n_prior"], rep["days_since_prior"] = np.nan, np.nan, np.nan
        t5 = np.zeros(len(rep), dtype=bool)
        for code, idx in rep.groupby("product_code").indices.items():
            inits = CODE_INITS.get(code)
            if inits is None:
                continue
            d = rep.day.to_numpy()[idx]
            t5[idx] = np.searchsorted(inits, d + WINDOW, side="right") > np.searchsorted(inits, d, side="right")
        rep["t5_any"] = t5
        rep["best_sub"] = rep.best_sub.fillna(len(SUBTIERS)).astype(np.int8)     # len(SUBTIERS) = no identifier link
        rep["n_events"] = rep.n_events.fillna(0).astype(np.int16)
        rep["min_lead"] = rep.min_lead.fillna(-1).astype(np.int16)
        rep["prior_sub"] = rep.prior_sub.fillna(len(SUBTIERS)).astype(np.int8)
        rep["n_prior"] = rep.n_prior.fillna(0).astype(np.int16)
        rep["days_since_prior"] = rep.days_since_prior.fillna(-1).astype(np.int16)
        rep["censored"] = rep.day + WINDOW > FREEZE_DAY
        REP.append(rep[["mdr_report_key", "day", "best_sub", "n_events", "min_lead", "prior_sub", "n_prior", "days_since_prior", "t5_any", "censored"]])
        if (i + 1) % 20 == 0 or i == len(shards) - 1:
            print(f"  [{i+1}/{len(shards)}] reports {sum(len(r) for r in REP):,}", flush=True)
        continue
    if out:
        m = pd.concat(out).merge(EV, on="ev")
        if DIRECTION == "post":
            m = m[(m.day >= m.init) & (m.day < m.hi)]
        else:
            m = m[(m.day >= m.lo) & (m.day < m.init)]
        m = m.drop(columns=["lo", "init", "term", "hi"]).drop_duplicates(["ev", "mdr_report_key", "sub"])
        m["u"] = rng.random(len(m))
        parts.append(m)
    if (i + 1) % 20 == 0 or i == len(shards) - 1:
        acc = trim(pd.concat([acc] + parts) if acc is not None else pd.concat(parts)) if parts else acc
        parts = []
        print(f"  [{i+1}/{len(shards)}] rows kept {0 if acc is None else len(acc):,}", flush=True)

if PAIRS_SAMPLE:
    S = pd.concat(SKEYS, ignore_index=True)
    P = pd.concat(PAIRS, ignore_index=True)
    P["subtier"] = P["sub"].map(lambda s: SUBTIERS[s])
    P["tier"] = P.subtier.map(SUB2TIER)
    P = P.rename(columns={"ev": "res_event_number"}).drop(columns=["sub"])
    S.to_parquet(OUT_DIR / "report_sample_keys.parquet", index=False)
    P.to_parquet(OUT_DIR / "report_pairs_sample.parquet", index=False)
    print(f"DONE: {len(S):,} sampled reports ({int(S.in_pop.sum()):,} population, {int((S.val != '').sum()):,} validation), "
          f"{len(P):,} pairs ({(P.direction == 'prior').mean():.0%} prior) -> {OUT_DIR / 'report_pairs_sample.parquet'}", flush=True)
    sys.exit(0)

if DIRECTION == "report":
    BASE_COLS = ["mdr_report_key", "day", "best_sub", "n_events", "min_lead", "prior_sub", "n_prior", "days_since_prior", "t5_any", "censored"]
    R = pd.concat(REP, ignore_index=True) if REP else pd.read_parquet(OUT_DIR / "report_coverage.parquet", columns=BASE_COLS)
    LINKED = ["T1", "T2", "T3", "T4"]
    tier_of = lambda s: SUB2TIER[SUBTIERS[s]] if s < len(SUBTIERS) else "none"   # noqa: E731
    R["best_tier"] = R.best_sub.map(tier_of)
    R.loc[(R.best_tier == "none") & R.t5_any, "best_tier"] = "T5"
    R["prior_tier"] = R.prior_sub.map(tier_of)            # tier of the closest identifier match to an EARLIER recall
    R["exposed"] = R.prior_sub < len(SUBTIERS)             # a recall of the device was initiated in the 36 months before receipt
    # hard echo: the report itself names an earlier recall (11 section F, relation 'echo')
    lk = LINK / "report_recall_links.parquet"
    if lk.exists():
        echo_keys = set(pd.read_parquet(lk, columns=["mdr_report_key", "relation"]).query("relation == 'echo'").mdr_report_key)
        R["hard_echo"] = R.mdr_report_key.isin(echo_keys)
    else:
        R["hard_echo"] = False
    R["year"] = pd.to_datetime(R.day.map(lambda d: pd.Timestamp.fromordinal(int(d)))).dt.year.astype(np.int16)
    # report class, echo-aware. Exposure is graded by the tier of the earlier recall: a prior at T1-T3 (same product,
    # family or device line) carries 14-28% hard-marked echo; a prior at T4 only (same firm and category) carries 2.7%,
    # barely above the unexposed 1.1%, so it is reported separately and not treated as echo.
    R["cls"] = np.select([R.exposed & R.hard_echo, R.prior_tier.isin(["T1", "T2", "T3"]), R.prior_tier == "T4",
                          R.best_tier.isin(LINKED), R.best_tier == "T5"],
                         ["exposed_hard_echo", "exposed_product", "exposed_firm", "clean_linked", "category_only"], default="none")
    R.to_parquet(OUT_DIR / "report_coverage.parquet", index=False)

    def block(g):
        clean = g[~g.exposed]
        vc = clean.best_tier.value_counts()
        return {"reports": int(len(g)), "censored_pct": round(100 * float(g.censored.mean()), 1),
                "exposed": int(g.exposed.sum()), "exposed_hard_echo": int((g.exposed & g.hard_echo).sum()),
                "exposed_product": int((g.cls == "exposed_product").sum()), "exposed_firm": int((g.cls == "exposed_firm").sum()),
                "exposed_by_prior_tier_pct": {t: round(100 * float((g.prior_tier == t).mean()), 2) for t in ["T1", "T2", "T3", "T4"]},
                "hard_echo_pct_by_prior_tier": {t: round(100 * float(g.loc[g.prior_tier == t, "hard_echo"].mean()), 1) for t in ["T1", "T2", "T3", "T4", "none"] if (g.prior_tier == t).any()},
                "exposed_pct": round(100 * float(g.exposed.mean()), 2),
                "exposed_also_linked_forward_pct": round(100 * float(g.loc[g.exposed, "best_tier"].isin(LINKED).mean()), 1) if g.exposed.any() else None,
                **{f"clean_{t}": int(vc.get(t, 0)) for t in ["T1", "T2", "T3", "T4", "T5", "none"]},
                "clean_T1_pct": round(100 * float((clean.best_tier == "T1").sum() / len(g)), 2),
                "clean_T1_T2_pct": round(100 * float(clean.best_tier.isin(["T1", "T2"]).sum() / len(g)), 2),
                "clean_T1_T3_pct": round(100 * float(clean.best_tier.isin(["T1", "T2", "T3"]).sum() / len(g)), 2),
                "clean_T1_T4_pct": round(100 * float(clean.best_tier.isin(LINKED).sum() / len(g)), 2),
                "any_T1_T4_pct_ignoring_exposure": round(100 * float(g.best_tier.isin(LINKED).mean()), 2),
                "median_n_recalls_clean_linked": float(clean.loc[clean.best_tier.isin(LINKED), "n_events"].median()) if clean.best_tier.isin(LINKED).any() else None,
                "median_lead_days_clean_linked": float(clean.loc[clean.min_lead >= 0, "min_lead"].median()) if (clean.min_lead >= 0).any() else None}
    by_year = {int(y): block(g) for y, g in R.groupby("year")}
    full = R[~R.censored]
    summary = {"mode": MODE, "direction": DIRECTION, "window_days": WINDOW, "freeze": "2026-08-31", "n_reports": int(len(R)),
               "reports_with_complete_followup": int(len(full)), "reports_censored": int(R.censored.sum()),
               "complete_followup": block(full),
               "complete_followup_class_pct": {c: round(100 * float((full.cls == c).mean()), 2) for c in ["exposed_hard_echo", "exposed_product", "exposed_firm", "clean_linked", "category_only", "none"]},
               "forward_T1_T4_pct_by_prior_tier": {t: round(100 * float(full.loc[full.prior_tier == t, "best_tier"].isin(LINKED).mean()), 1) for t in ["T1", "T2", "T3", "T4", "none"]},
               "exposed_days_since_last_prior_quantiles": {q: int(full.loc[full.exposed, "days_since_prior"].quantile(q)) for q in (.1, .25, .5, .75, .9)} if full.exposed.any() else None,
               "clean_linked_n_recalls_quantiles": {q: int(full.loc[~full.exposed & full.best_tier.isin(LINKED), "n_events"].quantile(q)) for q in (.5, .75, .9, .99)},
               "clean_linked_min_lead_days_quantiles": {q: int(full.loc[~full.exposed & (full.min_lead >= 0), "min_lead"].quantile(q)) for q in (.1, .25, .5, .75, .9)},
               "by_year": by_year}
    json.dump(summary, open(OUT_DIR / "report_coverage_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_year"}, indent=1))
    print(pd.DataFrame(by_year).T[["reports", "censored_pct", "exposed_pct", "clean_T1_pct", "clean_T1_T2_pct", "clean_T1_T4_pct", "any_T1_T4_pct_ignoring_exposure", "clean_T5", "clean_none"]].to_string())
    print(f"DONE -> {OUT_DIR / 'report_coverage.parquet'}", flush=True)
    sys.exit(0)

df = acc.drop(columns=["u"]).copy()
df["subtier"] = df["sub"].map(lambda s: SUBTIERS[s])
df["tier"] = df.subtier.map(SUB2TIER)
df["init"] = df.ev.map(lambda e: E[e]["init"])
df["days_before_recall"] = df.init - df.day
df = df.rename(columns={"ev": "res_event_number"}).drop(columns=["sub", "init"])
label = dict(zip(cov.res_event_number, cov["class"]))

if DIRECTION == "post":
    df["class"] = df.res_event_number.map(label)
    df["days_after_recall"] = -df.days_before_recall
    df["before_termination"] = df.day <= df.res_event_number.map(TERM)
    df = df[["res_event_number", "class", "tier", "subtier", "mdr_report_key", "day", "days_after_recall", "before_termination"]]
    df.to_parquet(OUT_DIR / "exposure_table.parquet", index=False)
    n_exp = df.groupby("res_event_number").mdr_report_key.nunique()
    # echo diagnostic per event: identifier-matched reports in the 12 months after vs before initiation
    # (before side from the candidate table, same rules and cap)
    pre = pd.read_parquet(OUT_DIR / "candidate_table.parquet", columns=["res_event_number", "mdr_report_key", "days_before_recall"])
    n_pre12 = pre[pre.days_before_recall <= 365].groupby("res_event_number").mdr_report_key.nunique()
    n_post12 = df[df.days_after_recall < 365].groupby("res_event_number").mdr_report_key.nunique()
    both = pd.concat([n_pre12.rename("pre"), n_post12.rename("post")], axis=1).fillna(0)
    both = both[(both.pre + both.post) >= 20]
    ratio = (both.post + 1) / (both.pre + 1)
    summary = {"mode": MODE, "direction": DIRECTION, "cap_per_event_subtier": CAP, "window_days": WINDOW, "n_events_in": len(E),
               "events_with_termination_date_pct": round(100 * float((EV.term > 0).mean()), 1),
               "n_events_with_exposed_reports": int(n_exp.shape[0]), "rows": int(len(df)), "unique_reports": int(df.mdr_report_key.nunique()),
               "rows_per_tier": df.tier.value_counts().to_dict(), "rows_per_subtier": df.subtier.value_counts().to_dict(),
               "rows_before_termination_pct": round(100 * float(df.before_termination.mean()), 1),
               "exposed_reports_per_event_quantiles": {q: int(n_exp.quantile(q)) for q in (.1, .25, .5, .75, .9, .99)},
               "days_after_quantiles": {q: int(df.days_after_recall.quantile(q)) for q in (.1, .25, .5, .75, .9)},
               "echo_12m_after_vs_before": {"events_with_ge20_reports": int(len(both)),
                                            "ratio_quantiles": {q: round(float(ratio.quantile(q)), 2) for q in (.25, .5, .75, .9)},
                                            "share_gt_2x_pct": round(100 * float((ratio > 2).mean()), 1),
                                            "share_gt_5x_pct": round(100 * float((ratio > 5).mean()), 1),
                                            "share_lt_0_5x_pct": round(100 * float((ratio < .5).mean()), 1)}}
    json.dump(summary, open(OUT_DIR / "exposure_table_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print(f"DONE -> {OUT_DIR / 'exposure_table.parquet'}", flush=True)
    sys.exit(0)

# ---------------------------------------------------------------- meta (reason text etc.)
meta = {}
for ev, e in E.items():
    rs = by_event.get(ev, [])
    meta[ev] = {"stratum": chosen[ev], "firm": e["firm"], "codes": e["codes"], "init_ord": e["init"], "class": label.get(ev, ""),
                "reason": max((r.get("reason_for_recall") or "" for r in rs), key=len) if rs else ""}
json.dump(meta, open(OUT_DIR / "events_meta.json", "w"), indent=1)

if MODE == "sample":
    df["stratum"] = df.res_event_number.map(lambda e: chosen[e])
    # a report can satisfy several sub-tiers of one event; the semantic step keeps one row per (event, tier, report)
    df = df.drop_duplicates(["res_event_number", "tier", "mdr_report_key"])
    df = df[["res_event_number", "stratum", "tier", "subtier", "mdr_report_key", "day", "days_before_recall"]]
    df.to_csv(OUT_DIR / "pool_members.csv.gz", index=False)
    graded = pd.read_csv(LINK.parent / "audit_labels" / "extended_precision_graded_reason_only_stale.csv", dtype=str, keep_default_na=False)
    json.dump(sorted(set(graded.report_number)), open(OUT_DIR / "graded_report_numbers.json", "w"))
    print(f"DONE: {len(df):,} (event, tier, report) rows over {df.res_event_number.nunique()} events; per tier: {df.tier.value_counts().to_dict()}", flush=True)
else:
    df["class"] = df.res_event_number.map(label)
    df = df[["res_event_number", "class", "tier", "subtier", "mdr_report_key", "day", "days_before_recall"]]
    df.to_parquet(OUT_DIR / "candidate_table.parquet", index=False)
    # summary: per event, best tier reached and number of distinct candidate reports (capped)
    best_rank = df.groupby("res_event_number").tier.min()
    n_cand = df.groupby("res_event_number").mdr_report_key.nunique()
    exact = {s: pd.to_numeric(cov.set_index("res_event_number")[f"36m_{s}"]) for s in
             ["T1_udi", "T1_token", "T3_premarket", "T2_catmodel", "T2_brand", "T4_fei", "T4_gs1", "T4_name"]}
    capped = {s: int((v > CAP_BY_SUB.get(s.split("_")[1], CAP)).sum()) for s, v in exact.items()}
    summary = {"mode": MODE, "cap_per_event_subtier": CAP, "window_days": WINDOW, "n_events_in": len(E),
               "n_events_with_T1_T4_candidates": int(n_cand.shape[0]),
               "rows": int(len(df)), "unique_reports": int(df.mdr_report_key.nunique()),
               "rows_per_tier": df.tier.value_counts().to_dict(), "rows_per_subtier": df.subtier.value_counts().to_dict(),
               "events_by_best_tier_in_table": best_rank.value_counts().to_dict(),
               "distinct_candidates_per_event_quantiles": {q: int(n_cand.quantile(q)) for q in (.1, .25, .5, .75, .9, .99)},
               "events_hitting_cap_per_subtier": capped,
               "lead_days_quantiles": {q: int(df.days_before_recall.quantile(q)) for q in (.1, .25, .5, .75, .9)}}
    json.dump(summary, open(OUT_DIR / "candidate_table_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print(f"DONE -> {OUT_DIR / 'candidate_table.parquet'}", flush=True)
