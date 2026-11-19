#!/usr/bin/env python3
"""Do the tiers mean what they claim? Pull REAL matched report<->recall pairs
per sub-tier and check manufacturer / product agreement, plus print examples.

For each sub-tier: sample 30 recall events (2013+) where it fired (36m),
recompute the matches on the report index for those events, fetch up to 5
matched reports each, and measure:
  - manufacturer agreement: fuzzy(recall firm, report mfr) >= 70
    OR report reg_no == recall firm_fei_number
  - product-code agreement: report code in recall codes (always true by
    construction for T3-T5; a real test for T1_udi / T2 which don't require it)
Also: for events with NO premarket match, what does the recall's
other_submission_description say (exempt / pre-amendment / PMA-only)?

Output: data/linking/tier_sanity_audit.json + printed examples.
Run: .venv/bin/python scripts/linking/03_tier_sanity_audit.py   (~10 min)
"""
import bisect
import csv
import glob
import io
import json
import pathlib
import random
import re
import zipfile
from collections import Counter, defaultdict
from datetime import date

import pandas as pd
from rapidfuzz import fuzz

ROOT = pathlib.Path(__file__).resolve().parents[2]
IDX = ROOT / "data" / "linking" / "report_index"
FREEZE = ROOT / "data" / "freeze" / "2026-08-31"
COV = ROOT / "data" / "linking" / "identifier_coverage_events.csv"
OUT = ROOT / "data" / "linking" / "tier_sanity_audit.json"
WINDOW = 1095
PER_TIER = 30
PER_EVENT = 5
random.seed(20260902)

NON_ALNUM = re.compile(r"[^A-Z0-9]")
LEGAL = re.compile(r"\b(INC|INCORPORATED|LLC|LTD|LIMITED|CORP|CORPORATION|CO|COMPANY|GMBH|AG|SA|BV|PLC|LP|SRL|SPA|PTY|KK|NV|DIV|DIVISION|OF)\b\.?")
SPLIT = re.compile(r"[\s,;:/\\|()\[\]{}<>\"']+")
GTIN14 = re.compile(r"(?<!\d)(\d{14})(?!\d)")
PMA_SUPP = re.compile(r"^(P\d{6})S\d+$")
WS = re.compile(r"\s+")
MIN_PREFIX, PREFIX_RATIO, GS1_LEN, MAX_TOKEN_LEN = 5, 0.6, 9, 20


def norm_id(s): return NON_ALNUM.sub("", (s or "").upper())
def norm_pma(s):
    v = norm_id(s); m = PMA_SUPP.match(v); return m.group(1) if m else v
def norm_text(s): return WS.sub(" ", (s or "").upper().strip())
def norm_firm(s):
    s = (s or "").upper().replace("&", " AND "); s = re.sub(r"[^A-Z0-9 ]", " ", s)
    return WS.sub(" ", LEGAL.sub(" ", s)).strip()
def id_tokens(*texts):
    toks = set()
    for t in texts:
        for raw in SPLIT.split((t or "").upper()):
            tok = NON_ALNUM.sub("", raw)
            if MIN_PREFIX <= len(tok) <= MAX_TOKEN_LEN and any(c.isdigit() for c in tok) and not tok.isdigit() and not re.search(r"\d{14}", tok):
                toks.add(tok)
    return toks
def lot_tokens(code_info):
    toks = set()
    for raw in SPLIT.split((code_info or "").upper()):
        tok = NON_ALNUM.sub("", raw)
        if MIN_PREFIX <= len(tok) <= MAX_TOKEN_LEN and any(c.isdigit() for c in tok) and not re.search(r"\d{14}", tok) and not re.fullmatch(r"(19|20)\d{6}", tok):
            toks.add(tok)
    return toks
def to_ord(s):
    s = str(s)
    try: return date(int(s[:4]), int(s[4:6]), int(s[6:8])).toordinal() if len(s) == 8 else None
    except ValueError: return None
def lcp_ok(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n >= MIN_PREFIX and n >= PREFIX_RATIO * max(len(a), len(b))


# ---------------------------------------------------------------- recall events
with zipfile.ZipFile(FREEZE / "raw_bulk" / "device-recall.json.zip") as zf:
    with zf.open(zf.namelist()[0]) as fh:
        recalls = json.load(io.TextIOWrapper(fh, encoding="utf-8"))["results"]
by_event = defaultdict(list)
for r in recalls:
    by_event[r.get("res_event_number")].append(r)
cov = pd.read_csv(COV, dtype=str, keep_default_na=False)
for c in cov.columns:
    if c.startswith("36m_T") or c.startswith("24m_T"):
        cov[c] = cov[c].astype(int)

SUBS = ["T1_udi", "T1_token", "T3_premarket", "T2_catmodel", "T2_brand", "T4_fei", "T4_gs1", "T4_name", "T5_code"]
AUDIT_COL = {"T1_token": "T1_token_raw", "T2_catmodel": "T2_catmodel_raw", "T2_brand": "T2_brand_raw"}  # audit the UNGUARDED pools (guarded ones agree by construction)
sample = {}
for s in SUBS:
    pool = cov[cov[f"36m_{AUDIT_COL.get(s, s)}"] > 0]["res_event_number"].tolist()
    sample[s] = random.sample(pool, min(PER_TIER, len(pool)))
sampled_events = {ev for evs in sample.values() for ev in evs}
firm_matches = dict(zip(cov.res_event_number, cov.firm_matches))

E = {}
for ev in sampled_events:
    rs = by_event.get(ev, [])
    if not rs: continue
    init = to_ord(min((r.get("event_date_initiated") or "9").replace("-", "")[:8] for r in rs))
    text = " ".join((r.get("code_info") or "") + " " + (r.get("product_description") or "") for r in rs)
    gt = set(GTIN14.findall(text))
    E[ev] = {"init": init, "lo": init - WINDOW, "firm": rs[0].get("recalling_firm", ""),
             "firm_n": norm_firm(rs[0].get("recalling_firm")), "desc": norm_text(text)[:300],
             "codes": {norm_id(r.get("product_code")) for r in rs} - {""},
             "ks": {norm_pma(k) for r in rs for k in (r.get("k_numbers") or []) + (r.get("pma_numbers") or [])} - {""},
             "gtins": gt, "gs1": {g[:GS1_LEN] for g in gt}, "toks": id_tokens(text), "lots": lot_tokens(text),
             "fei": re.sub(r"\D", "", rs[0].get("firm_fei_number") or ""),
             "names": set(filter(None, (firm_matches.get(ev) or "").split(";")))}

# lookup dicts key -> events
L = defaultdict(lambda: defaultdict(set))
for ev, e in E.items():
    for g in e["gtins"]: L["udi"][g].add(ev)
    for c in e["codes"]:
        for t in e["lots"]: L["lot"][(c, t)].add(ev)
        for g in e["gs1"]: L["gs1"][(c, g)].add(ev)
        if e["fei"]: L["fei"][(c, e["fei"])].add(ev)
        for nm in e["names"]: L["name"][(c, nm)].add(ev)
        L["code"][c].add(ev)
    for k in e["ks"]: L["pma"][k].add(ev)
tok_events = defaultdict(set)
for ev, e in E.items():
    for t in e["toks"]: tok_events[t].add(ev)
all_toks = sorted(tok_events)

found = defaultdict(lambda: defaultdict(list))  # sub -> ev -> [report dicts]
catmodel_cache = {}

def catmodel_events(val):
    if val in catmodel_cache: return catmodel_cache[val]
    evs = set()
    if len(val) >= MIN_PREFIX:
        stem = val[:MIN_PREFIX]
        lo = bisect.bisect_left(all_toks, stem); hi = bisect.bisect_left(all_toks, stem + "￿")
        for t in all_toks[lo:hi]:
            if lcp_ok(t, val): evs |= tok_events[t]
        # also tokens shorter than val sharing prefix: scan tokens that are prefixes of val
        for Lp in range(MIN_PREFIX, len(val)):
            if val[:Lp] in tok_events and lcp_ok(val[:Lp], val): evs |= tok_events[val[:Lp]]
    catmodel_cache[val] = evs
    return evs

def add(sub, ev, row, day):
    e = E[ev]
    if e["lo"] <= day < e["init"] and len(found[sub][ev]) < PER_EVENT:
        found[sub][ev].append(row)

print("scanning index ...", flush=True)
shards = sorted(glob.glob(str(IDX / "*.csv.gz")))
for i, f in enumerate(shards):
    sh = pd.read_csv(f, dtype=str, keep_default_na=False)
    sh["day"] = pd.to_datetime(sh.date_received, format="%Y%m%d", errors="coerce").map(lambda d: d.toordinal() if pd.notna(d) else -1)
    sub = sh[(sh.udi.isin(L["udi"])) | (sh.pma_pmn.isin(L["pma"])) | (sh.product_code.isin(L["code"]))]
    for row in sub.itertuples(index=False):
        r = row._asdict(); code = r["product_code"]; day = r["day"]
        if r["udi"] in L["udi"]:
            for ev in L["udi"][r["udi"]]: add("T1_udi", ev, r, day)
        if r["pma_pmn"] in L["pma"]:
            for ev in L["pma"][r["pma_pmn"]]: add("T3_premarket", ev, r, day)
        if code in L["code"]:
            for ev in L["lot"].get((code, r["lot"]), ()): add("T1_token", ev, r, day)
            if len(r["udi"]) == 14:
                for ev in L["gs1"].get((code, r["udi"][:GS1_LEN]), ()): add("T4_gs1", ev, r, day)
            for ev in L["fei"].get((code, r["reg_no"]), ()): add("T4_fei", ev, r, day)
            for ev in L["name"].get((code, norm_firm(r["mfr"])), ()): add("T4_name", ev, r, day)
            for ev in L["code"][code]:
                e = E[ev]
                if ev in sample["T5_code"]: add("T5_code", ev, r, day)
                if ev in sample["T2_brand"] and len(r["brand"]) >= 5 and r["brand"] in e["desc"]: add("T2_brand", ev, r, day)
            if r["catalog"] or r["model"]:
                for val in (r["catalog"], r["model"]):
                    if val:
                        for ev in catmodel_events(val):
                            if code in E[ev]["codes"] and ev in sample["T2_catmodel"]: add("T2_catmodel", ev, r, day)
    if i % 40 == 0:
        print(f"  [{i+1}/{len(shards)}]", flush=True)

# ---------------------------------------------------------------- evaluate
def mfr_agree(e, r):
    if e["fei"] and r["reg_no"] == e["fei"]: return True
    return fuzz.token_set_ratio(e["firm_n"], norm_firm(r["mfr"])) >= 70

result, examples = {}, {}
for s in SUBS:
    pairs = [(ev, r) for ev in sample[s] for r in found[s].get(ev, [])]
    if not pairs:
        result[s] = {"events_sampled": len(sample[s]), "pairs": 0}; continue
    ma = sum(mfr_agree(E[ev], r) for ev, r in pairs)
    ca = sum(r["product_code"] in E[ev]["codes"] for ev, r in pairs)
    result[s] = {"events_sampled": len(sample[s]), "events_with_pairs": len(found[s]),
                 "pairs": len(pairs), "mfr_agree_pct": round(100 * ma / len(pairs), 1),
                 "code_agree_pct": round(100 * ca / len(pairs), 1)}
    ex = []
    for ev, r in random.sample(pairs, min(4, len(pairs))):
        e = E[ev]
        ex.append({"recall_firm": e["firm"][:40], "recall_desc": e["desc"][:90], "recall_codes": sorted(e["codes"])[:3],
                   "report_mfr": r["mfr"][:40], "report_brand": r["brand"][:50], "report_code": r["product_code"],
                   "report_model": r["model"][:20], "report_catalog": r["catalog"][:20], "report_lot": r["lot"][:20],
                   "report_udi": r["udi"], "report_pma": r["pma_pmn"], "agree_mfr": mfr_agree(e, r)})
    examples[s] = ex

# why no premarket match? other_submission_description on events with 36m_T2 == 0
osd = Counter()
no_k_events = set(cov[cov["36m_T3_premarket"] == 0]["res_event_number"])
for ev in no_k_events:
    rs = by_event.get(ev, [])
    vals = {norm_text(r.get("other_submission_description")) for r in rs} - {""}
    ks = {k for r in rs for k in (r.get("k_numbers") or []) + (r.get("pma_numbers") or [])}
    if ks: osd["has K/PMA but no report carries it"] += 1
    elif not vals: osd["no K/PMA, no other_submission_description"] += 1
    else:
        v = sorted(vals)[0]
        key = "EXEMPT" if "EXEMPT" in v else "PRE-AMENDMENT/PREAMENDMENT" if "AMEND" in v else "HDE/HUMANITARIAN" if "HDE" in v or "HUMANITARIAN" in v else "OTHER: " + v[:40]
        osd[key] += 1

json.dump({"per_subtier": result, "examples": examples, "no_premarket_match_reasons": dict(osd.most_common(12))}, open(OUT, "w"), indent=1)
print("\n=== manufacturer / product-code agreement of matched pairs, per sub-tier ===")
for s, v in result.items(): print(f"  {s:<13} {v}")
print("\n=== why no premarket (T2) match, events with 36m_T2 == 0 ===")
for k, v in osd.most_common(10): print(f"  {v:>5}  {k}")
print("\n=== examples ===")
for s, ex in examples.items():
    print(f"\n[{s}]")
    for x in ex:
        print(f"  RECALL {x['recall_firm']} | {x['recall_codes']} | {x['recall_desc'][:70]}")
        print(f"  REPORT {x['report_mfr']} | {x['report_code']} | brand {x['report_brand'][:35]} | model {x['report_model']} cat {x['report_catalog']} lot {x['report_lot']} udi {x['report_udi']} pma {x['report_pma']} | mfr_agree={x['agree_mfr']}")
print(f"-> {OUT}")
