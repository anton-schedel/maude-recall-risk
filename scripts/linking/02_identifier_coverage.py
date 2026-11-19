#!/usr/bin/env python3
"""Identifier coverage of recall events by deterministic device identifiers (v6, 2026-09-14).

For every recall event initiated 2013+, count MAUDE reports in the pre-recall
window that share an identifier, per tier (see README for the full table and history):

  T1 exact product  T1_udi: recall GTIN-14 == report udi (globally unique -> no guard)
                    T1_token: recall lot/serial/part token == report lot, same product
                    code AND SAME FIRM (report reg_no == recall FEI, or IDF-matched
                    manufacturer name) -- firm guard against token collisions
  T2 product family same product code AND same firm AND (catalog/model common prefix
                    [T2_catmodel] OR non-generic brand in recall description [T2_brand])
  T3 device line    recall k_numbers/pma_numbers (OWN fields) == report pma_pmn_number
                    (globally unique -> no guard; a clearance spans catalog numbers and codes)
  T4 firm+category  same code AND (reg_no == FEI [T4_fei] OR same 9-digit GS1 prefix of the
                    GTIN [T4_gs1] OR IDF firm-name score >= calibrated cutoff [T4_name])
  T5 category       same product code
  T0 none

History: v4 (2026-09-02) firm guard on token sub-tiers at REPORT level (unguarded counts kept as
*_raw columns); v5 (2026-09-06) gs1 T3 -> T4, IDF firm matcher replaces token_set_ratio;
v6 (2026-09-14) premarket and catalog/model+brand swapped (judge: catalog/model+brand identifies
the device better). Labels only; the counts per sub-tier never changed.
v7 (2026-09-21) new T4 sub-tier xcatmodel: firm-guarded catalog/model match on a SIBLING product code
(same FDA review panel, not in the recall's own code list; panel map from openFDA
device/classification in data/linking/product_code_classification.csv). Recovers the 18% of
manufacturer-labelled true pairs the code guard dropped (98% of them share the panel; the 21 CFR
regulation number is unusable: missing for Class III codes). Event keys carry `sib_codes` for 03.

Windows 24/36 months before event_date_initiated; clock = date_received.
Unit: recall EVENT. Outputs: data/linking/identifier_coverage_events.csv,
identifier_coverage_summary.json.  SMOKE=N -> first N shards only.
Run: .venv/bin/python scripts/linking/02_identifier_coverage.py
"""
import bisect
import csv
import glob
import gzip
import io
import json
import os
import pathlib
import re
import sys
import zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rules import NAME_CUTOFF_DEFAULT, NAME_DECAY_DEFAULT, NAME_MODE_DEFAULT, IdfFirmMatcher, load_classification, sibling_codes  # noqa: E402

PANEL = load_classification()   # v7: product code -> FDA review panel (sibling codes for the cross-code sub-tier)
from collections import defaultdict
from datetime import date

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

ROOT = pathlib.Path(__file__).resolve().parents[2]
IDX = ROOT / "data" / "linking" / "report_index"
FREEZE = ROOT / "data" / "freeze" / "2026-08-31"
OUT_DIR = ROOT / "data" / "linking"
WINDOWS = {"24m": 730, "36m": 1095}
if os.environ.get("WINDOWS"):   # e.g. WINDOWS="12m:365,24m:730,36m:1095,48m:1460,60m:1825"
    WINDOWS = {k: int(v) for k, v in (p.split(":") for p in os.environ["WINDOWS"].split(","))}
OUT_SUFFIX = os.environ.get("OUT_SUFFIX", "")   # keeps the reference outputs untouched
# v5 firm-name matching: IDF-weighted soft token overlap (rules.IdfFirmMatcher), cutoff calibrated
# from data (CALIBRATE=1 prints the sweep and exits). FIRM_CUTOFF (token_set_ratio 85) is v4, kept
# only for the calibration comparison.
NAME_CUTOFF = float(os.environ.get("NAME_CUTOFF", NAME_CUTOFF_DEFAULT))
NAME_MODE = os.environ.get("NAME_MODE", NAME_MODE_DEFAULT)
NAME_DECAY = float(os.environ.get("NAME_DECAY", NAME_DECAY_DEFAULT))
CALIBRATE = bool(os.environ.get("CALIBRATE"))
FIRM_CUTOFF = 85
MIN_PREFIX = 5
PREFIX_RATIO = 0.6
GS1_LEN = 9
GENERIC_BRAND_MFRS = 3
MAX_TOKEN_LEN = 20
EPOCH_ORD = date(1970, 1, 1).toordinal()

NON_ALNUM = re.compile(r"[^A-Z0-9]")
LEGAL = re.compile(r"\b(INC|INCORPORATED|LLC|LTD|LIMITED|CORP|CORPORATION|CO|COMPANY|GMBH|AG|SA|BV|PLC|LP|SRL|SPA|PTY|KK|NV|DIV|DIVISION|OF)\b\.?")
SPLIT = re.compile(r"[\s,;:/\\|()\[\]{}<>\"']+")
GTIN14 = re.compile(r"(?<!\d)(\d{14})(?!\d)")
PMA_SUPP = re.compile(r"^(P\d{6})S\d+$")
WS = re.compile(r"\s+")


def norm_id(s):
    return NON_ALNUM.sub("", (s or "").upper())


def norm_pma(s):
    v = norm_id(s)
    m = PMA_SUPP.match(v)
    return m.group(1) if m else v


def norm_text(s):
    return WS.sub(" ", (s or "").upper().strip())


def norm_firm(s):
    s = (s or "").upper().replace("&", " AND ")
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = LEGAL.sub(" ", s)
    return WS.sub(" ", s).strip()


def id_tokens(*texts):
    toks = set()
    for t in texts:
        for raw in SPLIT.split((t or "").upper()):
            tok = NON_ALNUM.sub("", raw)
            if (MIN_PREFIX <= len(tok) <= MAX_TOKEN_LEN and any(c.isdigit() for c in tok)
                    and not tok.isdigit() and not re.search(r"\d{14}", tok)):
                toks.add(tok)
    return toks


def lot_tokens(code_info):
    toks = set()
    for raw in SPLIT.split((code_info or "").upper()):
        tok = NON_ALNUM.sub("", raw)
        if MIN_PREFIX <= len(tok) <= MAX_TOKEN_LEN and any(c.isdigit() for c in tok) \
                and not re.search(r"\d{14}", tok) and not re.fullmatch(r"(19|20)\d{6}", tok):
            toks.add(tok)
    return toks


def to_ordinal(yyyymmdd):
    s = str(yyyymmdd)
    if len(s) != 8 or not s.isdigit():
        return None
    try:
        return date(int(s[:4]), int(s[4:6]), int(s[6:8])).toordinal()
    except ValueError:
        return None


class Vocab:
    def __init__(self, normalizer=None):
        self.ids, self.names, self.norm = {}, [], normalizer

    def encode(self, series):
        cat = pd.Categorical(series)
        local = []
        for c in cat.categories:
            v = self.norm(c) if self.norm else c
            gid = self.ids.get(v)
            if gid is None:
                gid = len(self.names)
                self.ids[v] = gid
                self.names.append(v)
            local.append(gid)
        local = np.asarray(local, dtype=np.int64)
        codes = cat.codes.astype(np.int64)
        out = local[np.where(codes >= 0, codes, 0)]
        out[codes < 0] = -1
        return out


class SortedIndex:
    def __init__(self, keys, days):
        keep = keys >= 0
        keys, days = keys[keep], days[keep]
        order = np.lexsort((days, keys))
        self.keys, self.days = keys[order], days[order]
        uniq, starts = np.unique(self.keys, return_index=True)
        ends = np.append(starts[1:], len(self.keys))
        self.bounds = dict(zip(uniq.tolist(), zip(starts.tolist(), ends.tolist())))

    def count(self, key, lo, hi):
        b = self.bounds.get(key)
        if b is None:
            return 0
        seg = self.days[b[0]:b[1]]
        return int(np.searchsorted(seg, hi, "left") - np.searchsorted(seg, lo, "left"))


# ------------------------------------------------------------ 1. report index
print("loading report index ...", flush=True)
shards = sorted(glob.glob(str(IDX / "*.csv.gz")))
if os.environ.get("SMOKE"):
    shards = shards[: int(os.environ["SMOKE"])]
    OUT_DIR = OUT_DIR / "smoke"
V = {"code": Vocab(), "pma": Vocab(), "udi": Vocab(), "gs1": Vocab(), "reg": Vocab(),
     "mfr": Vocab(norm_firm), "brand": Vocab(), "model": Vocab(), "cat": Vocab(), "lot": Vocab()}
SRC = {"code": "product_code", "pma": "pma_pmn", "udi": "udi", "reg": "reg_no", "mfr": "mfr",
       "brand": "brand", "model": "model", "cat": "catalog", "lot": "lot"}
cols = defaultdict(list)
for f in shards:
    sh = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=["date_received"] + list(SRC.values()))
    d = pd.to_datetime(sh["date_received"], format="%Y%m%d", errors="coerce")
    cols["day"].append(((d - pd.Timestamp("1970-01-01")).dt.days + EPOCH_ORD).fillna(-1).astype(np.int64).to_numpy())
    for k, c in SRC.items():
        cols[k].append(V[k].encode(sh[c]))
    cols["gs1"].append(V["gs1"].encode(sh["udi"].str[:GS1_LEN].where(sh["udi"].str.len() == 14, "")))
arr = {k: np.concatenate(v) for k, v in cols.items()}
del cols
valid = arr["day"] > 0
arr = {k: v[valid] for k, v in arr.items()}
DAY = arr["day"]
print(f"  {len(DAY):,} reports; vocab " + " ".join(f"{k}={len(v.names):,}" for k, v in V.items()), flush=True)

N_CODE = len(V["code"].names)
N_REG = len(V["reg"].names)
N_MFR = len(V["mfr"].names)
code_k = arr["code"]


def keyed(name):
    empty = V[name].ids.get("", -1)
    return np.where(arr[name] == empty, -1, arr[name])


def combo(k):
    return np.where(k >= 0, k * N_CODE + code_k, -1)


K = {n: keyed(n) for n in ("pma", "udi", "gs1", "reg", "mfr", "brand", "model", "cat", "lot")}
idx = {
    "udi": SortedIndex(K["udi"], DAY),
    "pma": SortedIndex(K["pma"], DAY),
    "code": SortedIndex(code_k, DAY),
    "gs1_code": SortedIndex(combo(K["gs1"]), DAY),
    "reg_code": SortedIndex(combo(K["reg"]), DAY),
    "mfr_code": SortedIndex(combo(K["mfr"]), DAY),
    "lot_code_raw": SortedIndex(combo(K["lot"]), DAY),
    "brand_code_raw": SortedIndex(combo(K["brand"]), DAY),
    "model_code_raw": SortedIndex(combo(K["model"]), DAY),
    "cat_code_raw": SortedIndex(combo(K["cat"]), DAY),
}
mfr_by_code = defaultdict(set)
for m, c in np.unique(np.stack([K["mfr"], code_k], 1)[K["mfr"] >= 0], axis=0):
    mfr_by_code[int(c)].add(int(m))
mfr_names_by_code = {c: ([V["mfr"].names[m] for m in ms], list(ms)) for c, ms in mfr_by_code.items()}
brand_mfrs = defaultdict(set)
sel = (K["brand"] >= 0) & (K["mfr"] >= 0)
for b, c, m in np.unique(np.stack([K["brand"], code_k, K["mfr"]], 1)[sel], axis=0):
    brand_mfrs[(int(b), int(c))].add(int(m))
brands_by_code = defaultdict(list)
for (b, c), ms in brand_mfrs.items():
    name = V["brand"].names[b]
    if len(name) >= 5 and len(ms) <= GENERIC_BRAND_MFRS:
        brands_by_code[c].append((name, b))
del brand_mfrs
sorted_cat, sorted_model = sorted(V["cat"].ids), sorted(V["model"].ids)
firm_matcher = IdfFirmMatcher(V["mfr"].names, mode=NAME_MODE, decay=NAME_DECAY)
print("  base indexes built", flush=True)


def family_ids(tok, sorted_names, vocab):
    out = set()
    stem = tok[:MIN_PREFIX]
    lo = bisect.bisect_left(sorted_names, stem)
    hi = bisect.bisect_left(sorted_names, stem + "￿")
    for name in sorted_names[lo:min(hi, lo + 2000)]:
        n = 0
        for a, b in zip(tok, name):
            if a != b:
                break
            n += 1
        if n >= MIN_PREFIX and n >= PREFIX_RATIO * max(len(tok), len(name)):
            out.add(vocab.ids[name])
    return out


# ------------------------------------------------------------ 2. recall events (2013+)
print("loading recall events ...", flush=True)
with zipfile.ZipFile(FREEZE / "raw_bulk" / "device-recall.json.zip") as zf:
    with zf.open(zf.namelist()[0]) as fh:
        recalls = json.load(io.TextIOWrapper(fh, encoding="utf-8"))["results"]
by_event = defaultdict(list)
for r in recalls:
    by_event[r.get("res_event_number") or f"NOEVENT::{r.get('product_res_number')}"].append(r)
label = {row["res_event_number"]: row for row in csv.DictReader(open(FREEZE / "recall_events.csv"))}

events = []
for ev, rs in by_event.items():
    lab = label.get(ev)
    if not lab or not lab["event_date_initiated"] or int(lab["event_date_initiated"][:4]) < 2013:
        continue
    init = to_ordinal(lab["event_date_initiated"].replace("-", "")[:8])
    if not init:
        continue
    ks, gtins, toks, lots, feis, desc = set(), set(), set(), set(), set(), []
    for r in rs:
        for k in (r.get("k_numbers") or []) + (r.get("pma_numbers") or []):   # own fields only
            ks.add(norm_pma(k))
        text = (r.get("code_info") or "") + " " + (r.get("product_description") or "")
        gtins |= set(GTIN14.findall(text))
        toks |= id_tokens(text)
        lots |= lot_tokens(r.get("code_info"))
        fei = re.sub(r"\D", "", r.get("firm_fei_number") or "")
        if fei:
            feis.add(fei)
        desc.append(norm_text(r.get("product_description")))
    ks.discard("")
    events.append({"event": ev, "init": init, "class": lab["classification"],
                   "year": lab["event_date_initiated"][:4], "firm": lab["recalling_firm"],
                   "firm_n": norm_firm(lab["recalling_firm"]), "root": lab["root_causes"],
                   "ks": ks, "gtins": gtins, "gs1": {g[:GS1_LEN] for g in gtins},
                   "toks": toks, "lots": lots, "feis": feis, "desc": " | ".join(desc),
                   "codes": {norm_id(r.get("product_code")) for r in rs} - {""}})
print(f"  {len(events):,} recall events 2013+", flush=True)

# ------------------------------------------------------------ 2b. NAME_CUTOFF calibration (CALIBRATE=1)
if CALIBRATE:
    # Positives at scale: manufacturer names on reports whose registration number IS the recall's
    # FEI, same product code -> the firm's own reporting names incl. corporate variants and typos.
    # Labelled negatives/positives: the LLM-judged pairs (device_match DIFFERENT_FIRM vs same firm).
    print("calibrating NAME_CUTOFF ...", flush=True)
    sel = (K["reg"] >= 0) & (K["mfr"] >= 0)
    trip, cnt = np.unique(np.stack([K["reg"][sel], code_k[sel], K["mfr"][sel]], 1), axis=0, return_counts=True)
    fei_names = defaultdict(list)
    for (r, c, m), n in zip(trip.tolist(), cnt.tolist()):
        fei_names[(r, c)].append((m, n))
    del trip, cnt, sel
    MODES = IdfFirmMatcher.MODES
    pos = []   # one row per (event, FEI-confirmed manufacturer name)
    for e in events:
        code_ids = [V["code"].ids[c] for c in e["codes"] if c in V["code"].ids]
        reg_ids = [V["reg"].ids[f] for f in e["feis"] if f in V["reg"].ids]
        seen = set()
        for cid in code_ids:
            for r in reg_ids:
                for m, n in fei_names.get((r, cid), ()):
                    if m in seen:
                        continue
                    seen.add(m)
                    nm = V["mfr"].names[m]
                    row = {"event": e["event"], "recall_firm": e["firm_n"], "name": nm, "n_reports": n,
                           "old": fuzz.token_set_ratio(e["firm_n"], nm)}
                    for md in MODES:
                        row[md] = firm_matcher.score_names(e["firm_n"], nm, md)
                    pos.append(row)
    pos = pd.DataFrame(pos)
    jd = pd.read_csv(ROOT / "data" / "linking" / "semantic" / "judge_results_joined.csv", dtype=str, keep_default_na=False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jd = jd[jd.device_match != "UNCLEAR"].copy()
    for md in MODES:
        jd[md] = [firm_matcher.score_names(norm_firm(a), norm_firm(b), md) for a, b in zip(jd.recall_firm, jd.report_mfr)]
    jd["old"] = [fuzz.token_set_ratio(norm_firm(a), norm_firm(b)) for a, b in zip(jd.recall_firm, jd.report_mfr)]
    jd["neg"] = jd.device_match == "DIFFERENT_FIRM"

    def evaluate(col, tau):
        kept = jd[jd[col] >= tau]
        return {"mode": col, "cutoff": tau,
                "fei_pos_names_recall_pct": round(100 * (pos[col] >= tau).mean(), 1),
                "fei_pos_reports_recall_pct": round(100 * pos.n_reports[pos[col] >= tau].sum() / pos.n_reports.sum(), 1),
                "judged_kept": int(len(kept)), "judged_neg_kept": int(kept.neg.sum()),
                "judged_precision_pct": round(100 * (1 - kept.neg.mean()), 1) if len(kept) else None,
                "judged_pos_recall_pct": round(100 * (~kept.neg).sum() / (~jd.neg).sum(), 1)}

    sweep = [evaluate(md, round(t, 2)) for md in MODES for t in np.arange(0.20, 0.96, 0.05)]
    ref = evaluate("old", FIRM_CUTOFF); ref["mode"] = "v4 token_set_ratio"
    # data-driven choice: per mode, the lowest cutoff that keeps no judged cross-firm pair; report its recall
    choice = []
    for md in MODES:
        ok = [s for s in sweep if s["mode"] == md and s["judged_neg_kept"] == 0]
        choice.append(ok[0] if ok else {"mode": md, "cutoff": None})
    ev_firm = {e["event"]: e["firm_n"] for e in events}
    out = {"decay": NAME_DECAY, "n_fei_positive_names": int(len(pos)), "n_fei_positive_reports": int(pos.n_reports.sum()),
           "n_judged_pairs": int(len(jd)), "n_judged_negatives": int(jd.neg.sum()),
           "sweep": sweep, "reference_v4": ref, "lowest_cutoff_with_zero_judged_negatives": choice,
           "judged_negatives": jd[jd.neg][["recall_firm", "report_mfr", "old"] + list(MODES)].sort_values("max", ascending=False).round(3).to_dict("records"),
           "fei_positives_low_max_top40": pos.sort_values("max").head(40)[["recall_firm", "name", "n_reports", "old"] + list(MODES)].round(3).to_dict("records"),
           "fei_positives_by_report_mass_below_0.5_max": pos[pos["max"] < 0.5].sort_values("n_reports", ascending=False).head(40)[["recall_firm", "name", "n_reports", "old"] + list(MODES)].round(3).to_dict("records")}
    (OUT_DIR / "name_cutoff_calibration.json").write_text(json.dumps(out, indent=1, default=str))
    # raw material for offline re-scoring (new modes / cutoffs without reloading the index)
    pos.to_csv(OUT_DIR / "name_calibration_fei_positives.csv.gz", index=False)
    jd[["pair_id", "recall_firm", "report_mfr", "device_match", "neg", "old"] + list(MODES)].to_csv(OUT_DIR / "name_calibration_judged.csv", index=False)
    json.dump({"n_names": len(firm_matcher.names), "idf": firm_matcher.idf}, open(OUT_DIR / "firm_token_idf.json", "w"))
    pd.set_option("display.width", 220)
    print(pd.DataFrame(sweep).to_string(index=False))
    print("\nreference v4:", ref)
    print("\nlowest cutoff per mode with zero judged cross-firm pairs kept:")
    print(pd.DataFrame(choice).to_string(index=False))
    print("\njudged DIFFERENT_FIRM pairs:")
    print(jd[jd.neg][["recall_firm", "report_mfr", "old"] + list(MODES)].sort_values("max", ascending=False).round(3).to_string(index=False))
    print("\nFEI-anchored positives with the lowest 'max' score:")
    print(pos.sort_values("max").head(40)[["recall_firm", "name", "n_reports", "old"] + list(MODES)].round(3).to_string(index=False))
    print("\nFEI-anchored positives below 0.5 (max), largest report mass first:")
    print(pos[pos["max"] < 0.5].sort_values("n_reports", ascending=False).head(40)[["recall_firm", "name", "n_reports", "old"] + list(MODES)].round(3).to_string(index=False))
    sys.exit(0)

# ------------------------------------------------------------ 3a. per-event keys + unguarded pools
print("resolving per-event keys ...", flush=True)
fuzzy_cache = {}
for e in events:
    e["code_ids"] = [V["code"].ids[c] for c in e["codes"] if c in V["code"].ids]
    e["mfr_ids"], names = set(), set()
    for cid in e["code_ids"]:
        key = (e["firm_n"], cid)
        if key not in fuzzy_cache:
            _, ids = mfr_names_by_code.get(cid, ([], []))
            hits = firm_matcher.match(e["firm_n"], cid, ids, NAME_CUTOFF) if e["firm_n"] and ids else []
            fuzzy_cache[key] = ([h[0] for h in hits], [h[1] for h in hits])
        e["mfr_ids"].update(fuzzy_cache[key][0])
        names.update(fuzzy_cache[key][1])
    # full list, no cap: 03/07/08 rebuild the report-level firm guard from this column
    # (a 200-char cap here silently dropped name variants for 2,604 events - found 2026-09-06)
    e["firm_matches"] = ";".join(sorted(names))
    e["reg_ids"] = [V["reg"].ids[f] for f in e["feis"] if f in V["reg"].ids]
    e["cat_ids"], e["model_ids"] = set(), set()
    for tok in e["toks"]:
        e["cat_ids"] |= family_ids(tok, sorted_cat, V["cat"])
        e["model_ids"] |= family_ids(tok, sorted_model, V["model"])
    e["brand_ids"] = {b for cid in e["code_ids"] for name, b in brands_by_code.get(cid, ()) if name in e["desc"]}
    # v7: sibling product codes (same FDA review panel, not in the recall's own list) for the cross-code
    # catalog/model sub-tier; only codes that occur in the report index get an id
    e["sib_codes"] = sibling_codes(e["codes"], PANEL)
    e["sib_ids"] = [V["code"].ids[c] for c in e["sib_codes"] if c in V["code"].ids]
    e["udi_ids"] = [V["udi"].ids[g] for g in e["gtins"] if g in V["udi"].ids]
    e["gs1_ids"] = [V["gs1"].ids[g] for g in e["gs1"] if g in V["gs1"].ids]
    e["pma_ids"] = [V["pma"].ids[k] for k in e["ks"] if k in V["pma"].ids]
    e["lot_ids"] = [V["lot"].ids[t] for t in e["lots"] if t in V["lot"].ids]
    e["res"] = {}
    for w, wd in WINDOWS.items():
        lo, hi = e["init"] - wd, e["init"]
        c = lambda name, key: idx[name].count(key, lo, hi)
        e["res"][w] = {
            "T1_udi": sum(c("udi", u) for u in e["udi_ids"]),
            "T3_premarket": sum(c("pma", p) for p in e["pma_ids"]),
            "T4_gs1": sum(c("gs1_code", g * N_CODE + cid) for cid in e["code_ids"] for g in e["gs1_ids"]),   # v5: firm key
            "T4_fei": sum(c("reg_code", r * N_CODE + cid) for cid in e["code_ids"] for r in e["reg_ids"]),
            "T4_name": sum(c("mfr_code", m * N_CODE + cid) for cid in e["code_ids"] for m in e["mfr_ids"]),
            "T5_code": sum(c("code", cid) for cid in e["code_ids"]),
            "T1_token_raw": sum(c("lot_code_raw", l * N_CODE + cid) for cid in e["code_ids"] for l in e["lot_ids"]),
            "T2_catmodel_raw": sum(c("cat_code_raw", x * N_CODE + cid) for cid in e["code_ids"] for x in e["cat_ids"])
                               + sum(c("model_code_raw", x * N_CODE + cid) for cid in e["code_ids"] for x in e["model_ids"]),
            "T2_brand_raw": sum(c("brand_code_raw", b * N_CODE + cid) for cid in e["code_ids"] for b in e["brand_ids"]),
        }
# per-event resolved keys -> 03_pool_members.py materialises report-level pairs from these
# (exact values as they appear in the report index, so pairs are plain merges)
event_keys = {}
for e in events:
    event_keys[e["event"]] = {
        "init": e["init"], "class": e["class"], "year": e["year"], "firm": e["firm"],
        "codes": sorted(e["codes"]), "gtins": sorted(e["gtins"]), "ks": sorted(e["ks"]), "lots": sorted(e["lots"]),
        "brands": sorted(V["brand"].names[b] for b in e["brand_ids"]),
        "cats": sorted(V["cat"].names[i] for i in e["cat_ids"]), "models": sorted(V["model"].names[i] for i in e["model_ids"]),
        "feis": sorted(e["feis"]), "names": sorted(filter(None, e["firm_matches"].split(";"))), "gs1": sorted(e["gs1"]),
        "sib_codes": sorted(e["sib_codes"])}
OUT_DIR.mkdir(parents=True, exist_ok=True)
with gzip.open(OUT_DIR / f"event_keys{OUT_SUFFIX}.json.gz", "wt", encoding="utf-8") as fh:
    json.dump(event_keys, fh)
print(f"  event keys -> event_keys{OUT_SUFFIX}.json.gz", flush=True)
for n in ("lot_code_raw", "brand_code_raw", "model_code_raw", "cat_code_raw"):
    del idx[n]

# ------------------------------------------------------------ 3b. firm-guarded token pools
# composite key = ((token_id * N_CODE) + code) * N_FIRM + firm_id, built per (token field, firm field)
# v7: the same catalog/model tokens counted over the recall's SIBLING codes (same regulation, not its own codes)
# -> T4_xcat / T4_xmodel; the composite key is identical, only the code ids differ
GUARDED = [("T1_token", "lot", "lot_ids", "code_ids"), ("T2_cat", "cat", "cat_ids", "code_ids"),
           ("T2_model", "model", "model_ids", "code_ids"), ("T2_brand", "brand", "brand_ids", "code_ids"),
           ("T4_xcat", "cat", "cat_ids", "sib_ids"), ("T4_xmodel", "model", "model_ids", "sib_ids")]
for label_name, field, ev_attr, code_attr in GUARDED:
    for firm_field, n_firm, ev_firm in (("reg", N_REG, "reg_ids"), ("mfr", N_MFR, "mfr_ids")):
        print(f"  guarded pass {label_name} x {firm_field} ...", flush=True)
        tok_k, firm_k = K[field], K[firm_field]
        key = np.where((tok_k >= 0) & (firm_k >= 0), (tok_k * N_CODE + code_k) * n_firm + firm_k, -1)
        gi = SortedIndex(key, DAY)
        del key
        for e in events:
            for w, wd in WINDOWS.items():
                lo, hi = e["init"] - wd, e["init"]
                total = 0
                for cid in e[code_attr]:
                    for t in e[ev_attr]:
                        base = (t * N_CODE + cid) * n_firm
                        for fid in e[ev_firm]:
                            total += gi.count(base + fid, lo, hi)
                e["res"][w][f"{label_name}_{firm_field}"] = total
        del gi

# ------------------------------------------------------------ 4. assemble
rows = []
for e in events:
    out = {"res_event_number": e["event"], "class": e["class"], "year": e["year"],
           "firm": e["firm"], "codes": ";".join(sorted(e["codes"])),
           "n_gtins": len(e["gtins"]), "n_premarket_ids": len(e["ks"]), "n_lot_tokens": len(e["lots"]),
           "n_id_tokens": len(e["toks"]), "has_fei": int(bool(e["feis"])),
           "firm_matches": e["firm_matches"], "root_causes": e["root"]}
    for w in WINDOWS:
        r = e["res"][w]
        # guarded = report-level conjunction of token AND firm; max over firm keys avoids double counting
        t1t = max(r["T1_token_reg"], r["T1_token_mfr"])
        t3c = max(r["T2_cat_reg"], r["T2_cat_mfr"]) + max(r["T2_model_reg"], r["T2_model_mfr"])
        t3b = max(r["T2_brand_reg"], r["T2_brand_mfr"])
        t4x = max(r["T4_xcat_reg"], r["T4_xcat_mfr"]) + max(r["T4_xmodel_reg"], r["T4_xmodel_mfr"])   # v7 cross-code
        # v6 order: T1 exact product > T2 product family (catalog/model, brand) > T3 device line (premarket) > T4 firm
        best = ("T1" if (r["T1_udi"] or t1t) else "T2" if (t3c or t3b) else
                "T3" if r["T3_premarket"] else "T4" if (t4x or r["T4_fei"] or r["T4_gs1"] or r["T4_name"]) else
                "T5" if r["T5_code"] else "T0")
        out.update({f"{w}_T1_udi": r["T1_udi"], f"{w}_T1_token": t1t, f"{w}_T3_premarket": r["T3_premarket"],
                    f"{w}_T2_catmodel": t3c, f"{w}_T2_brand": t3b, f"{w}_T4_xcatmodel": t4x, f"{w}_T4_gs1": r["T4_gs1"],
                    f"{w}_T4_fei": r["T4_fei"], f"{w}_T4_name": r["T4_name"], f"{w}_T5_code": r["T5_code"],
                    f"{w}_T1_token_raw": r["T1_token_raw"], f"{w}_T2_catmodel_raw": r["T2_catmodel_raw"],
                    f"{w}_T2_brand_raw": r["T2_brand_raw"], f"{w}_best_tier": best})
    rows.append(out)

df = pd.DataFrame(rows)
OUT_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_DIR / f"identifier_coverage_events{OUT_SUFFIX}.csv", index=False)

# ------------------------------------------------------------ 5. summary
SUB = ["T1_udi", "T1_token", "T3_premarket", "T2_catmodel", "T2_brand", "T4_xcatmodel", "T4_fei", "T4_gs1", "T4_name", "T5_code"]
RAW = ["T1_token_raw", "T2_catmodel_raw", "T2_brand_raw"]


def share(frame, col):
    vc = frame[col].value_counts()
    return {k: {"n": int(v), "pct": round(100 * v / len(frame), 1)} for k, v in sorted(vc.items())}


def med(col):
    s = df.loc[df[col] > 0, col]
    return int(s.median()) if len(s) else None


summary = {"n_events": len(df), "name_cutoff": NAME_CUTOFF, "name_mode": NAME_MODE, "name_decay": NAME_DECAY,
           "name_matcher": "idf-weighted, position-decayed soft token overlap",
           "windows_days": WINDOWS, "version": "v7: v6 + T4 xcatmodel (firm-guarded catalog/model on sibling product codes, same FDA review panel)",
           "events_with_gtin_pct": round(100 * (df["n_gtins"] > 0).mean(), 1),
           "events_with_premarket_pct": round(100 * (df["n_premarket_ids"] > 0).mean(), 1),
           "events_with_lot_tokens_pct": round(100 * (df["n_lot_tokens"] > 0).mean(), 1),
           "events_with_fei_pct": round(100 * df["has_fei"].mean(), 1)}
for w in WINDOWS:
    b = f"{w}_best_tier"
    summary[w] = {
        "best_tier_all": share(df, b),
        "best_tier_by_class": {c: share(g, b) for c, g in df.groupby("class")},
        "best_tier_by_year": {y: share(g, b) for y, g in df.groupby("year")},
        "reachable_T1_pct": round(100 * df[b].isin(["T1"]).mean(), 1),
        "reachable_T1_T2_pct": round(100 * df[b].isin(["T1", "T2"]).mean(), 1),
        "reachable_T1_T3_pct": round(100 * df[b].isin(["T1", "T2", "T3"]).mean(), 1),
        "reachable_T1_T4_pct": round(100 * df[b].isin(["T1", "T2", "T3", "T4"]).mean(), 1),
        "T0_none_pct": round(100 * (df[b] == "T0").mean(), 1),
        "subtier_fires_pct": {s: round(100 * float((df[f"{w}_{s}"] > 0).mean()), 1) for s in SUB + RAW},
        "median_pool": {s: med(f"{w}_{s}") for s in SUB + RAW},
    }
rc = []
for cause, g in df.assign(rc=df["root_causes"].str.split(";").str[0]).groupby("rc"):
    if len(g) >= 100:
        rc.append({"root_cause": cause, "n": len(g),
                   "T1_T2_pct": round(100 * g["36m_best_tier"].isin(["T1", "T2"]).mean(), 1),
                   "T1_T4_pct": round(100 * g["36m_best_tier"].isin(["T1", "T2", "T3", "T4"]).mean(), 1),
                   "T0_pct": round(100 * (g["36m_best_tier"] == "T0").mean(), 1)})
summary["by_root_cause_36m"] = sorted(rc, key=lambda r: -r["n"])
(OUT_DIR / f"identifier_coverage_summary{OUT_SUFFIX}.json").write_text(json.dumps(summary, indent=1))

print("\n=== best tier, 36-month window, recall events 2013+ (v6) ===")
for k, v in summary["36m"]["best_tier_all"].items():
    print(f"  {k}: {v['n']:,} ({v['pct']}%)")
print("fires%:", summary["36m"]["subtier_fires_pct"])
print("median:", summary["36m"]["median_pool"])
print(f"-> {OUT_DIR}")
