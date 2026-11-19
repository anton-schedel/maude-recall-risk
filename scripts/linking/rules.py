"""Shared linking rules (v6 tiers; normalisers, tokenizers, recall-event loader, firm matcher, recall-id parser).

Single source of the matching definitions: 03, 05, 06-12 import them; 02 still carries an inline
copy of the normalisers/tokenizers (historical, identical) and imports the firm matcher from here.
Contents: tier map (SUBTIERS, SUB2TIER, TIER_ORDER), normalisers and tokenizers, recall-event
loader (load_recalls, build_event), pair_subtiers/best_tier, IdfFirmMatcher, prior_recalls /
first_recall_events, parse_recall_ids (Z / RES / 806 correction numbers), load_env.
"""
import io
import json
import math
import pathlib
import re
import zipfile
from collections import Counter, defaultdict
from datetime import date

from rapidfuzz import fuzz, process

ROOT = pathlib.Path(__file__).resolve().parents[2]
FREEZE = ROOT / "data" / "freeze" / "2026-08-31"
LINK = ROOT / "data" / "linking"
SEM = LINK / "semantic"
IDX = LINK / "report_index"

NON_ALNUM = re.compile(r"[^A-Z0-9]")
LEGAL = re.compile(r"\b(INC|INCORPORATED|LLC|LTD|LIMITED|CORP|CORPORATION|CO|COMPANY|GMBH|AG|SA|BV|PLC|LP|SRL|SPA|PTY|KK|NV|DIV|DIVISION|OF)\b\.?")
SPLIT = re.compile(r"[\s,;:/\\|()\[\]{}<>\"']+")
GTIN14 = re.compile(r"(?<!\d)(\d{14})(?!\d)")
PMA_SUPP = re.compile(r"^(P\d{6})S\d+$")
WS = re.compile(r"\s+")
MIN_PREFIX, PREFIX_RATIO, GS1_LEN, MAX_TOKEN_LEN = 5, 0.6, 9, 20
# v5 (2026-09-06): gs1 moved T3 -> T4 (LLM judge: 0% exact product, it is a firm key)
# v6 (2026-09-14): premarket and catalog/model+brand swapped. On 30k / 7k judged pairs (two models) the
# firm-guarded catalog/model + brand match identifies the device better than the premarket number
# (device precision 98.7 vs 86.6%, same product 71 vs 50%, cross-firm 0 vs 3.1%, same problem 26 vs 16%):
# a K/PMA number clears a device LINE spanning many catalog numbers and drifts over the device's life.
#   T1 exact product (udi, token) > T2 product family (catmodel, brand) > T3 device line (premarket) > T4 firm
# v7 (2026-09-21): sub-tier `xcatmodel` in T4 = firm-guarded catalog/model match where the report's product code is
# NOT in the recall's code list but belongs to the same FDA REVIEW PANEL (medical specialty) as one of them, a
# "sibling code": OYC / OZO / OZP (insulin pumps, panel CH), FRN / MEA (Alaris pump and PCA module, panel HO).
# Data: of 19,007 manufacturer-labelled true pairs inside the window, 18.4% were blocked only by the product-code
# guard; 3,483 of those 3,501 pairs are catalog/model matches (brand-only: 18 -> brand stays code-guarded), and
# 97.8% of them share the review panel (echo-labelled cross-code pairs: 99.9%). The 21 CFR regulation number is NOT
# usable as the criterion: Class III / PMA codes carry none, and where both sides have one, true pairs share it only
# 6% of the time (PCU vs KNS: both GU, different regulations). Ranked in T4 above fei/gs1/name until the judge has
# measured its device precision (may be promoted like T2/T3 in v6).
SUBTIERS = ["udi", "token", "catmodel", "brand", "premarket", "xcatmodel", "fei", "gs1", "name", "code"]
SUB2TIER = {"udi": "T1", "token": "T1", "catmodel": "T2", "brand": "T2", "premarket": "T3",
            "xcatmodel": "T4", "fei": "T4", "gs1": "T4", "name": "T4", "code": "T5"}
TIER_ORDER = ["T1", "T2", "T3", "T4", "T5", "T0"]
# Windows. FORWARD (report -> recall initiated after receipt; candidate pairs): 36 months, the early-warning horizon.
# BACK (earlier recalls of the device at receipt: exposure, known-recall lists, "first recall" definition): 60 months,
# decided 2026-09-21 on the 1.82 M reports that name an earlier recall: 36 months after initiation contains 47.7% of
# them, initiation->termination 40.7% (52% of recalls have no termination date), max(termination, 36 m) 72.1%,
# 60 months 96.4%; median arrival 38 months after initiation, p90 54. Echo attributed by the reader to UNMARKED
# reports shows no decay with the age of the earlier recall (4-8% at every age up to 60+ months).
FORWARD_WINDOW = 1095
BACK_WINDOW = 1826


def load_classification():
    """product code -> FDA review panel (medical specialty; openFDA device/classification, fetched 2026-09-21 into
    data/linking/product_code_classification.csv). Codes without a panel map to ''."""
    import csv
    p = LINK / "product_code_classification.csv"
    if not p.exists():
        return {}
    with open(p, newline="", encoding="utf-8") as fh:
        return {r["product_code"]: r.get("review_panel", "") for r in csv.DictReader(fh)}


def sibling_codes(codes, panel=None):
    """Product codes in the same FDA review panel as one of `codes`, excluding `codes` themselves (v7 xcatmodel)."""
    panel = load_classification() if panel is None else panel
    pans = {panel.get(c, "") for c in codes} - {""}
    if not pans:
        return set()
    return {c for c, p in panel.items() if p in pans} - set(codes)
# Calibrated 2026-09-06 (CALIBRATE=1 on script 02; data/linking/name_cutoff_calibration.json):
# mode "max", position decay 0.5. Highest-scoring judged cross-firm pair = 0.279 (BAXTER HEALTHCARE
# vs GE HEALTHCARE); the band 0.28-0.45 holds no judged positive and <0.1% of FEI-anchored report
# mass, so the cutoff sits in the middle of that empty band. At 0.40: 0 of 63 judged cross-firm
# pairs kept, 92.8% of judged same-firm pairs kept (v4 token_set_ratio>=85: 6 kept / 83.1%),
# 64.3% of FEI-anchored name variants matched (v4: 47.6%), 92.3% of their report mass (v4: 93.8%).
NAME_CUTOFF_DEFAULT = 0.40
NAME_MODE_DEFAULT = "max"
NAME_DECAY_DEFAULT = 0.5


class IdfFirmMatcher:
    """Firm-name matching WITHOUT a stop-word list.

    Every token is weighted by its inverse document frequency over the manufacturer-name
    vocabulary of the report index, so words that appear in thousands of firm names
    (HEALTHCARE, MEDICAL, SYSTEMS, INTERNATIONAL ...) carry almost no weight and the
    distinctive part (BAXTER, CAREFUSION, 303) carries nearly all of it. Tokens pair
    fuzzily (rapidfuzz ratio >= TOKEN_FUZZ) so typos still match (BONSTON ~ BOSTON).

    score(A, B) = min( paired idf mass of A / idf mass of A , paired idf mass of B / idf mass of B )
                = idf mass shared / idf mass of the heavier name, in [0, 1].
    GE HEALTHCARE vs BAXTER HEALTHCARE ~ 0.15 (only the generic word pairs);
    BONSTON SCIENTIFIC vs BOSTON SCIENTIFIC ~ 1.0. The cutoff is chosen from data
    (judged pairs + FEI-anchored names), not by hand.
    """
    TOKEN_FUZZ = 80
    MODES = ("min", "max", "jaccard", "top")   # aggregation of the paired idf mass; chosen by calibration

    def __init__(self, names, mode="max", decay=0.5):
        self.names = list(names)
        self.toks = [n.split() for n in self.names]
        n = len(self.names)
        df = Counter(t for ts in self.toks for t in set(ts))
        # plain idf = log(N/df): a token in every name weighs ~0, a unique token weighs log N
        self.idf = {t: math.log((n + 1) / (d + 1)) for t, d in df.items()}
        self.default_idf = math.log(n + 1)
        self.mode = mode
        # position decay: token i of a name weighs idf * decay**i. Firm identity leads a name
        # (BAXTER HEALTHCARE, CAREFUSION 303, PHILIPS NORTH AMERICA); division / site / legal
        # tokens trail it. Rarity alone cannot tell "303" or "NORTH AMERICA" (harmless if
        # unshared) from "BAXTER" or "GE" (fatal if unshared) - position can. Calibration
        # 2026-09-06: decay 1.0 (none) max-neg 0.52 / judged-pos recall 85.8%; decay 0.5:
        # max-neg 0.28 / 92.8%, FEI-anchored name recall 47.6% (v4) -> 64.9%.
        self.decay = decay
        self._code_cache = {}

    def w(self, t):
        return self.idf.get(t, self.default_idf)

    def masses(self, a_toks, b_toks):
        """-> (paired mass on A's weights, paired mass on B's weights, mass of A, mass of B,
        idf of the most distinctive paired token); tokens pair fuzzily, each at most once."""
        d = self.decay
        used, sa, sb, top = set(), 0.0, 0.0, 0.0
        for i, a in enumerate(a_toks):
            best, bi = 0, None
            for j, b in enumerate(b_toks):
                if j in used:
                    continue
                r = 100 if a == b else fuzz.ratio(a, b)
                if r >= self.TOKEN_FUZZ and r > best:
                    best, bi = r, j
            if bi is not None:
                used.add(bi)
                # a fuzzily paired token counts with the LOWER idf of the two: a rare typo of a
                # generic word (MEDICA ~ MEDICAL) must not be credited as a distinctive match
                wt = min(self.w(a), self.w(b_toks[bi]))
                sa += wt * d ** i
                sb += wt * d ** bi
                top = max(top, wt)
        ma = sum(self.w(t) * d ** i for i, t in enumerate(a_toks))
        mb = sum(self.w(t) * d ** i for i, t in enumerate(b_toks))
        return sa, sb, ma, mb, top

    def score(self, a_toks, b_toks, mode=None):
        if not a_toks or not b_toks:
            return 0.0
        sa, sb, ma, mb, top = self.masses(a_toks, b_toks)
        if ma <= 0 or mb <= 0:
            return 0.0
        mode = mode or self.mode
        ca, cb = sa / ma, sb / mb   # how much of A / of B is explained by shared tokens
        if mode == "min":        # both names must be mostly explained
            return min(ca, cb)
        if mode == "max":        # one name contained in the other (parent prefix, site suffix)
            return min(1.0, max(ca, cb))
        if mode == "top":        # rarity of the most distinctive shared token (0 = in every name, 1 = unique)
            return top / self.default_idf
        return (sa + sb) / 2 / (ma + mb - (sa + sb) / 2)   # weighted Jaccard

    def score_names(self, a, b, mode=None):
        return self.score(a.split(), b.split(), mode)

    def _code_tokens(self, key, cand_ids):
        if key not in self._code_cache:
            post = defaultdict(set)
            for i in cand_ids:
                for t in set(self.toks[i]):
                    post[t].add(i)
            self._code_cache[key] = (list(post), post)
        return self._code_cache[key]

    def match(self, firm_n, key, cand_ids, cutoff):
        """-> [(name_id, name, score)] for candidate names (ids into self.names) scoring >= cutoff.
        key = cache key for the candidate set (e.g. the product-code id)."""
        a_toks = firm_n.split()
        if not a_toks or not cand_ids:
            return []
        tok_list, post = self._code_tokens(key, cand_ids)
        cands = set()
        for a in a_toks:
            for t, _, _ in process.extract(a, tok_list, scorer=fuzz.ratio, score_cutoff=self.TOKEN_FUZZ, limit=None):
                cands |= post[t]
        out = []
        for i in cands:
            s = self.score(a_toks, self.toks[i])
            if s >= cutoff:
                out.append((i, self.names[i], round(s, 3)))
        return sorted(out, key=lambda x: -x[2])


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
    s = str(s or "").replace("-", "")[:8]
    try: return date(int(s[:4]), int(s[4:6]), int(s[6:8])).toordinal() if len(s) == 8 else None
    except ValueError: return None


def lcp_ok(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n >= MIN_PREFIX and n >= PREFIX_RATIO * max(len(a), len(b))


def load_recalls():
    """-> (by_event: res_event_number -> [product rows], res2ev: product_res_number -> res_event_number)"""
    with zipfile.ZipFile(FREEZE / "raw_bulk" / "device-recall.json.zip") as zf:
        with zf.open(zf.namelist()[0]) as fh:
            recalls = json.load(io.TextIOWrapper(fh, encoding="utf-8"))["results"]
    by_event, res2ev = defaultdict(list), {}
    for r in recalls:
        by_event[r.get("res_event_number")].append(r)
        res2ev[r.get("product_res_number")] = r.get("res_event_number")
    return by_event, res2ev


def build_event(rs, firm_matches=""):
    """Recall-event matching profile (same fields as 03_pool_members.py)."""
    init = to_ord(min((r.get("event_date_initiated") or "9") for r in rs))
    text = " ".join((r.get("code_info") or "") + " " + (r.get("product_description") or "") for r in rs)
    gt = set(GTIN14.findall(text))
    return {"init": init, "firm": rs[0].get("recalling_firm", ""), "firm_n": norm_firm(rs[0].get("recalling_firm")),
            "desc": norm_text(text), "codes": {norm_id(r.get("product_code")) for r in rs} - {""},
            "ks": {norm_pma(k) for r in rs for k in (r.get("k_numbers") or []) + (r.get("pma_numbers") or [])} - {""},
            "gtins": gt, "gs1": {g[:GS1_LEN] for g in gt}, "toks": id_tokens(text), "lots": lot_tokens(text),
            "fei": re.sub(r"\D", "", rs[0].get("firm_fei_number") or ""),
            "names": set(filter(None, (firm_matches or "").split(";"))),
            "reason": max((r.get("reason_for_recall") or "" for r in rs), key=len),
            "product_description": max((r.get("product_description") or "" for r in rs), key=len),
            "code_info": " | ".join(sorted({(r.get("code_info") or "")[:300] for r in rs}))[:600],
            "sib_codes": sibling_codes({norm_id(r.get("product_code")) for r in rs} - {""}, _PANEL)}


_PANEL = load_classification()


def pair_subtiers(e, r):
    """All sub-tiers a single report row (index columns) satisfies for event e (no window check)."""
    out = set()
    code = r.get("product_code", "")
    firm = bool((e["fei"] and r.get("reg_no") == e["fei"]) or (norm_firm(r.get("mfr")) in e["names"]))
    if r.get("udi") and r["udi"] in e["gtins"]: out.add("udi")
    if r.get("pma_pmn") and norm_pma(r["pma_pmn"]) in e["ks"]: out.add("premarket")
    if code and firm and code not in e["codes"] and code in e.get("sib_codes", ()):   # v7: sibling code, same firm
        for val in (r.get("catalog", ""), r.get("model", "")):
            if val and any(lcp_ok(t, val) for t in e["toks"]): out.add("xcatmodel")
    if code and code in e["codes"]:
        out.add("code")
        if firm and r.get("lot") and r["lot"] in e["lots"]: out.add("token")
        if len(r.get("udi", "")) == 14 and r["udi"][:GS1_LEN] in e["gs1"]: out.add("gs1")
        if e["fei"] and r.get("reg_no") == e["fei"]: out.add("fei")
        if norm_firm(r.get("mfr")) in e["names"]: out.add("name")
        if firm and len(r.get("brand", "")) >= 5 and r["brand"] in e["desc"]: out.add("brand")
        if firm:
            for val in (r.get("catalog", ""), r.get("model", "")):
                if val and any(lcp_ok(t, val) for t in e["toks"]): out.add("catmodel")
    return out


def prior_recalls(keys, window=BACK_WINDOW):
    """Earlier recalls of the same firm (FEI or matched name) AND product code within `window`
    days before initiation (default BACK_WINDOW = 60 months, v7). keys = event_keys.json.gz content.
    -> DataFrame [ev, init, ev_p, init_p] (one row per (event, prior) pair)"""
    import pandas as pd
    fc = pd.DataFrame([(ev, c, f) for ev, e in keys.items() for c in e["codes"] for f in (set(e["feis"]) | set(e["names"]))],
                      columns=["ev", "code", "firm"])
    fc["init"] = fc.ev.map(lambda e: keys[e]["init"])
    pr = fc.merge(fc, on=["code", "firm"], suffixes=("", "_p"))
    pr = pr[(pr.ev_p != pr.ev) & (pr.init_p < pr.init) & (pr.init_p >= pr.init - window)]
    return pr[["ev", "init", "ev_p", "init_p"]].drop_duplicates()


def first_recall_events(keys, window=BACK_WINDOW):
    """Events with NO earlier recall of the same firm and product code within `window` days (default 60 months, v7)
    before initiation - the clean early-warning benchmark (no echo). -> set of res_event_numbers"""
    return set(keys) - set(prior_recalls(keys, window).ev)


# ---------------------------------------------------------------- recall ids in report fields (echo design E1)
# Form 3500A block H9 holds either an FDA recall number (Z-1768-2019; several may be joined "Z-1749/1816-2011",
# "Z-2718-2020, Z-2822-2020"; 2-digit years occur: Z-2112-10), an FDA recall EVENT number ("RES 88058"), or the firm's
# 21 CFR 806 correction/removal report number: registration number, report date, 3-digit sequence, C/R
# ("2032227-060322-002-C", "2954323-11/22/25-001-C", "1627487/09/12/2017/001-C", "3004753838-02/29/16-001C").
_Z_FULL = re.compile(r"\bZ\s*-?\s*(\d{4})((?:\s*/\s*\d{4})*)\s*-\s*(\d{4}|\d{2})\b", re.I)
_RES = re.compile(r"\bRES\s*-?\s*#?\s*(\d{4,7})\b", re.I)
_F806 = re.compile(r"(?<!\d)(\d{7,10})\s*[-/]\s*(\d{8}|\d{6}|\d{1,2}[/-]\d{1,2}[/-](?:\d{4}|\d{2})|\d{1,2}[/-]\d{1,2}[/-]?\d{2})\s*[-/]\s*(\d{3})\s*-?\s*([CR])?\b", re.I)


def _f806_date(s):
    """'060322' | '07262012' | '11/22/25' | '09/12/2017' | '07-23-2024' -> ordinal day or None (MM DD YY[YY])"""
    digits = re.findall(r"\d+", s)
    if len(digits) == 1 and len(digits[0]) in (6, 8):
        mm, dd, yy = digits[0][:2], digits[0][2:4], digits[0][4:]
    elif len(digits) == 3:
        mm, dd, yy = digits
    else:
        return None
    try:
        y = int(yy) + (2000 if len(yy) == 2 else 0)
        return date(y, int(mm), int(dd)).toordinal()
    except ValueError:
        return None


def parse_recall_ids(text):
    """-> {'z': ['Z-1749-2011', 'Z-1816-2011', ...], 'res': ['88058', ...], 'f806': [(reg_no, day_ordinal|None, seq, type)]}
    Normalised so that 'z' values equal openFDA product_res_number and 'res' values equal res_event_number."""
    out = {"z": [], "res": [], "f806": []}
    if not text:
        return out
    for m in _Z_FULL.finditer(text):
        nums = [m.group(1)] + re.findall(r"\d{4}", m.group(2))
        yr = m.group(3)
        yr = ("20" + yr) if len(yr) == 2 else yr
        for n in nums:
            z = f"Z-{n}-{yr}"
            if z not in out["z"]:
                out["z"].append(z)
    for m in _RES.finditer(text):
        if m.group(1) not in out["res"]:
            out["res"].append(m.group(1))
    for m in _F806.finditer(text):
        out["f806"].append((m.group(1), _f806_date(m.group(2)), m.group(3), (m.group(4) or "").upper()))
    return out


def load_env(path=None):
    """Read KEY=VALUE lines of the project .env into os.environ (no dotenv dependency)."""
    import os
    p = pathlib.Path(path) if path else ROOT / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def best_tier(subs):
    tiers = [SUB2TIER[s] for s in subs]
    return next((t for t in TIER_ORDER if t in tiers), "T0")
