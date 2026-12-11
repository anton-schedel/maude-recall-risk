#!/usr/bin/env python3
"""Gold standard G1: draw 100 report-recall pairs of the core_t1t3 run for blind human annotation.

Design (methodology D5, handoff 2026-10-14 §3, option B agreed 2026-10-14): stratified random sample with
known inclusion probabilities, drawn only from pairs that BOTH models have judged, so every annotator
configuration (C1-C5) can be scored and population rates reweighted (stratified PPI). Strata are disjoint,
assigned in this order:

  old_attr     either model attributes the report (Q3 known_recall) to a listed earlier recall initiated
               36-60 months before receipt (does the judge over-attribute old recalls?)            n = 10
  both_same    Qwen SAME_PROBLEM and Gemma SAME_PROBLEM (the strict positives)                     n = 28
  split_same   exactly one model SAME_PROBLEM                                                       n = 18
  qrel_gunrel  Qwen RELATED_PROBLEM, Gemma UNRELATED (the one big disagreement cell)                n = 14
  rest         everything else (both negative, both RELATED, UNCLEAR, ...)                          n = 30

Each verdict stratum is split by tier (T1/T2/T3, equal allocation) -> sampling cells; within a cell pairs are
drawn uniformly at random. The frame is the TWIN-EXPANDED pair list (a verdict of a representative applies to
every pair with the same rendered evidence), so bulk-filed reports carry their population weight. At most one
pair per recall event and per report. Weight of a drawn pair = N_cell / n_cell.

Annotators see exactly the text the models saw (rendering copied from 08 pair_block, render v1.0) under a
neutral id G001-G100, in one shuffled order, and the codebook (the four questions with the frozen label
definitions, asserted verbatim against 08). They never see verdicts, tier or stratum.

G2 (--set g2, author 2026-10-29: "G1 is hard to read; start with an easier sample"): the same design at half size
(old_attr 5, both_same 14, split_same 9, qrel_gunrel 7, rest 15), drawn from the final frame (all pairs judged by both
models) restricted to READABLE pairs: recall reason 40-700 characters and not cut off (ends with . ! ? or a closing
bracket / quote), narrative 80-1,200 characters, at most 3 earlier recalls listed. No recall event or report of G1 is
reused. Weights refer to the readable frame; g2_cells.csv also records the full cell size, so the readable share of
each cell is known (G2 estimates speak for readable pairs; G1 stays the representative sample). Ids H001-H050; the
earlier-recall cards are shown at full text size. Annotator-facing texts and the package goldset_for_annotators.zip carry
no set name. Never overwrites an existing set (delete its key file to redraw); --rebuild-booklet redoes the draw,
asserts it equals the key and rewrites only the booklet, the codebook and the zip.

Outputs (data/gold/<set>/, prefix <set>_):
  g1_pairs.html         booklet for annotators (codebook + 100 pairs) with one answer drop-down per question; "Save"
                        downloads the booklet with the answers built in, which is the file annotators send back
                        (read by 15_gold_collect_answers.py). The Excel answer sheet of the first G1 / G2 packages
                        was dropped 2026-11-06 (supervisor: answer directly in the HTML).
  g1_key.csv            PRIVATE: gid -> pair_id, rep_id, cell, weight, both models' verdicts, metadata
  g1_cells.csv          N and n per sampling cell, frame snapshot (verdict counts at draw time)
"""
import argparse
import gzip
import html
import json
import random
import re
import sys
from datetime import date

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from rules import LINK, ROOT, build_event, load_recalls  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="g1", choices=["g1", "g2"])
ap.add_argument("--rebuild-booklet", action="store_true",
                help="set already drawn: redo the draw, assert it equals the key, rewrite only the booklet and the zip")
ARGS = ap.parse_args()
SET, REBUILD = ARGS.set, ARGS.rebuild_booklet
CONF = {"g1": {"seed": 20261014, "prefix": "G", "alloc": {"old_attr": 10, "both_same": 28, "split_same": 18, "qrel_gunrel": 14, "rest": 30}},
        "g2": {"seed": 20261029, "prefix": "H", "alloc": {"old_attr": 5, "both_same": 14, "split_same": 9, "qrel_gunrel": 7, "rest": 15}}}[SET]
SEED, PREFIX, ALLOC = CONF["seed"], CONF["prefix"], CONF["alloc"]
N_PAIRS = sum(ALLOC.values())
CAND = LINK / "candidates"
OUT = ROOT / "data" / "gold" / SET
if (OUT / f"{SET}_key.csv").exists() and not REBUILD:
    sys.exit(f"{OUT / f'{SET}_key.csv'} exists: this set is drawn (and may be annotated); delete the key to redraw, "
             "or pass --rebuild-booklet to rewrite only the annotator booklet")
if REBUILD and not (OUT / f"{SET}_key.csv").exists():
    sys.exit(f"--rebuild-booklet needs the drawn key {OUT / f'{SET}_key.csv'}")
MODELS = {"qwen": "qwen3_8_flash_next_awq_int4", "gemma": "gemma_4_31b_it"}
TIERS = ["T1", "T2", "T3"]
OLD_MIN, OLD_MAX = 36 * 30.44, 60 * 30.44   # days between earlier recall initiation and report receipt

# ---------------------------------------------------------------- frame: pairs judged by both models
def load_results(tag):
    rows = []
    with open(CAND / f"judge_results_core_t1t3__{tag}__compact.jsonl") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:   # last line may be cut by a copy during the run
                pass
    d = pd.DataFrame(rows).drop_duplicates("pair_id", keep="last")
    return d[["pair_id", "device_match", "problem_match", "known_recall", "recall_response"]]


q, g = load_results(MODELS["qwen"]), load_results(MODELS["gemma"])
V = q.merge(g, on="pair_id", suffixes=("_qwen", "_gemma")).rename(columns={"pair_id": "rep_id"})
S = pd.read_csv(CAND / "judge_sample_core_t1t3.csv.gz", dtype=str, keep_default_na=False)
DUPS = pd.read_parquet(CAND / "judge_dups_core_t1t3.parquet")
F = DUPS.merge(V, on="rep_id").merge(S, on="pair_id")   # twin-expanded frame, every row a real pair
print(f"verdicts qwen {len(q):,}, gemma {len(g):,}, both {len(V):,} distinct prompts -> frame {len(F):,} pairs "
      f"of {len(DUPS):,} ({len(F) / len(DUPS):.1%})", flush=True)

with gzip.open(LINK / "event_keys.json.gz", "rt", encoding="utf-8") as fh:
    KEYS = json.load(fh)
INIT = {e: k.get("init") for e, k in KEYS.items()}


def old_attr(r):
    day = int(r.day)
    for ev in {r.known_recall_qwen, r.known_recall_gemma} - {"NONE", "UNCLEAR", ""}:
        i = INIT.get(ev)
        if i is not None and OLD_MIN <= day - i <= OLD_MAX:
            return True
    return False


attr = F[(~F.known_recall_qwen.isin(["NONE", "UNCLEAR"])) | (~F.known_recall_gemma.isin(["NONE", "UNCLEAR"]))]
old_ids = set(attr.pair_id[attr.apply(old_attr, axis=1)])
sq, sg = F.problem_match_qwen == "SAME_PROBLEM", F.problem_match_gemma == "SAME_PROBLEM"
F["stratum"] = "rest"
F.loc[(F.problem_match_qwen == "RELATED_PROBLEM") & (F.problem_match_gemma == "UNRELATED"), "stratum"] = "qrel_gunrel"
F.loc[sq ^ sg, "stratum"] = "split_same"
F.loc[sq & sg, "stratum"] = "both_same"
F.loc[F.pair_id.isin(old_ids), "stratum"] = "old_attr"
F["cell"] = F.stratum + "|" + F.tier
F["n_known"] = F.known_recalls.map(lambda s: len([k for k in s.split(";") if k]))
F["history"] = pd.cut(F.n_known, [-1, 0, 15, 10**6], labels=["none", "1-15", ">15"]).astype(str)
N_FULL = F.cell.value_counts()

if SET == "g2":
    # readability filter, on the same text the models saw (render v1.0 cuts)
    by_event_r, _ = load_recalls()
    reason = {ev: build_event(by_event_r[ev])["reason"][:2500].strip() for ev in F.res_event_number.unique() if ev in by_event_r}
    nlen = {}
    for c in pd.read_csv(CAND / "narratives_core_t1t3.csv.gz", dtype=str, keep_default_na=False,
                         usecols=["mdr_report_key", "narrative"], chunksize=500_000):
        c = c[c.mdr_report_key.isin(set(F.mdr_report_key))]
        nlen.update(zip(c.mdr_report_key, c.narrative.str.replace(r"\(B\)\(\d\)", " ", regex=True).str.strip().str.len()))
    rs = F.res_event_number.map(reason).fillna("")
    ok_reason = rs.str.len().between(40, 700) & rs.str.contains(r"""[.!?)"']$""", regex=True)
    ok_narr = F.mdr_report_key.map(nlen).fillna(0).between(80, 1200)
    ok_known = F.n_known <= 3
    G1K = pd.read_csv(ROOT / "data" / "gold" / "g1" / "g1_key.csv", dtype=str, keep_default_na=False)
    not_g1 = ~F.res_event_number.isin(set(G1K.res_event_number)) & ~F.mdr_report_key.isin(set(G1K.mdr_report_key))
    print(f"readable: reason {ok_reason.mean():.1%}, narrative {ok_narr.mean():.1%}, <= 3 earlier recalls {ok_known.mean():.1%}; "
          f"all three {(ok_reason & ok_narr & ok_known).mean():.1%} of {len(F):,} frame pairs; not in G1 {not_g1.mean():.2%}", flush=True)
    F = F[ok_reason & ok_narr & ok_known & not_g1].copy()

# ---------------------------------------------------------------- draw
rng = random.Random(SEED)
alloc = {}
for s, n in ALLOC.items():
    base, extra = divmod(n, len(TIERS))
    for i, t in enumerate(TIERS):
        alloc[f"{s}|{t}"] = base + (1 if i < extra else 0)
picked, used_ev, used_rep, cells = [], set(), set(), []
for cell, n in alloc.items():
    pool = F[F.cell == cell]
    order = list(range(len(pool)))
    rng.shuffle(order)
    got = []
    for i in order:
        r = pool.iloc[i]
        if r.res_event_number in used_ev or r.mdr_report_key in used_rep:
            continue
        got.append(r)
        used_ev.add(r.res_event_number); used_rep.add(r.mdr_report_key)
        if len(got) == n:
            break
    assert len(got) == n, f"cell {cell}: only {len(got)} of {n} drawable"
    picked += got
    cells.append({"cell": cell, "N_frame": len(pool), "N_full": int(N_FULL.get(cell, 0)), "n": n, "weight": len(pool) / n})
P = pd.DataFrame(picked).reset_index(drop=True)
CELLS = pd.DataFrame(cells)
P["weight"] = P.cell.map(dict(zip(CELLS.cell, CELLS.weight)))
order = list(range(len(P)))
rng.shuffle(order)
P = P.iloc[order].reset_index(drop=True)
P["gid"] = [f"{PREFIX}{i + 1:03d}" for i in range(len(P))]
if REBUILD:   # the draw is deterministic (seed, frozen verdict files): it must reproduce the key exactly
    K = pd.read_csv(OUT / f"{SET}_key.csv", dtype=str, keep_default_na=False)
    assert list(K.gid) == list(P.gid) and list(K.pair_id) == list(P.pair_id), "redraw differs from the key: booklet not rebuilt"
    print(f"redraw matches {SET}_key.csv ({len(K)} pairs)", flush=True)

# ---------------------------------------------------------------- render (copy of 08 pair_block, render v1.0)
keys = set(P.mdr_report_key)
NARR = pd.concat(c[c.mdr_report_key.isin(keys)] for c in pd.read_csv(
    CAND / "narratives_core_t1t3.csv.gz", dtype=str, keep_default_na=False,
    usecols=["mdr_report_key", "event_type", "narrative"], chunksize=500_000)).drop_duplicates("mdr_report_key")
NARR["narrative"] = NARR.narrative.str.replace(r"\(B\)\(\d\)", " ", regex=True).str.slice(0, 6000)
NARR = NARR.set_index("mdr_report_key")
ROWS = pd.concat(c[c.mdr_report_key.isin(keys)] for c in pd.read_csv(
    CAND / "index_rows_core_t1t3.csv.gz", dtype=str, keep_default_na=False,
    usecols=["mdr_report_key", "date_received", "product_code", "pma_pmn", "udi", "mfr", "brand", "model", "catalog", "lot"],
    chunksize=500_000)).drop_duplicates("mdr_report_key").set_index("mdr_report_key")
by_event, _ = load_recalls()
KNOWN_FULL_MAX = 15


def known_entry(ev, short=False):
    rs = by_event.get(ev, [])
    r = max(rs, key=lambda x: len(x.get("reason_for_recall") or "")) if rs else {}
    return {"id": ev, "init": r.get("event_date_initiated", ""), "firm": r.get("recalling_firm", ""), "short": short,
            "product": (r.get("product_description") or "")[:120 if short else 200],
            "reason": "" if short else (r.get("reason_for_recall") or "")[:400]}


def pair_fields(r):
    """Everything the models saw for one pair, as fields (same cuts as 08 render v1.0)."""
    e = build_event(by_event[r.res_event_number])
    row = ROWS.loc[r.mdr_report_key] if r.mdr_report_key in ROWS.index else None
    n = NARR.loc[r.mdr_report_key] if r.mdr_report_key in NARR.index else None
    gf = (lambda c: row[c] if row is not None and c in row.index else "")
    known = [k for k in (r.known_recalls or "").split(";") if k]
    return {"recall_firm": e["firm"], "recall_codes": ";".join(sorted(e["codes"])),
            "recall_product": e["product_description"][:600], "recall_code_info": e["code_info"][:400],
            "recall_reason": e["reason"][:2500],
            **{f"report_{c}": gf(c) for c in ("date_received", "mfr", "brand", "model", "catalog", "lot", "udi", "pma_pmn", "product_code")},
            "report_event_type": n["event_type"] if n is not None else "",
            "report_narrative": n["narrative"] if n is not None else "",
            "known": [known_entry(k, short=i >= KNOWN_FULL_MAX) for i, k in enumerate(known)]}


def pair_block(f, label):
    """The prompt text of 08 pair_block (render v1.0), rebuilt from the fields."""
    ktxt = "".join(f"    - recall {k['id']} | initiated {k['init']} | firm {k['firm']}" +
                   (f" | product: {k['product']}\n" if k["short"] else f"\n      product: {k['product']}\n      reason: {k['reason']}\n")
                   for k in f["known"]) or "    none\n"
    return (f"=== PAIR {label} ===\n"
            f"RECALL: firm={f['recall_firm']} | product codes={f['recall_codes']}\n"
            f"  product: {f['recall_product']}\n"
            f"  lot/model codes: {f['recall_code_info']}\n"
            f"  reason for recall: {f['recall_reason']}\n"
            f"REPORT: received {f['report_date_received']} | manufacturer={f['report_mfr']} | brand={f['report_brand']} | model={f['report_model']} | catalog={f['report_catalog']} "
            f"| lot={f['report_lot']} | UDI={f['report_udi']} | premarket={f['report_pma_pmn']} | product code={f['report_product_code']} | event type={f['report_event_type']}\n"
            f"  narrative: {f['report_narrative']}\n"
            f"  KNOWN EARLIER RECALLS of this device at the report date:\n{ktxt}")


P["fields"] = [pair_fields(r) for r in P.itertuples(index=False)]
P["rendered"] = [pair_block(f, gid) for f, gid in zip(P.fields, P.gid)]
assert all(f["report_narrative"].strip() for f in P.fields), "a drawn pair has no narrative"

# ---------------------------------------------------------------- codebook (label definitions verbatim from 08)
SRC = (ROOT / "scripts" / "linking" / "08_llm_judge.py").read_text(encoding="utf-8")
Q1 = """Q1 device_match - is the report about the recalled device? Use the identifiers (firm, brand, model/catalog, lot, UDI, product description).
  SAME_PRODUCT            the report's device is the recalled product (same model/catalog/UDI or clearly the same named product)
  SAME_FAMILY             same firm and same product family/line, but a different variant/model than the one recalled, or not determinable at model level
  SAME_FIRM_OTHER_PRODUCT same manufacturer (incl. subsidiaries/corporate family), clearly a different product
  DIFFERENT_FIRM          the report's device comes from another manufacturer
  UNCLEAR                 identifiers too sparse to tell"""
Q2 = """Q2 problem_match - does the report describe the failure the recall is about? Compare the report narrative with the recall reason.
  SAME_PROBLEM     the reported malfunction/injury is the failure mode the recall addresses
  RELATED_PROBLEM  same component or symptom area, plausibly connected, but not clearly the same failure
  UNRELATED        a different problem
  UNCLEAR          narrative too vague"""
Q3 = """Q3 known_recall - each pair also lists the EARLIER recalls of the same device/firm that were already initiated when the report
   was received ("KNOWN EARLIER RECALLS"). Does the report describe the failure mode addressed by one of them?
   Answer with that recall's id, NONE if the reported problem is not the problem of any listed known recall (or none is listed),
   or UNCLEAR if the narrative is too vague to decide. Judge this independently of Q2."""
Q4 = """Q4 recall_response - was the report filed as a consequence of a recall/field action (device returned or complaint raised after a
   recall notice, retrospective reporting, mentions of recall/correction/removal/field safety notice)? YES / NO / UNCLEAR."""
for block in (Q1, Q2, Q3, Q4):
    assert block in SRC, f"codebook drifted from the frozen prompt in 08: {block[:40]}"
LABELS = {"Q1 device_match": ["SAME_PRODUCT", "SAME_FAMILY", "SAME_FIRM_OTHER_PRODUCT", "DIFFERENT_FIRM", "UNCLEAR"],
          "Q2 problem_match": ["SAME_PROBLEM", "RELATED_PROBLEM", "UNRELATED", "UNCLEAR"],
          "Q4 recall_response": ["YES", "NO", "UNCLEAR"]}
INTRO = """Each item pairs an FDA device RECALL with an FDA MAUDE adverse-event REPORT that was received BEFORE the recall
started. An automatic step linked them by device identifiers. Your task: answer four independent questions per pair,
using ONLY the text shown (do not look anything up). There are no trick items; many pairs are clearly unrelated.

How to work:
  - Each pair is laid out by question: RECALL text is blue, REPORT text is amber, earlier recalls are grey.
    Problem (Q2): recall reason next to the report narrative. Device (Q1): identifiers of both side by side.
    Earlier recalls (Q3): the recalls of this device that already existed when the report came in.
    Q4 is answered from the narrative.
  - Q3: the report lists the recalls of this device that already existed when the report came in. Pick the recall id
    (e.g. 87014) if the report describes the problem of one of them, otherwise NONE or UNCLEAR.
  - Answer in goldset_pairs.html: one drop-down per question under each pair, plus an optional note field for doubts.
    Click "Save" in the top bar regularly: it downloads the booklet with your answers in it; keep working in the newest
    saved file and send that file back when you are done.
  - Work alone; do not discuss items with the other annotators until everyone has finished.
  - Roughly 2-3 minutes per pair; breaks are fine, your answers are kept in the saved file.

The four questions and their labels (identical to the definitions the automatic judges received):"""
CODEBOOK = INTRO.replace("{SET}", SET) + "\n\n" + "\n\n".join((Q1, Q2, Q3, Q4))

# ---------------------------------------------------------------- write
OUT.mkdir(parents=True, exist_ok=True)
if REBUILD:   # the annotator-facing texts change, the key / weights / overview stay as drawn
    print("rebuild: writing only the booklet, the codebook and the annotator zip", flush=True)
(OUT / f"{SET}_codebook.txt").write_text(CODEBOOK + "\n", encoding="utf-8")

# Booklet: same content as the prompt text, laid out by question (layout only; no highlighting of matches, the
# annotators must find the evidence the way the models had to).
CSS = """
:root{--rc:#1f5fa8;--rc-bg:#eef4fb;--rp:#b26a00;--rp-bg:#fdf5e8;--kn:#666;--kn-bg:#f5f5f5}
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:78rem;margin:1.5rem auto;padding:0 1rem;color:#222;line-height:1.45}
h1{font-size:1.4rem} .muted{color:#888} .empty{color:#bbb}
.codebook{background:#f4f4f4;padding:.5rem 1rem;border-radius:6px} .codebook pre{white-space:pre-wrap;font-size:.85rem}
.nav a{display:inline-block;margin:0 .25rem .25rem 0;font-size:.8rem}
.pair{border:1px solid #ccc;border-radius:8px;margin:2.5rem 0;padding:0 1rem 1rem;page-break-before:always}
.pair-head{display:flex;justify-content:space-between;align-items:baseline;border-bottom:1px solid #ddd;position:sticky;top:0;background:#fff;padding:.5rem 0;z-index:1}
.pair-head h2{margin:0;font-size:1.5rem} .pair-head .links a{margin-left:.75rem;font-size:.85rem}
.q{margin-top:1rem} .q h3{font-size:.8rem;text-transform:uppercase;letter-spacing:.05em;color:#555;margin:0 0 .4rem}
.labels{font-size:.75rem;color:#888;margin:0 0 .4rem}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:.75rem}
.box{border-left:5px solid;border-radius:4px;padding:.5rem .75rem}
.box .tag{font-size:.7rem;font-weight:700;letter-spacing:.06em}
.rc{border-color:var(--rc);background:var(--rc-bg)} .rc .tag{color:var(--rc)}
.rp{border-color:var(--rp);background:var(--rp-bg)} .rp .tag{color:var(--rp)}
.text{white-space:pre-wrap;word-wrap:break-word;font-size:1rem}
table.ids{width:100%;border-collapse:collapse;font-size:.88rem}
table.ids th,table.ids td{padding:.3rem .5rem;vertical-align:top;border-bottom:1px solid #e3e3e3;text-align:left;word-break:break-word}
table.ids th.f{width:11rem;color:#555;font-weight:600}
table.ids th.rc{color:var(--rc);border-left:none} table.ids th.rp{color:var(--rp);border-left:none}
table.ids td.rc{background:var(--rc-bg);width:45%} table.ids td.rp{background:var(--rp-bg);width:45%}
.kn{background:var(--kn-bg);border-left:5px solid #888;border-radius:4px;padding:.6rem .9rem;margin-bottom:.6rem;font-size:1rem;line-height:1.5}
.kn b{font-size:1.05rem} .kn .r{color:#222;display:block;margin-top:.3rem}
details summary{cursor:pointer;color:#555;font-size:.85rem}
@media (max-width:900px){.cols{grid-template-columns:1fr}}
@media print{.pair-head{position:static}.nav,.pair-head .links{display:none}details{display:block}}
"""
E = html.escape


def val(s):
    return E(s) if str(s).strip() else "<span class='empty'>none</span>"


def fmt_day(s):
    s = str(s)
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if len(s) == 8 and s.isdigit() else s


def labels(q):
    return "<p class='labels'>" + " · ".join(LABELS[q]) + "</p>"


def pick(gid, q, options):
    """Answer drop-down: only the labels the judges could give, nothing preselected."""
    opts = "".join(f"<option value='{E(o)}'>{E(o)}</option>" for o in options)
    return (f"<label class='ans'>Your answer {q.upper()}: <select class='a' data-gid='{gid}' data-q='{q}'>"
            f"<option value=''>choose ...</option>{opts}</select></label>")


def pair_html(gid, f, i, n):
    prev_ = f"<a href='#{PREFIX}{i - 1:03d}'>&larr; prev</a>" if i > 1 else ""
    next_ = f"<a href='#{PREFIX}{i + 1:03d}'>next &rarr;</a>" if i < n else ""
    code_info = f["recall_code_info"]
    code_cell = (val(code_info) if len(code_info) <= 160 else
                 f"{E(code_info[:160])} ...<details><summary>full list</summary>{E(code_info)}</details>")
    rep_ids = "<br>".join(f"<span class='muted'>{k}:</span> {val(f['report_' + c])}"
                          for k, c in (("model", "model"), ("catalog", "catalog"), ("lot", "lot"), ("UDI", "udi")))
    rows = [("Firm / manufacturer", val(f["recall_firm"]), val(f["report_mfr"])),
            ("Product code", val(f["recall_codes"]), val(f["report_product_code"])),
            ("Product / brand", val(f["recall_product"]), val(f["report_brand"])),
            ("Model, catalog, lot, UDI", code_cell, rep_ids),
            ("Premarket number", "<span class='empty'>not shown</span>", val(f["report_pma_pmn"]))]
    full = [k for k in f["known"] if not k["short"]]
    short = [k for k in f["known"] if k["short"]]
    kn = "".join(f"<div class='kn'><b>{E(k['id'])}</b> · initiated {E(k['init'])} · {E(k['firm'])}<br>"
                 f"<span class='muted'>product:</span> {E(k['product'])}<br><span class='r'><span class='muted'>reason:</span> {E(k['reason'])}</span></div>"
                 for k in full)
    if short:
        kn += (f"<details><summary>{len(short)} older earlier recalls (id, date, product only)</summary>" +
               "".join(f"<div class='kn'><b>{E(k['id'])}</b> · initiated {E(k['init'])} · {E(k['firm'])} · {E(k['product'])}</div>" for k in short) +
               "</details>")
    return f"""
<div class='pair' id='{gid}'>
 <div class='pair-head'><h2>{gid} <span class='muted' style='font-size:.9rem'>({i} of {n})</span></h2><span class='links'>{prev_}{next_}<a href='#top'>top</a></span></div>
 <div class='q'><h3>Q2 problem: does the report describe the recalled failure?</h3>{labels('Q2 problem_match')}
  <div class='cols'>
   <div class='box rc'><div class='tag'>RECALL · reason for recall</div><div class='text'>{val(f['recall_reason'])}</div></div>
   <div class='box rp'><div class='tag'>REPORT · narrative</div><div class='muted' style='font-size:.8rem'>received {E(fmt_day(f['report_date_received']))} · event type {val(f['report_event_type'])}</div><div class='text'>{val(f['report_narrative'])}</div></div>
  </div>{pick(gid, 'q2', LABELS['Q2 problem_match'])}</div>
 <div class='q'><h3>Q1 device: is the report about the recalled device?</h3>{labels('Q1 device_match')}
  <table class='ids'><tr><th class='f'></th><th class='rc'>RECALL</th><th class='rp'>REPORT</th></tr>
  {''.join(f"<tr><th class='f'>{a}</th><td class='rc'>{b}</td><td class='rp'>{c}</td></tr>" for a, b, c in rows)}</table>
  {pick(gid, 'q1', LABELS['Q1 device_match'])}</div>
 <div class='q'><h3>Q3 earlier recalls of this device at the report date ({len(f['known'])}): does the report describe one of them?</h3>
  <p class='labels'>recall id · NONE · UNCLEAR</p>{kn or "<span class='empty'>none listed</span>"}
  {pick(gid, 'q3', [k['id'] for k in f['known']] + ['NONE', 'UNCLEAR'])}</div>
 <div class='q'><h3>Q4 recall response: was the report filed because of a recall?</h3>{labels('Q4 recall_response')}
  <p class='muted' style='font-size:.85rem;margin:0'>Answer from the narrative above.</p>{pick(gid, 'q4', LABELS['Q4 recall_response'])}</div>
 <div class='q'><label class='ans note'>Note (optional): <textarea class='a' data-gid='{gid}' data-q='note' rows='2'></textarea></label></div>
</div>"""


def q_card(block, label_key):
    """One codebook question as a card: question line + label/definition table (wording verbatim from 08)."""
    lines = block.split("\n")
    head, rest = lines[0], lines[1:]
    num, _, question = head.partition(" - ")
    defs = [m.groups() for m in (re.match(r"\s+([A-Z_]+)\s+(.*)", ln) for ln in rest) if m]
    if not defs:   # Q3/Q4: the question runs over several lines and carries its labels in the text
        text = " ".join([question] + [ln.strip() for ln in rest])
        return f"<div class='qcard'><h4>{E(num)}</h4><p>{E(text)}</p><p class='labels'>Answer: {E(label_key)}</p></div>"
    body = "<table class='defs'>" + "".join(f"<tr><td><code>{E(a)}</code></td><td>{E(b)}</td></tr>" for a, b in defs) + "</table>"
    return f"<div class='qcard'><h4>{E(num)}</h4><p class='qq'>{E(question)}</p>{body}</div>"


INTRO_CSS = """
.intro{background:#fafafa;border:1px solid #e3e3e3;border-radius:8px;padding:1rem 1.25rem}
.intro h2{font-size:1.05rem;margin:1.2rem 0 .4rem} .intro h2:first-child{margin-top:0}
.intro ul{margin:.2rem 0;padding-left:1.2rem} .intro li{margin:.2rem 0}
.chip{display:inline-block;padding:0 .45rem;border-radius:3px;font-size:.8rem;font-weight:700;border-left:4px solid}
.chip.rc{color:var(--rc);background:var(--rc-bg);border-color:var(--rc)} .chip.rp{color:var(--rp);background:var(--rp-bg);border-color:var(--rp)}
.chip.kn{color:#555;background:var(--kn-bg);border-color:#aaa}
.qgrid{display:grid;grid-template-columns:1fr 1fr;gap:.75rem}
.qcard{background:#fff;border:1px solid #ddd;border-radius:6px;padding:.6rem .8rem} .qcard h4{margin:0;font-size:.95rem}
.qq{margin:.2rem 0 .5rem;font-weight:600} table.defs{border-collapse:collapse;font-size:.85rem}
table.defs td{padding:.2rem .4rem;vertical-align:top;border-top:1px solid #eee} table.defs code{font-size:.8rem;white-space:nowrap}
@media (max-width:900px){.qgrid{grid-template-columns:1fr}}
.bar{position:sticky;top:0;z-index:3;background:#1f2933;color:#fff;padding:.5rem .9rem;border-radius:0 0 6px 6px;display:flex;gap:1rem;align-items:center;flex-wrap:wrap}
.bar input{font-size:.9rem;padding:.2rem .4rem} .bar button{font-size:.9rem;padding:.25rem .9rem;cursor:pointer;font-weight:700}
.bar .st{font-size:.85rem;color:#cbd2d9}
.pair-head{top:2.6rem} .pair{scroll-margin-top:2.8rem}
.ans{display:block;margin:.55rem 0 0;padding:.4rem .6rem;background:#eef7ee;border:1px solid #b9dcb9;border-radius:5px;font-size:.9rem;font-weight:600}
.ans select{font-size:.9rem;margin-left:.4rem} .ans.note textarea{display:block;width:100%;margin-top:.3rem;font:inherit;font-weight:400}
.ans.todo{background:#fff6e5;border-color:#f0c36d}
.nav a.done{color:#1a7f37;font-weight:700}
@media print{.bar{display:none}}
"""
BAR = f"""<div class='bar'><b>Gold standard</b>
 <label>Your name: <input id='annot' size='14' autocomplete='off'></label>
 <button id='save' type='button'>Save</button>
 <span class='st' id='prog'></span><span class='st' id='saved'></span></div>"""
# answers live in the drop-downs; "Save" writes them into the markup (selected / value attributes and a JSON block)
# and downloads the whole page, so the returned file is the annotation; 15_gold_collect_answers.py reads the JSON block
JS = """<script type='application/json' id='goldset-answers'>{}</script>
<script>
(function(){
 const A=[...document.querySelectorAll('.a')], P=[...document.querySelectorAll('.pair')], name=document.getElementById('annot');
 const LS='goldset:'+document.title+':'+(P[0]?P[0].id:''); let dirty=false;
 const done=p=>[...p.querySelectorAll('select.a')].every(s=>s.value);
 function collect(){const out={annotator:name.value.trim(),saved_at:new Date().toISOString(),answers:{}};
  P.forEach(p=>{const r={};p.querySelectorAll('.a').forEach(e=>r[e.dataset.q]=e.value);out.answers[p.id]=r});return out}
 function apply(d){if(!d||!d.answers)return;if(d.annotator)name.value=d.annotator;
  A.forEach(e=>{const r=d.answers[e.dataset.gid];if(r&&r[e.dataset.q]!=null)e.value=r[e.dataset.q]})}
 function refresh(){let n=0;P.forEach(p=>{const ok=done(p);if(ok)n++;
   const l=document.querySelector(".nav a[href='#"+p.id+"']");if(l)l.classList.toggle('done',ok)});
  A.forEach(e=>{if(e.tagName==='SELECT')e.closest('.ans').classList.toggle('todo',!e.value)});
  document.getElementById('prog').textContent=n+' of '+P.length+' pairs answered'+(dirty?' · unsaved changes':'')}
 function bake(){A.forEach(e=>{if(e.tagName==='SELECT')[...e.options].forEach(o=>o.toggleAttribute('selected',o.selected));else e.textContent=e.value});
  name.setAttribute('value',name.value);
  document.getElementById('goldset-answers').textContent=JSON.stringify(collect()).replace(/</g,'\\\\u003c')}
 function save(){if(!name.value.trim()){alert('Please enter your name in the top bar first.');name.focus();return}
  bake();const blob=new Blob(['<!doctype html>\\n'+document.documentElement.outerHTML],{type:'text/html'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);
  a.download='goldset_pairs_'+name.value.trim().replace(/[^A-Za-z0-9_-]+/g,'_')+'.html';document.body.appendChild(a);a.click();a.remove();
  dirty=false;try{localStorage.removeItem(LS)}catch(e){}
  document.getElementById('saved').textContent='saved '+new Date().toLocaleTimeString()+' (downloads folder)';refresh()}
 let saved={};try{saved=JSON.parse(document.getElementById('goldset-answers').textContent||'{}')}catch(e){}
 apply(saved);
 try{const b=JSON.parse(localStorage.getItem(LS)||'null');
  if(b&&(!saved.saved_at||b.saved_at>saved.saved_at)&&confirm('Unsaved answers from '+b.saved_at.slice(0,16).replace('T',' ')+' were found in this browser. Restore them?'))apply(b)}catch(e){}
 A.concat([name]).forEach(e=>e.addEventListener(e.tagName==='SELECT'?'change':'input',()=>{dirty=true;
  try{localStorage.setItem(LS,JSON.stringify(collect()))}catch(err){}refresh()}));
 document.getElementById('save').addEventListener('click',save);
 window.addEventListener('beforeunload',ev=>{if(dirty){ev.preventDefault();ev.returnValue=''}});
 refresh();
})();
</script>"""
intro_html = f"""
<div class='intro'>
 <h2>What you are doing</h2>
 <p>Each of the {N_PAIRS} items pairs an FDA medical-device <span class='chip rc'>RECALL</span> with an FDA adverse-event
 <span class='chip rp'>REPORT</span> that was received <b>before</b> the recall started. A computer linked them because the
 device identifiers overlap. You decide, like the automatic judges did, whether the report really is about the recalled
 device and its problem. Many pairs are clearly unrelated; there are no trick items.</p>
 <h2>How each pair is shown</h2>
 <ul>
  <li><b>Q2 problem</b> (top): the <span class='chip rc'>RECALL</span> reason next to the <span class='chip rp'>REPORT</span> narrative. This is the main reading.</li>
  <li><b>Q1 device</b>: the identifiers of both, row by row (firm, product code, product, model/lot/UDI).</li>
  <li><b>Q3 earlier recalls</b>: <span class='chip kn'>grey cards</span>, the recalls of this device that already existed when the report came in.</li>
  <li><b>Q4</b> is answered from the narrative.</li>
 </ul>
 <h2>Rules</h2>
 <ul>
  <li>Use only the text shown; do not look anything up.</li>
  <li>Answer the four questions independently of each other.</li>
  <li>Answer in the <b>drop-downs under each question</b> (Q3: the recall id, NONE or UNCLEAR). Use the note field when unsure.</li>
  <li>Enter your name in the top bar and click <b>Save</b> regularly: it downloads this booklet with your answers in it.
   Keep working in the newest saved file (open it again in the browser) and send that file back when you are done.</li>
  <li>Work alone; do not discuss items with the other annotators until everyone is done.</li>
  <li>About 2-3 minutes per pair; take breaks whenever you like.</li>
 </ul>
 <h2>The four questions</h2>
 <p class='muted' style='font-size:.85rem;margin-top:0'>Wording and labels are identical to what the automatic judges received.</p>
 <div class='qgrid'>{q_card(Q2, '')}{q_card(Q1, '')}{q_card(Q3, 'recall id · NONE · UNCLEAR')}{q_card(Q4, 'YES · NO · UNCLEAR')}</div>
</div>"""
parts = [f"<!doctype html><meta charset='utf-8'><title>Gold standard: {N_PAIRS} pairs</title><style>{CSS}{INTRO_CSS}</style>",
         "<a id='top'></a>" + BAR + "<h1>Gold standard: recall and report pairs</h1>", intro_html,
         "<h2 style='font-size:1rem;margin-top:1.5rem'>Pairs</h2>",
         "<p class='nav'>" + "".join(f"<a href='#{g}'>{g}</a>" for g in P.gid) + "</p>"]
for q_ in (Q1, Q2):   # every label line of Q1/Q2 must have become a table row
    assert q_card(q_, "").count("<tr>") == len(q_.split("\n")) - 1, "codebook label parse"
parts += [pair_html(gid, f, i + 1, len(P)) for i, (gid, f) in enumerate(zip(P.gid, P.fields))]
parts.append(JS)
(OUT / f"{SET}_pairs.html").write_text("\n".join(parts), encoding="utf-8")
if REBUILD:
    import zipfile  # noqa: E402
    with zipfile.ZipFile(OUT / "goldset_for_annotators.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for src, dst in (("pairs.html", "goldset_pairs.html"), ("codebook.txt", "goldset_codebook.txt")):
            z.write(OUT / f"{SET}_{src}", dst)
    sys.exit(f"rebuilt {OUT / f'{SET}_pairs.html'} and goldset_for_annotators.zip (key, cells, overview unchanged)")
(OUT / f"{SET}_pairs_as_prompt.txt").write_text("\n".join(P.rendered), encoding="utf-8")   # exact model view, for the record


meta = ["gid", "pair_id", "rep_id", "cell", "stratum", "tier", "subtier", "class", "history", "n_known", "weight",
        "res_event_number", "mdr_report_key", "day", "days_before_recall", "known_recalls"]
verd = [f"{f}_{m}" for m in MODELS for f in ("device_match", "problem_match", "known_recall", "recall_response")]
P[meta + verd].to_csv(OUT / f"{SET}_key.csv", index=False)
# PRIVATE overview for the organiser (model verdicts visible): never send to annotators
GROUPS = {"both_same": "Both models: SAME_PROBLEM", "split_same": "Models split: only one says SAME_PROBLEM",
          "qrel_gunrel": "Qwen RELATED_PROBLEM, Gemma UNRELATED",
          "old_attr": "A model links the report to an earlier recall initiated 36-60 months before it",
          "rest": "Everything else (mostly both UNRELATED)"}
short = {"SAME_PROBLEM": "same", "RELATED_PROBLEM": "related", "UNRELATED": "unrel.", "UNCLEAR": "unclear",
         "SAME_PRODUCT": "product", "SAME_FAMILY": "family", "SAME_FIRM_OTHER_PRODUCT": "firm-other", "DIFFERENT_FIRM": "diff-firm"}
ov = P.assign(firm=[f["recall_firm"] for f in P.fields], product=[f["recall_product"][:70] for f in P.fields],
              months=(P.days_before_recall.astype(float) / 30.44).round(1), cls=P["class"])
ov["s_order"] = ov.stratum.map({s: i for i, s in enumerate(GROUPS)})
ov = ov.sort_values(["s_order", "tier", "gid"])
rows_html = []
for s, d in ov.groupby("s_order", sort=True):
    st = d.stratum.iloc[0]
    rows_html.append(f"<tr class='g'><td colspan='12'>{E(GROUPS[st])} <span class='muted'>({len(d)} pairs; "
                     f"{int(CELLS[CELLS.cell.str.startswith(st + '|')].N_frame.sum()):,} in the frame)</span></td></tr>")
    for r in d.itertuples(index=False):
        rows_html.append(
            f"<tr><td><a href='{SET}_pairs.html#{r.gid}'>{r.gid}</a></td><td>{r.tier} <span class='muted'>{r.subtier}</span></td>"
            f"<td>{E(r.cls)}</td><td>{r.n_known}</td><td>{r.months}</td><td>{E(r.firm)}</td><td>{E(r.product)}</td>"
            f"<td>{short.get(r.problem_match_qwen, r.problem_match_qwen)} / {short.get(r.problem_match_gemma, r.problem_match_gemma)}</td>"
            f"<td>{short.get(r.device_match_qwen, r.device_match_qwen)} / {short.get(r.device_match_gemma, r.device_match_gemma)}</td>"
            f"<td>{r.known_recall_qwen} / {r.known_recall_gemma}</td><td>{r.recall_response_qwen} / {r.recall_response_gemma}</td>"
            f"<td>{r.weight:,.0f}</td></tr>")
(OUT / f"{SET}_overview_PRIVATE.html").write_text(f"""<!doctype html><meta charset='utf-8'><title>{SET.upper()} overview (PRIVATE)</title>
<style>body{{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:1.5rem;color:#222}} .muted{{color:#888}}
table{{border-collapse:collapse;font-size:.82rem}} td,th{{padding:.25rem .5rem;border-bottom:1px solid #eee;text-align:left;vertical-align:top}}
th{{position:sticky;top:0;background:#fff}} tr.g td{{background:#eef2f7;font-weight:700;padding-top:.6rem}}</style>
<h1 style='font-size:1.3rem'>{SET.upper()} overview: which pair is which <span style='color:#b00'>(PRIVATE, contains model verdicts)</span></h1>
<p class='muted'>Drawn {date.today().isoformat()}, seed {SEED}, frame {len(F):,} of {len(DUPS):,} pairs judged by both models.
Columns: tier (sub-tier), recall class, earlier recalls listed, months the report came before the recall, recall firm and product,
then Qwen / Gemma verdicts for Q2 problem, Q1 device, Q3 earlier recall, Q4 recall response, and the sampling weight (pairs in the population per drawn pair).</p>
<table><tr><th>pair</th><th>tier</th><th>class</th><th>earlier</th><th>months</th><th>recall firm</th><th>recall product</th>
<th>Q2 Qwen / Gemma</th><th>Q1 Qwen / Gemma</th><th>Q3 Qwen / Gemma</th><th>Q4 Qwen / Gemma</th><th>weight</th></tr>{''.join(rows_html)}</table>""", encoding="utf-8")

CELLS["frame_pairs"] = len(F)
CELLS["population_pairs"] = len(DUPS)
CELLS["drawn_on"] = date.today().isoformat()
CELLS["seed"] = SEED
CELLS.to_csv(OUT / f"{SET}_cells.csv", index=False)
# annotator package: neutral names and texts, so annotators cannot tell which set they hold
import zipfile  # noqa: E402
with zipfile.ZipFile(OUT / "goldset_for_annotators.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for src, dst in (("pairs.html", "goldset_pairs.html"), ("codebook.txt", "goldset_codebook.txt")):
        z.write(OUT / f"{SET}_{src}", dst)

print(CELLS[["cell", "N_frame", "n", "weight"]].to_string(index=False))
print("\nstratum x tier\n", pd.crosstab(P.stratum, P.tier, margins=True))
print("\nclass\n", P["class"].value_counts().to_dict(), "\nhistory\n", P.history.value_counts().to_dict())
print("\nQ3 attributed by either model:", int(((P.known_recall_qwen != "NONE") | (P.known_recall_gemma != "NONE")).sum()))
print("rendered length chars: median", int(P.rendered.str.len().median()), "max", int(P.rendered.str.len().max()))
print(f"-> {OUT}")
