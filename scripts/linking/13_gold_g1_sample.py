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
earlier-recall cards are shown at full text size. Annotator-facing texts and the package goldset_for_annotators.zip
carry no set name. Never overwrites an existing set (delete its key file to redraw); --rebuild-booklet redoes the
draw, asserts it equals the key and rewrites only the booklet, the codebook and the zip.

Outputs (data/gold/<set>/, prefix <set>_):
  g1_pairs.html         booklet for annotators (codebook + 100 pairs) with one answer drop-down per question; "Save"
                        downloads the booklet with the answers built in, which is the file annotators send back
                        (read by 15_gold_collect_answers.py). The Excel answer sheet of the first G1 / G2 packages
                        was dropped 2026-11-06 (supervisor: answer directly in the HTML).
  g1_key.csv            PRIVATE: gid -> pair_id, rep_id, cell, weight, both models' verdicts, metadata
  g1_cells.csv          N and n per sampling cell, frame snapshot (verdict counts at draw time)
"""

import argparse
import contextlib
import gzip
import json
import random
import re
import sys
import zipfile
from dataclasses import dataclass
from datetime import date
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import LINK, ROOT, Record, build_event, load_recalls  # noqa: E402

type PairFields = dict[str, Any]  # everything the models saw for one pair
type KnownRecall = dict[str, Any]  # one earlier recall as it is listed under a pair
type RecallsByEvent = dict[str | None, list[Record]]

CAND = LINK / "candidates"
GOLD = ROOT / "data" / "gold"
SEEDS = {"g1": 20261014, "g2": 20261029}
ID_PREFIXES = {"g1": "G", "g2": "H"}
ALLOCATIONS = {  # pairs per stratum
    "g1": {"old_attr": 10, "both_same": 28, "split_same": 18, "qrel_gunrel": 14, "rest": 30},
    "g2": {"old_attr": 5, "both_same": 14, "split_same": 9, "qrel_gunrel": 7, "rest": 15},
}
MODELS = {"qwen": "qwen3_8_flash_next_awq_int4", "gemma": "gemma_4_31b_it"}
VERDICT_COLUMNS = ["device_match", "problem_match", "known_recall", "recall_response"]
NOT_ATTRIBUTED = ["NONE", "UNCLEAR"]
TIERS = ["T1", "T2", "T3"]
OLD_MIN, OLD_MAX = 36 * 30.44, 60 * 30.44  # days between earlier recall initiation and report receipt
CHUNK_ROWS = 500_000
REDACTION = r"\(B\)\(\d\)"
# cuts of the text the models saw (08 render v1.0)
REASON_CHARS, PRODUCT_CHARS, CODE_INFO_CHARS, NARRATIVE_CHARS = 2500, 600, 400, 6000
KNOWN_FULL_MAX = 15  # earlier recalls listed with product and reason; older ones with id, date and product only
# readable pairs (G2)
READABLE_REASON_CHARS = (40, 700)
READABLE_NARRATIVE_CHARS = (80, 1200)
READABLE_MAX_KNOWN = 3
COMPLETE_SENTENCE_END = r"""[.!?)"']$"""
REPORT_FIELDS = ("date_received", "mfr", "brand", "model", "catalog", "lot", "udi", "pma_pmn", "product_code")
KEY_COLUMNS = [
    "gid",
    "pair_id",
    "rep_id",
    "cell",
    "stratum",
    "tier",
    "subtier",
    "class",
    "history",
    "n_known",
    "weight",
    "res_event_number",
    "mdr_report_key",
    "day",
    "days_before_recall",
    "known_recalls",
]
ANNOTATOR_PACKAGE = (("pairs.html", "goldset_pairs.html"), ("codebook.txt", "goldset_codebook.txt"))

# ---- codebook (label definitions verbatim from 08)
Q1 = """Q1 device_match - is the report about the recalled device? Use the identifiers (firm, brand, model/catalog, lot, UDI, product description).
  SAME_PRODUCT            the report's device is the recalled product (same model/catalog/UDI or clearly the same named product)
  SAME_FAMILY             same firm and same product family/line, but a different variant/model than the one recalled, or not determinable at model level
  SAME_FIRM_OTHER_PRODUCT same manufacturer (incl. subsidiaries/corporate family), clearly a different product
  DIFFERENT_FIRM          the report's device comes from another manufacturer
  UNCLEAR                 identifiers too sparse to tell"""  # noqa: E501
Q2 = """Q2 problem_match - does the report describe the failure the recall is about? Compare the report narrative with the recall reason.
  SAME_PROBLEM     the reported malfunction/injury is the failure mode the recall addresses
  RELATED_PROBLEM  same component or symptom area, plausibly connected, but not clearly the same failure
  UNRELATED        a different problem
  UNCLEAR          narrative too vague"""  # noqa: E501
Q3 = """Q3 known_recall - each pair also lists the EARLIER recalls of the same device/firm that were already initiated when the report
   was received ("KNOWN EARLIER RECALLS"). Does the report describe the failure mode addressed by one of them?
   Answer with that recall's id, NONE if the reported problem is not the problem of any listed known recall (or none is listed),
   or UNCLEAR if the narrative is too vague to decide. Judge this independently of Q2."""  # noqa: E501
Q4 = """Q4 recall_response - was the report filed as a consequence of a recall/field action (device returned or complaint raised after a
   recall notice, retrospective reporting, mentions of recall/correction/removal/field safety notice)? YES / NO / UNCLEAR."""  # noqa: E501
LABELS = {
    "Q1 device_match": ["SAME_PRODUCT", "SAME_FAMILY", "SAME_FIRM_OTHER_PRODUCT", "DIFFERENT_FIRM", "UNCLEAR"],
    "Q2 problem_match": ["SAME_PROBLEM", "RELATED_PROBLEM", "UNRELATED", "UNCLEAR"],
    "Q4 recall_response": ["YES", "NO", "UNCLEAR"],
}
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

The four questions and their labels (identical to the definitions the automatic judges received):"""  # noqa: E501

# ---- booklet: same content as the prompt text, laid out by question (layout only; no highlighting of matches, the
# annotators must find the evidence the way the models had to)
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
"""  # noqa: E501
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
"""  # noqa: E501
BAR = """<div class='bar'><b>Gold standard</b>
 <label>Your name: <input id='annot' size='14' autocomplete='off'></label>
 <button id='save' type='button'>Save</button>
 <span class='st' id='prog'></span><span class='st' id='saved'></span></div>"""
# answers live in the drop-downs; "Save" writes them into the markup (selected / value attributes and a JSON block)
# and downloads the whole page, so the returned file is the annotation; 15_gold_collect_answers.py reads the JSON
# block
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
</script>"""  # noqa: E501

# ---- PRIVATE overview for the organiser (model verdicts visible): never send to annotators
GROUPS = {
    "both_same": "Both models: SAME_PROBLEM",
    "split_same": "Models split: only one says SAME_PROBLEM",
    "qrel_gunrel": "Qwen RELATED_PROBLEM, Gemma UNRELATED",
    "old_attr": "A model links the report to an earlier recall initiated 36-60 months before it",
    "rest": "Everything else (mostly both UNRELATED)",
}
SHORT_LABELS = {
    "SAME_PROBLEM": "same",
    "RELATED_PROBLEM": "related",
    "UNRELATED": "unrel.",
    "UNCLEAR": "unclear",
    "SAME_PRODUCT": "product",
    "SAME_FAMILY": "family",
    "SAME_FIRM_OTHER_PRODUCT": "firm-other",
    "DIFFERENT_FIRM": "diff-firm",
}


@dataclass
class GoldSetPlan:
    """Which set is drawn, and how."""

    name: str  # g1 or g2
    seed: int
    prefix: str  # first letter of the neutral pair ids
    allocation: dict[str, int]  # pairs per stratum
    rebuild: bool  # the set is drawn: rewrite only the booklet, the codebook and the zip

    @property
    def folder(self) -> Path:
        """Folder of the set."""
        return GOLD / self.name

    @property
    def n_pairs(self) -> int:
        """Number of pairs of the set."""
        return sum(self.allocation.values())

    def path(self, name: str) -> Path:
        """Path of one file of the set (<set>_<name>)."""
        return self.folder / f"{self.name}_{name}"


@dataclass
class Evidence:
    """The texts behind the drawn pairs."""

    narratives: pd.DataFrame  # event type and narrative, indexed by report key
    index_rows: pd.DataFrame  # the identifiers of the report, indexed by report key
    recalls: RecallsByEvent


def parse_plan() -> GoldSetPlan:
    """Read the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="g1", choices=["g1", "g2"])
    parser.add_argument(
        "--rebuild-booklet",
        action="store_true",
        help="set already drawn: redo the draw, assert it equals the key, rewrite only the booklet and the zip",
    )
    args = parser.parse_args()
    return GoldSetPlan(args.set, SEEDS[args.set], ID_PREFIXES[args.set], ALLOCATIONS[args.set], args.rebuild_booklet)


def stop_unless_allowed(plan: GoldSetPlan) -> None:
    """Never overwrite a drawn set; a rebuild of the booklet needs the drawn key."""
    key = plan.path("key.csv")
    if key.exists() and not plan.rebuild:
        sys.exit(
            f"{key} exists: this set is drawn (and may be annotated); delete the key to redraw, "
            "or pass --rebuild-booklet to rewrite only the annotator booklet"
        )
    if plan.rebuild and not key.exists():
        sys.exit(f"--rebuild-booklet needs the drawn key {key}")


# ---------------------------------------------------------------- frame: pairs judged by both models


def load_results(tag: str) -> pd.DataFrame:
    """Read the verdicts of one model, the last answer per prompt."""
    rows = []
    with open(CAND / f"judge_results_core_t1t3__{tag}__compact.jsonl") as file:
        for line in file:
            with contextlib.suppress(json.JSONDecodeError):  # last line may be cut by a copy during the run
                rows.append(json.loads(line))
    results = pd.DataFrame(rows).drop_duplicates("pair_id", keep="last")
    return results[["pair_id", *VERDICT_COLUMNS]]


def load_frame() -> tuple[pd.DataFrame, int]:
    """Build the twin-expanded frame (every row a real pair judged by both models).

    Returns the frame and the number of pairs of the whole run.
    """
    qwen, gemma = load_results(MODELS["qwen"]), load_results(MODELS["gemma"])
    verdicts = qwen.merge(gemma, on="pair_id", suffixes=("_qwen", "_gemma")).rename(columns={"pair_id": "rep_id"})
    sample = pd.read_csv(CAND / "judge_sample_core_t1t3.csv.gz", dtype=str, keep_default_na=False)
    twins = pd.read_parquet(CAND / "judge_dups_core_t1t3.parquet")
    frame = twins.merge(verdicts, on="rep_id").merge(sample, on="pair_id")
    print(
        f"verdicts qwen {len(qwen):,}, gemma {len(gemma):,}, both {len(verdicts):,} distinct prompts -> "
        f"frame {len(frame):,} pairs of {len(twins):,} ({len(frame) / len(twins):.1%})",
        flush=True,
    )
    return frame, len(twins)


def load_initiation_days() -> dict[str, int | None]:
    """Read the initiation day of every recall event."""
    with gzip.open(LINK / "event_keys.json.gz", "rt", encoding="utf-8") as file:
        keys = json.load(file)
    return {event: key.get("init") for event, key in keys.items()}


def names_old_recall(pair: pd.Series, initiation: dict[str, int | None]) -> bool:
    """Tell whether a model attributes the report to an earlier recall initiated 36-60 months before receipt."""
    day = int(pair.day)
    for event in {pair.known_recall_qwen, pair.known_recall_gemma} - {"NONE", "UNCLEAR", ""}:
        initiated = initiation.get(event)
        if initiated is not None and OLD_MIN <= day - initiated <= OLD_MAX:
            return True
    return False


def count_known(listed: str) -> int:
    """Count the earlier recalls in a ';'-joined list."""
    return len([event for event in listed.split(";") if event])


def assign_strata(frame: pd.DataFrame, initiation: dict[str, int | None]) -> None:
    """Give every pair of the frame its stratum, sampling cell and history class (strata in order of priority)."""
    attributed = frame[
        (~frame.known_recall_qwen.isin(NOT_ATTRIBUTED)) | (~frame.known_recall_gemma.isin(NOT_ATTRIBUTED))
    ]
    old_ids = set(attributed.pair_id[attributed.apply(lambda pair: names_old_recall(pair, initiation), axis=1)])
    same_qwen, same_gemma = frame.problem_match_qwen == "SAME_PROBLEM", frame.problem_match_gemma == "SAME_PROBLEM"
    related_unrelated = (frame.problem_match_qwen == "RELATED_PROBLEM") & (frame.problem_match_gemma == "UNRELATED")
    frame["stratum"] = "rest"
    frame.loc[related_unrelated, "stratum"] = "qrel_gunrel"
    frame.loc[same_qwen ^ same_gemma, "stratum"] = "split_same"
    frame.loc[same_qwen & same_gemma, "stratum"] = "both_same"
    frame.loc[frame.pair_id.isin(old_ids), "stratum"] = "old_attr"
    frame["cell"] = frame.stratum + "|" + frame.tier
    frame["n_known"] = frame.known_recalls.map(count_known)
    frame["history"] = pd.cut(frame.n_known, [-1, 0, 15, 10**6], labels=["none", "1-15", ">15"]).astype(str)


def readable_only(frame: pd.DataFrame, recalls: RecallsByEvent) -> pd.DataFrame:
    """Keep the readable pairs that share no recall event and no report with G1 (G2 only).

    The readability filter works on the same text the models saw (render v1.0 cuts).
    """
    reason = {
        event: build_event(recalls[event])["reason"][:REASON_CHARS].strip()
        for event in frame.res_event_number.unique()
        if event in recalls
    }
    frame_reports = set(frame.mdr_report_key)
    narrative_chars: dict[str, int] = {}
    chunks = pd.read_csv(
        CAND / "narratives_core_t1t3.csv.gz",
        dtype=str,
        keep_default_na=False,
        usecols=["mdr_report_key", "narrative"],
        chunksize=CHUNK_ROWS,
    )
    for chunk in chunks:
        chunk = chunk[chunk.mdr_report_key.isin(frame_reports)]
        chars = chunk.narrative.str.replace(REDACTION, " ", regex=True).str.strip().str.len()
        narrative_chars.update(zip(chunk.mdr_report_key, chars))
    reasons = frame.res_event_number.map(reason).fillna("")
    ok_reason = reasons.str.len().between(*READABLE_REASON_CHARS) & reasons.str.contains(
        COMPLETE_SENTENCE_END, regex=True
    )
    ok_narrative = frame.mdr_report_key.map(narrative_chars).fillna(0).between(*READABLE_NARRATIVE_CHARS)
    ok_known = frame.n_known <= READABLE_MAX_KNOWN
    g1_key = pd.read_csv(GOLD / "g1" / "g1_key.csv", dtype=str, keep_default_na=False)
    not_g1 = ~frame.res_event_number.isin(set(g1_key.res_event_number)) & ~frame.mdr_report_key.isin(
        set(g1_key.mdr_report_key)
    )
    print(
        f"readable: reason {ok_reason.mean():.1%}, narrative {ok_narrative.mean():.1%}, "
        f"<= 3 earlier recalls {ok_known.mean():.1%}; "
        f"all three {(ok_reason & ok_narrative & ok_known).mean():.1%} of {len(frame):,} frame pairs; "
        f"not in G1 {not_g1.mean():.2%}",
        flush=True,
    )
    return frame[ok_reason & ok_narrative & ok_known & not_g1].copy()


# ---------------------------------------------------------------- draw


def cell_allocation(allocation: dict[str, int]) -> dict[str, int]:
    """Split the pairs of every stratum equally over the tiers (the first tiers take the remainder)."""
    cells = {}
    for stratum, n in allocation.items():
        base, extra = divmod(n, len(TIERS))
        for i, tier in enumerate(TIERS):
            cells[f"{stratum}|{tier}"] = base + (1 if i < extra else 0)
    return cells


def draw(frame: pd.DataFrame, plan: GoldSetPlan, full_cell_sizes: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw the pairs cell by cell, at most one per recall event and per report, and shuffle them.

    Returns the drawn pairs with weight and neutral id, and the table of the sampling cells.
    """
    rng = random.Random(plan.seed)
    picked: list[pd.Series] = []
    used_events: set[str] = set()
    used_reports: set[str] = set()
    cells = []
    for cell, n in cell_allocation(plan.allocation).items():
        pool = frame[frame.cell == cell]
        order = list(range(len(pool)))
        rng.shuffle(order)
        drawn: list[pd.Series] = []
        for i in order:
            pair = pool.iloc[i]
            if pair.res_event_number in used_events or pair.mdr_report_key in used_reports:
                continue
            drawn.append(pair)
            used_events.add(pair.res_event_number)
            used_reports.add(pair.mdr_report_key)
            if len(drawn) == n:
                break
        assert len(drawn) == n, f"cell {cell}: only {len(drawn)} of {n} drawable"
        picked += drawn
        cells.append(
            {
                "cell": cell,
                "N_frame": len(pool),
                "N_full": int(full_cell_sizes.get(cell, 0)),
                "n": n,
                "weight": len(pool) / n,
            }
        )
    pairs = pd.DataFrame(picked).reset_index(drop=True)
    cell_table = pd.DataFrame(cells)
    pairs["weight"] = pairs.cell.map(dict(zip(cell_table.cell, cell_table.weight)))
    order = list(range(len(pairs)))
    rng.shuffle(order)
    pairs = pairs.iloc[order].reset_index(drop=True)
    pairs["gid"] = [f"{plan.prefix}{i + 1:03d}" for i in range(len(pairs))]
    return pairs, cell_table


def assert_redraw_matches_key(plan: GoldSetPlan, pairs: pd.DataFrame) -> None:
    """Check that the redraw reproduces the key (the draw is deterministic: seed, frozen verdict files)."""
    key = pd.read_csv(plan.path("key.csv"), dtype=str, keep_default_na=False)
    same = list(key.gid) == list(pairs.gid) and list(key.pair_id) == list(pairs.pair_id)
    assert same, "redraw differs from the key: booklet not rebuilt"
    print(f"redraw matches {plan.name}_key.csv ({len(key)} pairs)", flush=True)


# ---------------------------------------------------------------- render (copy of 08 pair_block, render v1.0)


def rows_of_reports(file_name: str, columns: list[str], reports: set[str]) -> pd.DataFrame:
    """Read the rows of the given reports from a big table, one row per report."""
    chunks = pd.read_csv(CAND / file_name, dtype=str, keep_default_na=False, usecols=columns, chunksize=CHUNK_ROWS)
    return pd.concat(chunk[chunk.mdr_report_key.isin(reports)] for chunk in chunks).drop_duplicates("mdr_report_key")


def load_evidence(pairs: pd.DataFrame, recalls: RecallsByEvent) -> Evidence:
    """Read the narratives and the identifiers of the drawn reports."""
    reports = set(pairs.mdr_report_key)
    narratives = rows_of_reports("narratives_core_t1t3.csv.gz", ["mdr_report_key", "event_type", "narrative"], reports)
    narratives["narrative"] = narratives.narrative.str.replace(REDACTION, " ", regex=True).str.slice(0, NARRATIVE_CHARS)
    index_rows = rows_of_reports(
        "index_rows_core_t1t3.csv.gz",
        [
            "mdr_report_key",
            "date_received",
            "product_code",
            "pma_pmn",
            "udi",
            "mfr",
            "brand",
            "model",
            "catalog",
            "lot",
        ],
        reports,
    )
    return Evidence(narratives.set_index("mdr_report_key"), index_rows.set_index("mdr_report_key"), recalls)


def known_entry(event: str, recalls: RecallsByEvent, short: bool = False) -> KnownRecall:
    """Describe one earlier recall as the models saw it (short: id, date and product only)."""
    product_rows = recalls.get(event, [])
    longest: Record = max(product_rows, key=lambda row: len(row.get("reason_for_recall") or "")) if product_rows else {}
    return {
        "id": event,
        "init": longest.get("event_date_initiated", ""),
        "firm": longest.get("recalling_firm", ""),
        "short": short,
        "product": (longest.get("product_description") or "")[: 120 if short else 200],
        "reason": "" if short else (longest.get("reason_for_recall") or "")[:400],
    }


def pair_fields(pair: Any, evidence: Evidence) -> PairFields:  # noqa: ANN401
    """Everything the models saw for one pair, as fields (same cuts as 08 render v1.0)."""
    event = build_event(evidence.recalls[pair.res_event_number])
    report = pair.mdr_report_key
    index_row = evidence.index_rows.loc[report] if report in evidence.index_rows.index else None
    narrative = evidence.narratives.loc[report] if report in evidence.narratives.index else None

    def identifier(column: str) -> str:
        return index_row[column] if index_row is not None and column in index_row.index else ""

    known = [event_id for event_id in (pair.known_recalls or "").split(";") if event_id]
    return {
        "recall_firm": event["firm"],
        "recall_codes": ";".join(sorted(event["codes"])),
        "recall_product": event["product_description"][:PRODUCT_CHARS],
        "recall_code_info": event["code_info"][:CODE_INFO_CHARS],
        "recall_reason": event["reason"][:REASON_CHARS],
        **{f"report_{column}": identifier(column) for column in REPORT_FIELDS},
        "report_event_type": narrative["event_type"] if narrative is not None else "",
        "report_narrative": narrative["narrative"] if narrative is not None else "",
        "known": [
            known_entry(event_id, evidence.recalls, short=i >= KNOWN_FULL_MAX) for i, event_id in enumerate(known)
        ],
    }


def pair_block(fields: PairFields, label: str) -> str:
    """The prompt text of 08 pair_block (render v1.0), rebuilt from the fields."""
    known_text = (
        "".join(
            f"    - recall {known['id']} | initiated {known['init']} | firm {known['firm']}"
            + (
                f" | product: {known['product']}\n"
                if known["short"]
                else f"\n      product: {known['product']}\n      reason: {known['reason']}\n"
            )
            for known in fields["known"]
        )
        or "    none\n"
    )
    return (
        f"=== PAIR {label} ===\n"
        f"RECALL: firm={fields['recall_firm']} | product codes={fields['recall_codes']}\n"
        f"  product: {fields['recall_product']}\n"
        f"  lot/model codes: {fields['recall_code_info']}\n"
        f"  reason for recall: {fields['recall_reason']}\n"
        f"REPORT: received {fields['report_date_received']} | manufacturer={fields['report_mfr']} "
        f"| brand={fields['report_brand']} | model={fields['report_model']} | catalog={fields['report_catalog']} "
        f"| lot={fields['report_lot']} | UDI={fields['report_udi']} | premarket={fields['report_pma_pmn']} "
        f"| product code={fields['report_product_code']} | event type={fields['report_event_type']}\n"
        f"  narrative: {fields['report_narrative']}\n"
        f"  KNOWN EARLIER RECALLS of this device at the report date:\n{known_text}"
    )


def render(pairs: pd.DataFrame, evidence: Evidence) -> None:
    """Add to every drawn pair its fields and the exact text the models saw."""
    fields_per_pair = [pair_fields(pair, evidence) for pair in pairs.itertuples(index=False)]
    pairs["fields"] = fields_per_pair  # pyright: ignore[reportArgumentType, reportCallIssue]
    pairs["rendered"] = [pair_block(fields, gid) for fields, gid in zip(pairs.fields, pairs.gid)]
    assert all(fields["report_narrative"].strip() for fields in pairs.fields), "a drawn pair has no narrative"


# ---------------------------------------------------------------- codebook and booklet


def assert_wording_frozen() -> None:
    """Check that the four questions are, word for word, the ones of the frozen prompt in 08."""
    source = (ROOT / "scripts" / "linking" / "08_llm_judge.py").read_text(encoding="utf-8")
    for block in (Q1, Q2, Q3, Q4):
        assert block in source, f"codebook drifted from the frozen prompt in 08: {block[:40]}"


def codebook_text(plan: GoldSetPlan) -> str:
    """Return the codebook: the instructions and the four questions."""
    return INTRO.replace("{SET}", plan.name) + "\n\n" + "\n\n".join((Q1, Q2, Q3, Q4))


def val(text: object) -> str:
    """Escape a value for the booklet; an empty one is shown as 'none'."""
    return escape(str(text)) if str(text).strip() else "<span class='empty'>none</span>"


def fmt_day(day: object) -> str:
    """Write a day YYYYMMDD as YYYY-MM-DD; anything else stays as it is."""
    text = str(day)
    return f"{text[:4]}-{text[4:6]}-{text[6:8]}" if len(text) == 8 and text.isdigit() else text


def label_line(question: str) -> str:
    """List the labels of a question in one line."""
    return "<p class='labels'>" + " · ".join(LABELS[question]) + "</p>"


def answer_select(gid: str, question: str, options: list[str]) -> str:
    """Answer drop-down: only the labels the judges could give, nothing preselected."""
    choices = "".join(f"<option value='{escape(option)}'>{escape(option)}</option>" for option in options)
    return (
        f"<label class='ans'>Your answer {question.upper()}: "
        f"<select class='a' data-gid='{gid}' data-q='{question}'>"
        f"<option value=''>choose ...</option>{choices}</select></label>"
    )


def known_cards(known_recalls: list[KnownRecall]) -> str:
    """Render the earlier recalls of a pair as cards; the older, short ones folded away."""
    full = [known for known in known_recalls if not known["short"]]
    short = [known for known in known_recalls if known["short"]]
    cards = "".join(
        f"<div class='kn'><b>{escape(known['id'])}</b> · initiated {escape(known['init'])} · "
        f"{escape(known['firm'])}<br>"
        f"<span class='muted'>product:</span> {escape(known['product'])}<br>"
        f"<span class='r'><span class='muted'>reason:</span> {escape(known['reason'])}</span></div>"
        for known in full
    )
    if short:
        cards += (
            f"<details><summary>{len(short)} older earlier recalls (id, date, product only)</summary>"
            + "".join(
                f"<div class='kn'><b>{escape(known['id'])}</b> · initiated {escape(known['init'])} · "
                f"{escape(known['firm'])} · {escape(known['product'])}</div>"
                for known in short
            )
            + "</details>"
        )
    return cards


def pair_html(gid: str, fields: PairFields, position: int, total: int, prefix: str) -> str:
    """Render one pair of the booklet, laid out by question."""
    previous_link = f"<a href='#{prefix}{position - 1:03d}'>&larr; prev</a>" if position > 1 else ""
    next_link = f"<a href='#{prefix}{position + 1:03d}'>next &rarr;</a>" if position < total else ""
    code_info = fields["recall_code_info"]
    if len(code_info) <= 160:
        code_cell = val(code_info)
    else:
        folded = f"<details><summary>full list</summary>{escape(code_info)}</details>"
        code_cell = f"{escape(code_info[:160])} ...{folded}"
    report_ids = "<br>".join(
        f"<span class='muted'>{name}:</span> {val(fields['report_' + column])}"
        for name, column in (("model", "model"), ("catalog", "catalog"), ("lot", "lot"), ("UDI", "udi"))
    )
    rows = [
        ("Firm / manufacturer", val(fields["recall_firm"]), val(fields["report_mfr"])),
        ("Product code", val(fields["recall_codes"]), val(fields["report_product_code"])),
        ("Product / brand", val(fields["recall_product"]), val(fields["report_brand"])),
        ("Model, catalog, lot, UDI", code_cell, report_ids),
        ("Premarket number", "<span class='empty'>not shown</span>", val(fields["report_pma_pmn"])),
    ]
    cards = known_cards(fields["known"])
    return f"""
<div class='pair' id='{gid}'>
 <div class='pair-head'><h2>{gid} <span class='muted' style='font-size:.9rem'>({position} of {total})</span></h2><span class='links'>{previous_link}{next_link}<a href='#top'>top</a></span></div>
 <div class='q'><h3>Q2 problem: does the report describe the recalled failure?</h3>{label_line("Q2 problem_match")}
  <div class='cols'>
   <div class='box rc'><div class='tag'>RECALL · reason for recall</div><div class='text'>{val(fields["recall_reason"])}</div></div>
   <div class='box rp'><div class='tag'>REPORT · narrative</div><div class='muted' style='font-size:.8rem'>received {escape(fmt_day(fields["report_date_received"]))} · event type {val(fields["report_event_type"])}</div><div class='text'>{val(fields["report_narrative"])}</div></div>
  </div>{answer_select(gid, "q2", LABELS["Q2 problem_match"])}</div>
 <div class='q'><h3>Q1 device: is the report about the recalled device?</h3>{label_line("Q1 device_match")}
  <table class='ids'><tr><th class='f'></th><th class='rc'>RECALL</th><th class='rp'>REPORT</th></tr>
  {"".join(f"<tr><th class='f'>{name}</th><td class='rc'>{recall_cell}</td><td class='rp'>{report_cell}</td></tr>" for name, recall_cell, report_cell in rows)}</table>
  {answer_select(gid, "q1", LABELS["Q1 device_match"])}</div>
 <div class='q'><h3>Q3 earlier recalls of this device at the report date ({len(fields["known"])}): does the report describe one of them?</h3>
  <p class='labels'>recall id · NONE · UNCLEAR</p>{cards or "<span class='empty'>none listed</span>"}
  {answer_select(gid, "q3", [known["id"] for known in fields["known"]] + ["NONE", "UNCLEAR"])}</div>
 <div class='q'><h3>Q4 recall response: was the report filed because of a recall?</h3>{label_line("Q4 recall_response")}
  <p class='muted' style='font-size:.85rem;margin:0'>Answer from the narrative above.</p>{answer_select(gid, "q4", LABELS["Q4 recall_response"])}</div>
 <div class='q'><label class='ans note'>Note (optional): <textarea class='a' data-gid='{gid}' data-q='note' rows='2'></textarea></label></div>
</div>"""  # noqa: E501


def question_card(block: str, label_key: str) -> str:
    """One codebook question as a card: question line + label/definition table (wording verbatim from 08)."""
    lines = block.split("\n")
    head, rest = lines[0], lines[1:]
    number, _, question = head.partition(" - ")
    matches = (re.match(r"\s+([A-Z_]+)\s+(.*)", line) for line in rest)
    definitions = [match.groups() for match in matches if match]
    if not definitions:  # Q3/Q4: the question runs over several lines and carries its labels in the text
        text = " ".join([question] + [line.strip() for line in rest])
        answer = f"<p class='labels'>Answer: {escape(label_key)}</p>"
        return f"<div class='qcard'><h4>{escape(number)}</h4><p>{escape(text)}</p>{answer}</div>"
    table_rows = "".join(
        f"<tr><td><code>{escape(label)}</code></td><td>{escape(definition)}</td></tr>"
        for label, definition in definitions
    )
    body = "<table class='defs'>" + table_rows + "</table>"
    return f"<div class='qcard'><h4>{escape(number)}</h4><p class='qq'>{escape(question)}</p>{body}</div>"


def intro_html(n_pairs: int) -> str:
    """Render the instructions at the top of the booklet."""
    return f"""
<div class='intro'>
 <h2>What you are doing</h2>
 <p>Each of the {n_pairs} items pairs an FDA medical-device <span class='chip rc'>RECALL</span> with an FDA adverse-event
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
 <div class='qgrid'>{question_card(Q2, "")}{question_card(Q1, "")}{question_card(Q3, "recall id · NONE · UNCLEAR")}{question_card(Q4, "YES · NO · UNCLEAR")}</div>
</div>"""  # noqa: E501


def booklet_html(pairs: pd.DataFrame, plan: GoldSetPlan) -> str:
    """Render the booklet for annotators: codebook, navigation, one block per pair, the save script."""
    n_pairs = plan.n_pairs
    parts = [
        f"<!doctype html><meta charset='utf-8'><title>Gold standard: {n_pairs} pairs</title>"
        f"<style>{CSS}{INTRO_CSS}</style>",
        "<a id='top'></a>" + BAR + "<h1>Gold standard: recall and report pairs</h1>",
        intro_html(n_pairs),
        "<h2 style='font-size:1rem;margin-top:1.5rem'>Pairs</h2>",
        "<p class='nav'>" + "".join(f"<a href='#{gid}'>{gid}</a>" for gid in pairs.gid) + "</p>",
    ]
    for question in (Q1, Q2):  # every label line of Q1/Q2 must have become a table row
        assert question_card(question, "").count("<tr>") == len(question.split("\n")) - 1, "codebook label parse"
    parts += [
        pair_html(gid, fields, i + 1, len(pairs), plan.prefix)
        for i, (gid, fields) in enumerate(zip(pairs.gid, pairs.fields))
    ]
    parts.append(JS)
    return "\n".join(parts)


def write_annotator_zip(plan: GoldSetPlan) -> None:
    """Pack booklet and codebook under neutral names, so annotators cannot tell which set they hold."""
    with zipfile.ZipFile(plan.folder / "goldset_for_annotators.zip", "w", zipfile.ZIP_DEFLATED) as package:
        for source, neutral_name in ANNOTATOR_PACKAGE:
            package.write(plan.path(source), neutral_name)


# ---------------------------------------------------------------- private files of the organiser


def overview_rows(pairs: pd.DataFrame, cells: pd.DataFrame, plan: GoldSetPlan) -> list[str]:
    """Render the table rows of the private overview: the drawn pairs by stratum, with the models' verdicts."""
    overview = pairs.assign(
        firm=[fields["recall_firm"] for fields in pairs.fields],
        product=[fields["recall_product"][:70] for fields in pairs.fields],
        months=(pairs.days_before_recall.astype(float) / 30.44).round(1),
        cls=pairs["class"],
    )
    overview["s_order"] = overview.stratum.map({stratum: i for i, stratum in enumerate(GROUPS)})
    overview = overview.sort_values(["s_order", "tier", "gid"])

    def short(label: str) -> str:
        return SHORT_LABELS.get(label, label)

    rows = []
    pair: Any  # a row of the overview; its columns are read as attributes
    for _, group in overview.groupby("s_order", sort=True):
        stratum = group.stratum.iloc[0]
        in_frame = int(cells[cells.cell.str.startswith(stratum + "|")].N_frame.sum())
        rows.append(
            f"<tr class='g'><td colspan='12'>{escape(GROUPS[stratum])} <span class='muted'>({len(group)} pairs; "
            f"{in_frame:,} in the frame)</span></td></tr>"
        )
        for pair in group.itertuples(index=False):
            rows.append(
                f"<tr><td><a href='{plan.name}_pairs.html#{pair.gid}'>{pair.gid}</a></td>"
                f"<td>{pair.tier} <span class='muted'>{pair.subtier}</span></td>"
                f"<td>{escape(pair.cls)}</td><td>{pair.n_known}</td><td>{pair.months}</td>"
                f"<td>{escape(pair.firm)}</td><td>{escape(pair.product)}</td>"
                f"<td>{short(pair.problem_match_qwen)} / {short(pair.problem_match_gemma)}</td>"
                f"<td>{short(pair.device_match_qwen)} / {short(pair.device_match_gemma)}</td>"
                f"<td>{pair.known_recall_qwen} / {pair.known_recall_gemma}</td>"
                f"<td>{pair.recall_response_qwen} / {pair.recall_response_gemma}</td>"
                f"<td>{pair.weight:,.0f}</td></tr>"
            )
    return rows


def overview_html(plan: GoldSetPlan, rows_html: list[str], frame_size: int, population_size: int) -> str:
    """Render the private overview page."""
    return f"""<!doctype html><meta charset='utf-8'><title>{plan.name.upper()} overview (PRIVATE)</title>
<style>body{{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:1.5rem;color:#222}} .muted{{color:#888}}
table{{border-collapse:collapse;font-size:.82rem}} td,th{{padding:.25rem .5rem;border-bottom:1px solid #eee;text-align:left;vertical-align:top}}
th{{position:sticky;top:0;background:#fff}} tr.g td{{background:#eef2f7;font-weight:700;padding-top:.6rem}}</style>
<h1 style='font-size:1.3rem'>{plan.name.upper()} overview: which pair is which <span style='color:#b00'>(PRIVATE, contains model verdicts)</span></h1>
<p class='muted'>Drawn {date.today().isoformat()}, seed {plan.seed}, frame {frame_size:,} of {population_size:,} pairs judged by both models.
Columns: tier (sub-tier), recall class, earlier recalls listed, months the report came before the recall, recall firm and product,
then Qwen / Gemma verdicts for Q2 problem, Q1 device, Q3 earlier recall, Q4 recall response, and the sampling weight (pairs in the population per drawn pair).</p>
<table><tr><th>pair</th><th>tier</th><th>class</th><th>earlier</th><th>months</th><th>recall firm</th><th>recall product</th>
<th>Q2 Qwen / Gemma</th><th>Q1 Qwen / Gemma</th><th>Q3 Qwen / Gemma</th><th>Q4 Qwen / Gemma</th><th>weight</th></tr>{"".join(rows_html)}</table>"""  # noqa: E501


def write_private_files(
    pairs: pd.DataFrame, cells: pd.DataFrame, plan: GoldSetPlan, frame_size: int, population_size: int
) -> None:
    """Write the exact model view, the key, the overview and the table of sampling cells."""
    plan.path("pairs_as_prompt.txt").write_text("\n".join(pairs.rendered), encoding="utf-8")  # for the record
    verdict_columns = [f"{column}_{model}" for model in MODELS for column in VERDICT_COLUMNS]
    pairs[KEY_COLUMNS + verdict_columns].to_csv(plan.path("key.csv"), index=False)
    rows_html = overview_rows(pairs, cells, plan)
    plan.path("overview_PRIVATE.html").write_text(
        overview_html(plan, rows_html, frame_size, population_size), encoding="utf-8"
    )
    cells["frame_pairs"] = frame_size
    cells["population_pairs"] = population_size
    cells["drawn_on"] = date.today().isoformat()
    cells["seed"] = plan.seed
    cells.to_csv(plan.path("cells.csv"), index=False)


def print_summary(pairs: pd.DataFrame, cells: pd.DataFrame, plan: GoldSetPlan) -> None:
    """Print the sampling cells and what was drawn."""
    attributed = (pairs.known_recall_qwen != "NONE") | (pairs.known_recall_gemma != "NONE")
    rendered_chars = pairs.rendered.str.len()
    print(cells[["cell", "N_frame", "n", "weight"]].to_string(index=False))
    print("\nstratum x tier\n", pd.crosstab(pairs.stratum, pairs.tier, margins=True))
    print("\nclass\n", pairs["class"].value_counts().to_dict(), "\nhistory\n", pairs.history.value_counts().to_dict())
    print("\nQ3 attributed by either model:", int(attributed.sum()))
    print("rendered length chars: median", int(rendered_chars.median()), "max", int(rendered_chars.max()))
    print(f"-> {plan.folder}")


def main() -> None:
    """Draw the set (or redo the draw), render it, and write the booklet and the private files."""
    plan = parse_plan()
    stop_unless_allowed(plan)
    frame, population_size = load_frame()
    assign_strata(frame, load_initiation_days())
    full_cell_sizes = frame.cell.value_counts()
    recalls, _ = load_recalls()
    if plan.name == "g2":
        frame = readable_only(frame, recalls)
    pairs, cells = draw(frame, plan, full_cell_sizes)
    if plan.rebuild:
        assert_redraw_matches_key(plan, pairs)
    render(pairs, load_evidence(pairs, recalls))
    assert_wording_frozen()

    plan.folder.mkdir(parents=True, exist_ok=True)
    if plan.rebuild:  # the annotator-facing texts change, the key / weights / overview stay as drawn
        print("rebuild: writing only the booklet, the codebook and the annotator zip", flush=True)
    plan.path("codebook.txt").write_text(codebook_text(plan) + "\n", encoding="utf-8")
    plan.path("pairs.html").write_text(booklet_html(pairs, plan), encoding="utf-8")
    if plan.rebuild:
        write_annotator_zip(plan)
        sys.exit(f"rebuilt {plan.path('pairs.html')} and goldset_for_annotators.zip (key, cells, overview unchanged)")
    write_private_files(pairs, cells, plan, len(frame), population_size)
    write_annotator_zip(plan)
    print_summary(pairs, cells, plan)


if __name__ == "__main__":
    main()
