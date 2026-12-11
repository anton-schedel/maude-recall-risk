#!/usr/bin/env python3
"""LLM judge for report-recall pairs (Morpheus Qwen/Gemma; the stratified set was judged by Claude Haiku via the `claude` CLI).

Draws a stratified random sample of report-recall pairs from the sampled
identifier pools (scores.csv.gz): N pairs per sub-tier (udi, token, catmodel, brand,
premarket, fei, gs1, name, code), at most 2 pairs per recall event so no
single big pool dominates. The judge sees the recall (firm, product description,
lot/model codes, reason) and the report (manufacturer, brand, model, catalog,
lot, UDI, product code, narrative) - NOT the similarity score - and answers two
separate questions:

  device_match : SAME_PRODUCT | SAME_FAMILY | SAME_FIRM_OTHER_PRODUCT | DIFFERENT_FIRM | UNCLEAR
                 (is the report about the recalled device?  <- what the identifier tier claims)
  problem_match: SAME_PROBLEM | RELATED_PROBLEM | UNRELATED | UNCLEAR
                 (does the report describe the failure the recall is about?  <- what the
                  semantic layer / LLM gate has to decide)

Providers (--provider): `claude` = local `claude` CLI (-p, JSON output); `morpheus` = TUM CIT
Morpheus, OpenAI-compatible chat endpoint (MORPHEUS_API_KEY in .env; models e.g.
cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4, google/gemma-4-31B-it; thinking disabled). Resumable;
with --provider morpheus the result/state files carry a model tag so two models can run side by side.

Sets (--set):
  ''                 stratified 60 pairs per sub-tier from the sampled pools (precision of the filter)
  repeat_recalls     EVENT-level echo design step E2 (docs/echo-attribution-2026-09-13.md): every
                     (follow-up recall B, earlier same-firm+code recall A within 36 m) pair; the judge
                     compares the two recall reasons -> is B a repeat/expansion of A's problem?
  first_recall_all   ALL T1-T4 pairs of first-recall events (most specific tier per pair) WITH the echo
                     design step E3: each pair also lists the recalls of the report's device that were
                     already initiated at the report's receipt date (from the exposure table 04
                     DIRECTION=post and the id links of 11 section F), and the judge answers two more
                     questions: known_recall (which known recall's problem the report describes, or NONE)
                     and recall_response (was the report filed because of a recall). Sample file holds
                     keys only; texts are joined at run time (narratives_/index_rows_first_recall_all).
  core_t1t3          THE RUN (supervisor 2026-09-23: "start with tier 1-3"): ALL T1-T3 pairs of ALL recall events
                     (most specific tier per pair, capped candidate table), same four questions as
                     first_recall_all. v1.0 rules: reports that NAME an earlier recall (correction number /
                     text, 11 section F) are excluded (decided by the manufacturer, used as the reader's echo
                     test set instead); known-recall list = every earlier recall of the device within the
                     60-month look-back, newest first, uncapped (entries beyond 15 shortened to id/date/product);
                     narrative shown in full (safety limit 6,000 chars); recall reason up to 2,500 chars;
                     identical prompts (same recall, narrative text, brand/model/catalog/code, known list)
                     are judged ONCE, twins recorded in judge_dups_<set>.parquet (09 expands them).
                     Build: --dry-run writes judge_sample_ + keys_core_t1t3.parquet -> 04 KEYS=... OUT=narratives_core_t1t3.csv.gz,
                     06 KEYS=... OUT=index_rows_core_t1t3.csv.gz. Prompt hash printed at start and stored in the state file.
  core_t4            T4 as its own set (2026-10-22, author: full run, cut to a sample if it shows no signal): every pair
                     whose MOST SPECIFIC tier is T4 (subtiers name/fei/gs1 and the v7 cross-code xcatmodel), i.e. no pair
                     already in core_t1t3; same prompt v1.0, same named-echo exclusion, same twin dedup. Pair ids 'b...'.
                     The run order (shuffle + round-robin over events) makes any stopping point a per-event random sample.

Outputs: data/linking/semantic/judge_sample.csv, judge_results.jsonl (stratified);
         data/linking/candidates/judge_{sample,results,state}_<set>[__<modeltag>].*
Run: .venv/bin/python scripts/linking/08_llm_judge.py [--n-per-subtier 60] [--workers 5] [--dry-run]
     .venv/bin/python scripts/linking/08_llm_judge.py --set repeat_recalls --provider morpheus \
         --model cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4 --workers 8 --batch 6
Throughput dry run (methodology D7; Morpheus is the only rate limit, no documented quota, no rate-limit headers):
     .venv/bin/python scripts/linking/08_llm_judge.py --set first_recall_all --provider morpheus \
         --model cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4,google/gemma-4-31B-it \
         --bench 12x8,24x8,8x16,16x4,32x8,12x16 --bench-minutes 20 --bench-hours 48
     -> data/linking/morpheus/throughput_bench.jsonl (per window: pairs/h per model, latency p50/p90, tokens per pair,
        failures, timestamp); the judged pairs are kept as normal results.
"""
import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rules import LINK, SEM, SUBTIERS, build_event, load_env, load_recalls, pair_subtiers, prior_recalls  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n-per-subtier", type=int, default=60)
ap.add_argument("--workers", type=int, default=5)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--provider", default="claude", choices=["claude", "morpheus"])
ap.add_argument("--model", default="", help="default: claude-haiku-4-5-20251001 (claude) / cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4 (morpheus)")
ap.add_argument("--dry-run", action="store_true", help="build the sample only")
ap.add_argument("--limit", type=int, default=0, help="judge at most N not-yet-judged pairs (smoke test), 0 = all")
ap.add_argument("--set", default="", help="'' | repeat_recalls | first_recall_all | core_t1t3 | core_t4 (see module docstring)")
ap.add_argument("--bench", default="", help="throughput dry run: cycle through worker x batch settings, e.g. '12x8,24x8,12x16,32x4'; "
                                            "each setting runs --bench-minutes on real pairs (results are kept), stats per window -> "
                                            "data/linking/morpheus/throughput_bench.jsonl")
ap.add_argument("--bench-minutes", type=int, default=20, help="minutes per bench window")
ap.add_argument("--bench-hours", type=float, default=48, help="total bench duration (cycles the settings until then)")
ap.add_argument("--output-format", default="verbose", choices=["verbose", "compact"],
                help="verbose = one JSON object per pair incl. a <= 25-word rationale (~100 completion tokens/pair); compact = one "
                     "positional array per pair, no keys, no rationale (throughput test 2026-09-23). Compact results go to a "
                     "separate file (suffix __compact) so verdicts of both formats can be compared on the same pairs.")
args = ap.parse_args()
if not args.model:
    args.model = "claude-haiku-4-5-20251001" if args.provider == "claude" else "cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4"
# --model a,b (morpheus only): several models in ONE process - texts are loaded once, every batch is sent to each
# model, results go to one file per model. Halves memory versus one process per model.
MODELS = [m.strip() for m in args.model.split(",") if m.strip()] if args.provider == "morpheus" else [args.model]


def model_tag(m):
    return "" if args.provider == "claude" else "__" + re.sub(r"[^A-Za-z0-9]+", "_", m.split("/")[-1]).strip("_").lower()


MODEL_TAG = model_tag(MODELS[0]) if len(MODELS) == 1 else "__multi"
MORPHEUS_URL = "https://morpheus.cit.tum.de/api/chat/completions"
if args.provider == "morpheus":
    import os
    import requests
    load_env()
    MORPHEUS_KEY = os.environ.get("MORPHEUS_API_KEY") or sys.exit("MORPHEUS_API_KEY missing in .env")

if args.set:
    SET_DIR = LINK / "candidates"
    SAMPLE = SET_DIR / f"judge_sample_{args.set}.csv.gz"
    RESULTS = SET_DIR / f"judge_results_{args.set}{MODEL_TAG}.jsonl"
    STATE = SET_DIR / f"judge_state_{args.set}{MODEL_TAG}.json"
    NARR = SET_DIR / f"narratives_{args.set}.csv.gz"
    ROWS = SET_DIR / f"index_rows_{args.set}.csv.gz"
else:
    SAMPLE = SEM / "judge_sample.csv"
    RESULTS = SEM / "judge_results.jsonl"
    STATE = SEM / "judge_state.json"
    NARR = SEM / "narratives.csv.gz"
    ROWS = SEM / "pool_index_rows.csv.gz"
if args.output_format == "compact":
    RESULTS = RESULTS.with_name(RESULTS.name.replace(".jsonl", "__compact.jsonl"))
    STATE = STATE.with_name(STATE.name.replace(".json", "__compact.json"))
PAIR_SETS = ("first_recall_all", "core_t1t3", "core_t4")   # report-recall pair sets with the four E3 questions, texts joined at run time
# field order of the compact (positional) answer; the parser maps it back to the verbose object
COMPACT_FIELDS = (["pair_id", "device_match", "problem_match", "known_recall", "recall_response", "confidence"] if args.set in PAIR_SETS
                  else ["pair_id", "relation", "expansion", "confidence"] if args.set == "repeat_recalls"
                  else ["pair_id", "device_match", "problem_match", "confidence"])


def normalize(arr):
    """Answers may be objects (verbose) or positional arrays (compact); return objects."""
    return [dict(zip(COMPACT_FIELDS, a)) if isinstance(a, list) else a for a in arr if isinstance(a, (dict, list))]

# ---------------------------------------------------------------- 1. sample
if SAMPLE.exists():
    sample = pd.read_csv(SAMPLE, dtype=str, keep_default_na=False)
    print(f"reusing sample {SAMPLE} ({len(sample)} pairs)")
elif args.set == "repeat_recalls":
    # E2: one row per (follow-up recall B, prior recall A of the same firm + product code, A initiated in the
    # 36 months before B). Recall-level texts only; the judge never sees reports here.
    import gzip
    with gzip.open(LINK / "event_keys.json.gz", "rt", encoding="utf-8") as fh:
        KEYS = json.load(fh)
    pr = prior_recalls(KEYS).sort_values(["ev", "init_p"], ascending=[True, False]).reset_index(drop=True)
    by_event, _ = load_recalls()

    def ev_fields(ev, prefix):
        rs = by_event[ev]
        r = max(rs, key=lambda x: len(x.get("reason_for_recall") or ""))
        return {f"{prefix}_firm": r.get("recalling_firm", ""), f"{prefix}_init": r.get("event_date_initiated", ""),
                f"{prefix}_class": KEYS[ev].get("class", ""), f"{prefix}_codes": ";".join(sorted(KEYS[ev]["codes"])),
                f"{prefix}_product": (max((x.get("product_description") or "" for x in rs), key=len))[:500],
                f"{prefix}_reason": (r.get("reason_for_recall") or "")[:1200],
                f"{prefix}_root_cause": r.get("root_cause_description", "") or "",
                f"{prefix}_n_products": len(rs)}
    rows = []
    for i, p in enumerate(pr.itertuples(index=False)):
        d = {"pair_id": f"r{i:06d}", "res_event_number": p.ev, "prior": p.ev_p, "months_between": round((p.init - p.init_p) / 30.44, 1)}
        d.update(ev_fields(p.ev, "B")); d.update(ev_fields(p.ev_p, "A"))
        rows.append(d)
    sample = pd.DataFrame(rows)
    sample.to_csv(SAMPLE, index=False)
    print(f"set repeat_recalls: {len(sample):,} (B, prior A) pairs over {sample.res_event_number.nunique():,} follow-up events -> {SAMPLE}")
elif args.set in PAIR_SETS:
    # E3 pair set: keys + known-recall lists only (texts joined at run time, see TEXT-AT-RUNTIME below)
    import gzip
    from rules import first_recall_events
    with gzip.open(LINK / "event_keys.json.gz", "rt", encoding="utf-8") as fh:
        KEYS = json.load(fh)
    C = pd.read_parquet(LINK / "candidates" / "candidate_table.parquet")
    if args.set == "first_recall_all":
        first = first_recall_events(KEYS)
        C = C[C.res_event_number.isin(first) & C.tier.isin(["T1", "T2", "T3", "T4"])]
    elif args.set == "core_t1t3":   # every recall event, tiers T1-T3 (T4 incl. xcatmodel is its own set core_t4)
        C = C[C.tier.isin(["T1", "T2", "T3"])]
    C = C.sort_values(["tier", "subtier"]).drop_duplicates(["res_event_number", "mdr_report_key"])   # most specific tier per pair
    if args.set == "core_t4":   # pairs whose most specific tier is T4; pairs also reached by T1-T3 are in core_t1t3
        C = C[C.tier == "T4"]
    C["subtier"] = C.subtier.astype(str)
    sample = C[["res_event_number", "tier", "subtier", "mdr_report_key", "day", "days_before_recall", "class"]].reset_index(drop=True)
    keyset = set(sample.mdr_report_key)
    # reports without a usable event description are dropped (same rule as the T1 set). For a NEW set the narratives do
    # not exist yet (04 needs this build's keys first): then the filter is applied at run time instead (see TEXT-AT-RUNTIME).
    n0 = len(sample)
    if NARR.exists():
        narr_len = pd.read_csv(NARR, dtype=str, keep_default_na=False, usecols=["mdr_report_key", "narrative"])
        narr_len = narr_len.drop_duplicates("mdr_report_key")
        ok = set(narr_len.mdr_report_key[narr_len.narrative.str.replace(r"\(B\)\(\d\)", " ", regex=True).str.strip().str.len() >= 20])
        sample = sample[sample.mdr_report_key.isin(ok)]
        del narr_len
    else:
        print(f"  {NARR.name} not there yet: narrative filter deferred to run time; fetch with 04 KEYS=keys_{args.set}.parquet", flush=True)
    # known recalls at receipt: exposure table (identifier-matched recalls initiated on/before the report's day)
    # plus recalls the report names by id (11 section F, relation 'echo'); B itself excluded
    EXP = pd.read_parquet(LINK / "candidates" / "exposure_table.parquet", columns=["res_event_number", "mdr_report_key", "day"])
    EXP = EXP[EXP.mdr_report_key.isin(keyset)].drop_duplicates(["res_event_number", "mdr_report_key"])
    EXP["init"] = EXP.res_event_number.map(lambda e: KEYS.get(e, {}).get("init", 10**9))
    LNK = pd.read_parquet(LINK / "report_recall_links.parquet", columns=["mdr_report_key", "res_event_number", "init", "relation"])
    LNK = LNK[LNK.mdr_report_key.isin(keyset) & (LNK.relation == "echo")].drop_duplicates(["res_event_number", "mdr_report_key"])
    n_named = 0
    if args.set in ("core_t1t3", "core_t4"):
        # v1.0: a report that NAMES an earlier recall (initiated on/before its receipt) is decided echo by the manufacturer
        # -> out of the warning population; kept aside as the reader's echo test set (methodology D1/D5)
        nm = LNK.merge(sample[["mdr_report_key", "day"]].drop_duplicates("mdr_report_key"), on="mdr_report_key")
        named = set(nm.mdr_report_key[nm.init <= nm.day])
        n_named = int(sample.mdr_report_key.isin(named).sum())
        sample = sample[~sample.mdr_report_key.isin(named)]
        keyset = set(sample.mdr_report_key)
        EXP = EXP[EXP.mdr_report_key.isin(keyset)]
        LNK = LNK[LNK.mdr_report_key.isin(keyset)]
    known = pd.concat([EXP[["mdr_report_key", "res_event_number", "init"]], LNK[["mdr_report_key", "res_event_number", "init"]]]).drop_duplicates(["mdr_report_key", "res_event_number"])
    known = known.sort_values("init", ascending=False)
    known_map = known.groupby("mdr_report_key").apply(lambda g: list(zip(g.res_event_number, g.init))).to_dict()
    linked_map = LNK.groupby("mdr_report_key").res_event_number.apply(set).to_dict()
    # v1.0 (2026-09-23): the known-recall list is UNCAPPED within the 60-month look-back (the old cap of 6 was the p90 of
    # 2026-09-13 and cut 9% of the reports with recall history on the v7 exposure table); newest first
    kn, ln = [], []
    for r in sample.itertuples(index=False):
        lst = [a for a, ia in known_map.get(r.mdr_report_key, []) if ia <= r.day and a != r.res_event_number]
        linked = linked_map.get(r.mdr_report_key, set()) - {r.res_event_number}
        kn.append(";".join(lst)); ln.append(";".join(sorted(linked)))
    sample = sample.assign(known_recalls=kn, linked_recalls=ln)
    sample["pair_id"] = [f"{'b' if args.set == 'core_t4' else 'a'}{i:07d}" for i in range(len(sample))]
    sample.to_csv(SAMPLE, index=False)
    KEYS_OUT = SET_DIR / f"keys_{args.set}.parquet"
    sample[["mdr_report_key"]].drop_duplicates().to_parquet(KEYS_OUT, index=False)
    n_known = sample.known_recalls.map(lambda s: len([k for k in s.split(";") if k]))
    print(f"set {args.set}: {len(sample):,} pairs ({n0 - len(sample) - n_named:,} pairs dropped without narrative, {n_named:,} pairs of named-echo reports excluded) "
          f"over {sample.res_event_number.nunique():,} events, {sample.mdr_report_key.nunique():,} reports; "
          f"pairs with >=1 known recall {float((sample.known_recalls != '').mean()):.1%} (list length p50 {int(n_known[n_known > 0].median()) if (n_known > 0).any() else 0}, "
          f"p90 {int(n_known[n_known > 0].quantile(.9)) if (n_known > 0).any() else 0}, max {int(n_known.max())}), with an id-linked recall {float((sample.linked_recalls != '').mean()):.1%} "
          f"-> {SAMPLE}; report keys -> {KEYS_OUT}", flush=True)
else:
    sc = pd.read_csv(SEM / "scores.csv.gz", dtype={"mdr_report_key": str, "res_event_number": str})
    picks = []
    for sub in SUBTIERS:
        s = sc[sc.subtier == sub].sample(frac=1, random_state=1)
        s = s.groupby("res_event_number").head(2)
        picks.append(s.sample(n=min(args.n_per_subtier, len(s)), random_state=2))
    sample = pd.concat(picks).drop_duplicates(["res_event_number", "mdr_report_key"]).reset_index(drop=True)
    sample["pair_id"] = [f"p{i:04d}" for i in range(len(sample))]

    cov = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
    firm_matches = dict(zip(cov.res_event_number, cov.firm_matches))
    by_event, _ = load_recalls()
    narr = pd.read_csv(SEM / "narratives.csv.gz", dtype=str, keep_default_na=False).drop_duplicates("mdr_report_key").set_index("mdr_report_key")
    rows_idx = pd.read_csv(SEM / "pool_index_rows.csv.gz", dtype=str, keep_default_na=False).set_index("mdr_report_key")
    E = {ev: build_event(by_event[ev], firm_matches.get(ev, "")) for ev in sample.res_event_number.unique()}
    extra = []
    for r in sample.itertuples(index=False):
        e = E[r.res_event_number]
        row = rows_idx.loc[r.mdr_report_key].to_dict() if r.mdr_report_key in rows_idx.index else {}
        n = narr.loc[r.mdr_report_key] if r.mdr_report_key in narr.index else None
        extra.append({"recall_firm": e["firm"], "recall_codes": ";".join(sorted(e["codes"])), "recall_product": e["product_description"][:600],
                      "recall_code_info": e["code_info"], "recall_reason": e["reason"][:1200],
                      "report_mfr": row.get("mfr", ""), "report_brand": row.get("brand", ""), "report_model": row.get("model", ""),
                      "report_catalog": row.get("catalog", ""), "report_lot": row.get("lot", ""), "report_udi": row.get("udi", ""),
                      "report_pma": row.get("pma_pmn", ""), "report_code": row.get("product_code", ""), "report_date": row.get("date_received", ""),
                      "report_event_type": n["event_type"] if n is not None else "",
                      "report_narrative": re.sub(r"\(B\)\(\d\)", " ", n["narrative"] if n is not None else "", flags=re.I)[:1500],
                      "all_subtiers": ";".join(sorted(pair_subtiers(e, row))) if row else ""})
    sample = pd.concat([sample, pd.DataFrame(extra)], axis=1)
    sample = sample[sample.report_narrative.str.len() >= 20]
    sample.to_csv(SAMPLE, index=False)
    print(f"sample: {len(sample)} pairs; per subtier: {sample.subtier.value_counts().to_dict()}")
if args.dry_run:
    sys.exit(0)

# ---------------------------------------------------------------- 2. judge
INSTR = """You are auditing an automatic link between an FDA device RECALL and an FDA MAUDE adverse-event REPORT.
For EACH pair below answer two independent questions.

Q1 device_match - is the report about the recalled device? Use the identifiers (firm, brand, model/catalog, lot, UDI, product description).
  SAME_PRODUCT            the report's device is the recalled product (same model/catalog/UDI or clearly the same named product)
  SAME_FAMILY             same firm and same product family/line, but a different variant/model than the one recalled, or not determinable at model level
  SAME_FIRM_OTHER_PRODUCT same manufacturer (incl. subsidiaries/corporate family), clearly a different product
  DIFFERENT_FIRM          the report's device comes from another manufacturer
  UNCLEAR                 identifiers too sparse to tell

Q2 problem_match - does the report describe the failure the recall is about? Compare the report narrative with the recall reason.
  SAME_PROBLEM     the reported malfunction/injury is the failure mode the recall addresses
  RELATED_PROBLEM  same component or symptom area, plausibly connected, but not clearly the same failure
  UNRELATED        a different problem
  UNCLEAR          narrative too vague

Reply with ONLY a JSON array, one object per pair, in the given order:
[{"pair_id": "...", "device_match": "...", "problem_match": "...", "confidence": 0.0-1.0, "rationale": "<= 25 words"}]
"""


def pair_block(r):
    return (f"=== PAIR {r.pair_id} ===\n"
            f"RECALL: firm={r.recall_firm} | product codes={r.recall_codes}\n"
            f"  product: {r.recall_product}\n"
            f"  lot/model codes: {r.recall_code_info[:400]}\n"
            f"  reason for recall: {r.recall_reason}\n"
            f"REPORT: manufacturer={r.report_mfr} | brand={r.report_brand} | model={r.report_model} | catalog={r.report_catalog} "
            f"| lot={r.report_lot} | UDI={r.report_udi} | premarket={r.report_pma} | product code={r.report_code} | event type={r.report_event_type}\n"
            f"  narrative: {r.report_narrative}\n")


# ---- E2 repeat test: recall B vs its earlier recall A (same firm + product code)
INSTR_REPEAT = """You are auditing FDA medical device recalls. Each pair below shows a LATER recall B and an EARLIER recall A of the same
firm and product category, A initiated before B. Decide whether B addresses the problem A already addressed.

relation:
  SAME_PROBLEM       B is about the same failure mode / root cause as A (a repeat, an expansion to more lots or models,
                     a re-issue, or the same defect recurring), even if worded differently
  RELATED_PROBLEM    same component or symptom area, plausibly connected, but a distinct failure mode
  DIFFERENT_PROBLEM  an unrelated problem with the same or a similar device
  UNCLEAR            reasons too vague to decide

expansion: YES if B's text indicates it extends or re-issues A (additional lots/serials/models, "expanded", "additional",
           "update to previous recall", same correction continued); NO otherwise; UNCLEAR if not determinable.

Reply with ONLY a JSON array, one object per pair, in the given order:
[{"pair_id": "...", "relation": "...", "expansion": "YES|NO|UNCLEAR", "confidence": 0.0-1.0, "rationale": "<= 25 words"}]
"""


def repeat_block(r):
    return (f"=== PAIR {r.pair_id} ===\n"
            f"RECALL B (later): firm={r.B_firm} | initiated {r.B_init} | class {r.B_class} | product codes={r.B_codes}\n"
            f"  product: {r.B_product}\n  reason: {r.B_reason}\n  root cause: {r.B_root_cause}\n"
            f"RECALL A (earlier, {r.months_between} months before): firm={r.A_firm} | initiated {r.A_init} | class {r.A_class}\n"
            f"  product: {r.A_product}\n  reason: {r.A_reason}\n  root cause: {r.A_root_cause}\n")


if args.set == "repeat_recalls":
    INSTR, pair_block = INSTR_REPEAT, repeat_block

# ---- E3: report vs recall B with the recalls KNOWN at the report's receipt date (TEXT-AT-RUNTIME)
INSTR_KNOWN = INSTR.replace("For EACH pair below answer two independent questions.", "For EACH pair below answer four independent questions.").replace(
    'Reply with ONLY a JSON array, one object per pair, in the given order:\n'
    '[{"pair_id": "...", "device_match": "...", "problem_match": "...", "confidence": 0.0-1.0, "rationale": "<= 25 words"}]',
    """Q3 known_recall - each pair also lists the EARLIER recalls of the same device/firm that were already initiated when the report
   was received ("KNOWN EARLIER RECALLS"). Does the report describe the failure mode addressed by one of them?
   Answer with that recall's id, NONE if the reported problem is not the problem of any listed known recall (or none is listed),
   or UNCLEAR if the narrative is too vague to decide. Judge this independently of Q2.

Q4 recall_response - was the report filed as a consequence of a recall/field action (device returned or complaint raised after a
   recall notice, retrospective reporting, mentions of recall/correction/removal/field safety notice)? YES / NO / UNCLEAR.

Reply with ONLY a JSON array, one object per pair, in the given order:
[{"pair_id": "...", "device_match": "...", "problem_match": "...", "known_recall": "<id>|NONE|UNCLEAR", "recall_response": "YES|NO|UNCLEAR", "confidence": 0.0-1.0, "rationale": "<= 25 words"}]""")
assert "Q3 known_recall" in INSTR_KNOWN

if args.set in PAIR_SETS and not args.dry_run:
    INSTR = INSTR_KNOWN
if args.output_format == "compact":
    # same questions and labels, only the answer shape changes: positional arrays, no keys, no rationale
    INSTR, n_sub = re.subn(r"Reply with ONLY a JSON array, one object per pair.*\Z",
                           "Reply with ONLY a JSON array, one inner array per pair, in the given order, no keys, no explanations:\n"
                           "[[" + ", ".join(f'"<{f}>"' if f != "confidence" else "<confidence 0.0-1.0>" for f in COMPACT_FIELDS) + "], ...]\n"
                           "Field order: " + ", ".join(COMPACT_FIELDS) + ". Use exactly the label sets defined above.",
                           INSTR, flags=re.S)
    assert n_sub == 1, "compact format: answer spec not found in the instruction"
# rendering rules are part of the frozen prompt: version them and hash instruction + rendering rules together
RENDER_VERSION = ("render v1.0 (2026-09-23): narrative full text (<= 6000 chars), recall reason <= 2500, lot/model codes <= 400, "
                  "known-recall list uncapped within 60 m, newest first, entries > 15 as id/date/product only")
PROMPT_HASH = hashlib.sha256((INSTR + "\n" + RENDER_VERSION).encode("utf-8")).hexdigest()[:12]
if args.set in PAIR_SETS and not args.dry_run:
    print(f"prompt hash {PROMPT_HASH} | format {args.output_format} | {RENDER_VERSION}", flush=True)
    print("loading texts for run-time rendering ...", flush=True)
    by_event, _ = load_recalls()
    cov = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
    firm_matches = dict(zip(cov.res_event_number, cov.firm_matches))
    E = {ev: build_event(by_event[ev], firm_matches.get(ev, "")) for ev in sample.res_event_number.unique()}
    NARR_S = pd.read_csv(NARR, dtype=str, keep_default_na=False, usecols=["mdr_report_key", "event_type", "narrative"]).drop_duplicates("mdr_report_key")
    NARR_S["narrative"] = NARR_S.narrative.str.replace(r"\(B\)\(\d\)", " ", regex=True).str.slice(0, 6000)   # v1.0: full text (2.7% exceeded the old 1,500 cap; the cut part was the conclusion)
    NARR_S = NARR_S[NARR_S.narrative.str.strip().str.len() >= 20]   # no usable event description -> the pair cannot be judged
    NARR_S = NARR_S.set_index("mdr_report_key")
    n_no_narr = int((~sample.mdr_report_key.isin(NARR_S.index)).sum())
    if n_no_narr:
        sample = sample[sample.mdr_report_key.isin(NARR_S.index)]
        print(f"  {n_no_narr:,} pairs skipped: report without a usable narrative (< 20 chars or not fetched)", flush=True)
    ROWS_DF = pd.read_csv(ROWS, dtype=str, keep_default_na=False,
                          usecols=["mdr_report_key", "date_received", "product_code", "pma_pmn", "udi", "mfr", "brand", "model", "catalog", "lot"]
                          ).drop_duplicates("mdr_report_key").set_index("mdr_report_key")
    KNOWN_TXT, KNOWN_SHORT = {}, {}
    KNOWN_FULL_MAX = 15   # entries beyond the 15 most recent keep id, date and product only (chronic lines like Alaris have up to ~90)

    def known_txt(ev, short=False):
        cache = KNOWN_SHORT if short else KNOWN_TXT
        if ev not in cache:
            rs = by_event.get(ev, [])
            r = max(rs, key=lambda x: len(x.get("reason_for_recall") or "")) if rs else {}
            head = f"    - recall {ev} | initiated {r.get('event_date_initiated', '')} | firm {r.get('recalling_firm', '')}"
            cache[ev] = (head + f" | product: {(r.get('product_description') or '')[:120]}\n" if short else
                         head + f"\n      product: {(r.get('product_description') or '')[:200]}\n      reason: {(r.get('reason_for_recall') or '')[:400]}\n")
        return cache[ev]

    def pair_block(r):  # noqa: F811
        e = E[r.res_event_number]
        row = ROWS_DF.loc[r.mdr_report_key] if r.mdr_report_key in ROWS_DF.index else None
        n = NARR_S.loc[r.mdr_report_key] if r.mdr_report_key in NARR_S.index else None
        g = (lambda c: row[c] if row is not None and c in row.index else "")
        known = [k for k in (r.known_recalls or "").split(";") if k]
        ktxt = ("".join(known_txt(k) for k in known[:KNOWN_FULL_MAX]) +
                ("".join(known_txt(k, short=True) for k in known[KNOWN_FULL_MAX:]) if len(known) > KNOWN_FULL_MAX else "")) if known else "    none\n"
        return (f"=== PAIR {r.pair_id} ===\n"
                f"RECALL: firm={e['firm']} | product codes={';'.join(sorted(e['codes']))}\n"
                f"  product: {e['product_description'][:600]}\n"
                f"  lot/model codes: {e['code_info'][:400]}\n"
                f"  reason for recall: {e['reason'][:2500]}\n"
                f"REPORT: received {g('date_received')} | manufacturer={g('mfr')} | brand={g('brand')} | model={g('model')} | catalog={g('catalog')} "
                f"| lot={g('lot')} | UDI={g('udi')} | premarket={g('pma_pmn')} | product code={g('product_code')} | event type={n['event_type'] if n is not None else ''}\n"
                f"  narrative: {n['narrative'] if n is not None else ''}\n"
                f"  KNOWN EARLIER RECALLS of this device at the report date:\n{ktxt}")
    print(f"  events {len(E):,}, narratives {len(NARR_S):,}, index rows {len(ROWS_DF):,}", flush=True)

LIMIT_PAT = re.compile(r"usage limit|rate limit|limit reached|reached your limit|hit your limit|too many requests|"
                       r"overloaded|429|out of (?:usage|credits)|quota|resets? at|try again", re.I)
EXIT_PAUSED = 75   # usage window exhausted (or the CLI failing repeatedly): stop, keep results, resume later
stop = threading.Event()
consecutive_failures = [0]


def call_morpheus(prompt, batch, model=None):
    """OpenAI-compatible chat call to Morpheus. -> (results, status, meta); meta = latency and token usage of the
    successful call (the bench mode aggregates them)."""
    body = {"model": model or MODELS[0], "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": 400 + 320 * len(batch), "chat_template_kwargs": {"enable_thinking": False}}
    last = ""
    t_call = time.time()
    for attempt in range(3):
        try:
            p = requests.post(MORPHEUS_URL, headers={"Authorization": f"Bearer {MORPHEUS_KEY}"}, json=body, timeout=600)
            if p.status_code == 429:
                time.sleep(30 * (attempt + 1))
                last = "429"
                continue
            if p.status_code != 200:
                last = f"HTTP {p.status_code} {p.text[:200]}"
                time.sleep(5)
                continue
            j = p.json()
            res = j["choices"][0]["message"].get("content") or ""
            m = re.search(r"\[.*\]", res, flags=re.S)
            arr = normalize(json.loads(m.group(0)))
            ids = set(batch.pair_id)
            got = [a for a in arr if a.get("pair_id") in ids]
            if len(got) == len(batch):
                u = j.get("usage") or {}
                return got, "ok", {"latency": time.time() - t_call, "prompt_tokens": u.get("prompt_tokens", 0),
                                   "completion_tokens": u.get("completion_tokens", 0), "attempts": attempt + 1}
            last = f"incomplete {len(got)}/{len(batch)}"
        except Exception as ex:  # noqa: BLE001
            last = str(ex)[:300]
    return [], ("limit" if last == "429" else "failed"), {"latency": time.time() - t_call, "error": last[:120]}


def call(batch, model=None):
    """-> (results, status, meta) with status in {'ok', 'failed', 'limit', 'skipped'}; never raises."""
    if stop.is_set():
        return [], "skipped", {}
    prompt = INSTR + "\n" + "\n".join(pair_block(r) for r in batch.itertuples(index=False))
    if args.provider == "morpheus":
        return call_morpheus(prompt, batch, model)
    cmd = ["claude", "-p", "--model", args.model, "--output-format", "json"]
    last = ""
    for attempt in range(2):
        try:
            p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=300)
            raw = p.stdout.strip()
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                obj = {"result": raw, "is_error": p.returncode != 0}
            res = obj.get("result", "") if isinstance(obj, dict) else str(obj)
            last = (res or "")[:300] + " | " + (p.stderr or "")[:300]
            if (isinstance(obj, dict) and obj.get("is_error")) or p.returncode != 0:
                if LIMIT_PAT.search(last):
                    return [], "limit", {}
                continue
            m = re.search(r"\[.*\]", res, flags=re.S)
            arr = normalize(json.loads(m.group(0)))
            ids = set(batch.pair_id)
            got = [a for a in arr if a.get("pair_id") in ids]
            if len(got) == len(batch):
                return got, "ok", {}
        except Exception as ex:  # noqa: BLE001
            last = str(ex)[:300]
    if LIMIT_PAT.search(last):
        return [], "limit", {}
    return [], "failed", {}


# one result file per model (multi-model runs share the sample and the text tables)
RES_FILE = {m: (RESULTS if len(MODELS) == 1 else RESULTS.with_name(RESULTS.name.replace("__multi", model_tag(m)))) for m in MODELS}
done = {m: ({json.loads(l)["pair_id"] for l in open(RES_FILE[m]) if l.strip()} if RES_FILE[m].exists() else set()) for m in MODELS}
done_all = set.intersection(*done.values()) if MODELS else set()
n_all_pairs = len(sample)
if args.set in PAIR_SETS and not args.bench:
    # v1.0 dedup: pairs whose rendered evidence is identical (same recall, same narrative text, same brand/model/catalog/
    # product code, same known-recall list) get ONE verdict; twins are recorded once in judge_dups_<set>.parquet and
    # expanded by 09. Bulk-filed reports share their text: ~20% of the benchmark pairs (measured 2026-09-23).
    DUPS = SET_DIR / f"judge_dups_{args.set}.parquet"
    if DUPS.exists():
        dups = pd.read_parquet(DUPS)
    else:
        ntxt = NARR_S.narrative.str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
        idf = ROWS_DF[["brand", "model", "catalog", "product_code"]].astype(str).agg("|".join, axis=1)
        key = (sample.res_event_number + "|" + sample.mdr_report_key.map(ntxt).fillna("") + "|" + sample.mdr_report_key.map(idf).fillna("") + "|" + sample.known_recalls.fillna(""))
        h = key.map(lambda s: hashlib.md5(s.encode("utf-8")).hexdigest())
        dups = pd.DataFrame({"pair_id": sample.pair_id.to_numpy(), "rep_id": sample.groupby(h.to_numpy()).pair_id.transform("first").to_numpy()})
        dups.to_parquet(DUPS, index=False)
        del ntxt, idf, key, h
    sample = sample[sample.pair_id.isin(set(dups.rep_id))]
    print(f"dedup: {n_all_pairs:,} pairs -> {len(sample):,} distinct prompts ({1 - len(sample) / n_all_pairs:.1%} judged once via twins; {DUPS.name})", flush=True)
    del dups
todo = sample[~sample.pair_id.isin(done_all)].sample(frac=1, random_state=3)   # shuffle so batches mix events
if args.set:
    # round-robin over events: every event gets its first pairs judged early, so partial results
    # already answer the per-event question (precursor present? how early?) for all events
    todo = todo.assign(_rank=todo.groupby("res_event_number").cumcount()).sort_values(["_rank"], kind="stable").drop(columns="_rank")
if args.limit:
    todo = todo.head(args.limit)
# per model: which todo rows still need THIS model (pairs judged by one model only, e.g. around a pause). Computed ONCE
# as a boolean array. Doing `b.pair_id.isin(done[m])` per batch converted the 500k-entry done set on every call and
# ate ~60 s of single-threaded CPU per chunk after the first resume (throughput 7.2k -> 3.2k pairs/h, found 2026-09-27).
TODO_MASK = {m: (~todo.pair_id.isin(done[m])).to_numpy() if done[m] else None for m in MODELS}
print(f"judging {len(todo):,} pairs over {len(MODELS)} model(s) (already done: " +
      ", ".join(f"{model_tag(m).strip('_') or m}={len(done[m]):,}" for m in MODELS) + ")", flush=True)
state = {"set": args.set or "stratified", "models": MODELS, "total_pairs": int(len(sample)), "total_pairs_incl_twins": int(n_all_pairs),
         "done_pairs": {m: int(len(done[m])) for m in MODELS}, "prompt_hash": PROMPT_HASH, "output_format": args.output_format,
         "render_version": RENDER_VERSION, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "running"}
STATE.write_text(json.dumps(state, indent=1))
ok_pairs = {m: 0 for m in MODELS}
ok_calls = failed_calls = 0
paused = False
outs = {m: open(RES_FILE[m], "a") for m in MODELS}


def run_window(workers, batch, i_start, max_seconds=None):
    """Judge todo[i_start:] with the given worker count and pairs per call; stop at the end of todo, on a pause, or after
    max_seconds (bench window). Batches are sliced lazily (materialising ~300k slices up front cost several GB of RAM);
    submissions go in chunks so a pause does not leave thousands of queued futures spinning.
    -> (next pair index, stats of this window)"""
    global ok_calls, failed_calls, paused
    t_w = time.time()
    w_pairs = {m: 0 for m in MODELS}
    w_calls = w_fail = 0
    w_err = {}
    lat, ptok, ctok = [], 0, 0
    n_b = (len(todo) - i_start + batch - 1) // batch

    def tasks(i0, i1):
        out = []
        for i in range(i0, min(i1, n_b)):
            lo, hi = i_start + i * batch, i_start + (i + 1) * batch
            b = todo.iloc[lo:hi]
            for m in MODELS:
                bb = b[TODO_MASK[m][lo:hi]] if TODO_MASK[m] is not None else b
                if len(bb):
                    out.append((bb, m))
        return out

    chunk = max(1, workers * 4 // len(MODELS))   # batches per chunk (each batch -> one call per model)
    c0 = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        while c0 < n_b and not stop.is_set():
            if max_seconds and time.time() - t_w > max_seconds:
                break
            futs = {ex.submit(call, b, m): (b, m) for b, m in tasks(c0, c0 + chunk)}
            for f in as_completed(futs):
                b, m = futs[f]
                res, status, meta = f.result()
                if status == "ok":
                    ok_calls += 1
                    w_calls += 1
                    ok_pairs[m] += len(res)
                    w_pairs[m] += len(res)
                    consecutive_failures[0] = 0
                    lat.append(meta.get("latency", 0.0))
                    ptok += meta.get("prompt_tokens", 0)
                    ctok += meta.get("completion_tokens", 0)
                    for a in res:
                        outs[m].write(json.dumps(a) + "\n")
                    outs[m].flush()
                elif status in ("failed", "limit"):
                    failed_calls += 1
                    w_fail += 1
                    consecutive_failures[0] += 1
                    err = (meta.get("error") or "?").split(" ")[0][:40]   # timeout / incomplete / HTTP / 429
                    w_err[err] = w_err.get(err, 0) + 1
                    # an explicit limit message, or 3 failures in a row -> pause; results so far are on disk.
                    # In bench mode a failing setting (e.g. batch 24 -> incomplete answers) is a measurement, not a
                    # reason to stop the dry run: only a real limit pauses (bench 2026-09-21 died on 6x24 after 6 h).
                    if status == "limit" or (consecutive_failures[0] >= 3 and not args.bench):
                        stop.set()
                        paused = True
            c0 += chunk
            if (c0 // chunk) % 5 == 0 or stop.is_set():
                el = max(1, time.time() - t_w)
                rate = sum(w_pairs.values()) / len(MODELS) / el          # pairs per hour PER MODEL, this window
                remaining = len(todo) - i_start - sum(w_pairs.values()) / len(MODELS)
                prog = "  ".join(f"{model_tag(m).strip('_') or m} ~{len(done[m]) + ok_pairs[m]:,}" for m in MODELS)
                print(f"  {prog} / {len(sample):,} pairs  ok_calls {ok_calls}  failed {failed_calls}  {rate * 3600:,.0f} pairs/h per model "
                      f"({workers}x{batch})  eta {remaining / max(rate, 1e-6) / 3600:.1f} h", flush=True)
                state.update({"done_pairs": {m: int(len(done[m]) + ok_pairs[m]) for m in MODELS}, "failed_calls": failed_calls,
                              "pairs_per_hour_per_model": round(rate * 3600), "workers": workers, "batch": batch, "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
                STATE.write_text(json.dumps(state, indent=1))
    el = max(1e-6, time.time() - t_w)
    n_w = sum(w_pairs.values())
    lat_s = sorted(lat)
    stats = {"start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_w)), "seconds": round(el), "workers": workers, "batch": batch,
             "models": MODELS, "pairs_per_model": n_w / len(MODELS), "pairs_per_hour_per_model": round(n_w / len(MODELS) / el * 3600),
             "ok_calls": w_calls, "failed_calls": w_fail, "errors": w_err,
             "latency_p50_s": round(lat_s[len(lat_s) // 2], 1) if lat_s else None, "latency_p90_s": round(lat_s[int(len(lat_s) * 0.9)], 1) if lat_s else None,
             "prompt_tokens_per_pair": round(ptok / n_w) if n_w else None, "completion_tokens_per_pair": round(ctok / n_w) if n_w else None}
    return i_start + min(c0, n_b) * batch, stats


if args.bench:
    # throughput dry run: cycle the settings, one window each, until --bench-hours; every window's stats are appended to
    # the bench log with a timestamp, so day/night effects and the worker x batch optimum can be read off afterwards.
    BENCH = [(int(w), int(b)) for w, b in (c.lower().split("x") for c in args.bench.split(","))]
    BENCH_LOG = LINK / "morpheus" / "throughput_bench.jsonl"
    BENCH_LOG.parent.mkdir(parents=True, exist_ok=True)
    i, k, t_end = 0, 0, time.time() + args.bench_hours * 3600
    while i < len(todo) and time.time() < t_end and not stop.is_set():
        w, b = BENCH[k % len(BENCH)]
        k += 1
        i, st = run_window(w, b, i, max_seconds=args.bench_minutes * 60)
        st.update({"set": args.set or "stratified", "output_format": args.output_format})
        with open(BENCH_LOG, "a") as fh:
            fh.write(json.dumps(st) + "\n")
        print(f"BENCH {w}x{b}: {st['pairs_per_hour_per_model']:,} pairs/h per model | latency p50 {st['latency_p50_s']} s p90 {st['latency_p90_s']} s | "
              f"{st['prompt_tokens_per_pair']} prompt + {st['completion_tokens_per_pair']} completion tokens/pair | failed {st['failed_calls']}", flush=True)
else:
    run_window(args.workers, args.batch, 0)
for o in outs.values():
    o.close()

n_done = {m: (len({json.loads(l)["pair_id"] for l in open(RES_FILE[m]) if l.strip()}) if RES_FILE[m].exists() else 0) for m in MODELS}
state.update({"done_pairs": n_done, "failed_calls": failed_calls, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
              "status": "paused_usage_limit" if paused else ("complete" if min(n_done.values()) >= len(sample) else "stopped")})
STATE.write_text(json.dumps(state, indent=1))
if paused:
    print(f"PAUSED (usage limit or repeated failures) at {n_done}/{len(sample):,} pairs; results kept in {list(RES_FILE.values())}", flush=True)
    sys.exit(EXIT_PAUSED)
print(f"DONE {n_done}/{len(sample):,} -> {list(RES_FILE.values())}")
