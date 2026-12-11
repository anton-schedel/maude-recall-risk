#!/usr/bin/env python3
"""Claude Opus 5.5 as a third reader on selected core_t1t3 pairs (supervisor, 2026-11-22: "a higher intelligence where the
two judges are not sure"). Same instruction (prompt hash 77bec19babb6) and the same pair text as the judges (render
v1.0, copied from 13 / 08), one pair per request, effort high, Message Batches API (half price).
Only the problem question decides a hit, so the sets are defined on problem_match: "same" = SAME_PROBLEM; pairs where a
judge names an earlier recall (echo) cannot become a hit and are left out.

Sets (distinct prompts = rep_id; seed 20261122):
  A tiebreak   every pair with exactly one judge "same" of the recalls WITHOUT a confirmed warning (decides whether the
               recall gains its first warning: strict 48.6% -> at most lenient 56.8%)
  B confirm    1,000 random recalls WITH a confirmed warning, up to 3 random confirmed pairs each (does a warning
               survive the stronger reader? a lower bound, because of the cap of 3)
  C1 / C2 / C3 random pairs: 1,000 both "same", 1,000 exactly one "same", 500 neither (pair-level rates)
A pair can be in several sets; it is sent once.

Usage: .venv/bin/python scripts/linking/16_opus_adjudicate.py build | submit | collect            (first batch)
       .venv/bin/python scripts/linking/16_opus_adjudicate.py followup | submit t1t3_b2 | collect t1t3_b2   (set B2: up to 20
       further confirmed pairs for the set-B recalls whose first pairs Opus did not confirm)
       .venv/bin/python scripts/linking/16_opus_adjudicate.py queue | next_batch <n pairs> <tag>    (all remaining pairs with
       one judge "same", by priority; next_batch cuts the next API batch from the queue)
       .venv/bin/python scripts/linking/16_opus_adjudicate.py cli <n pairs> [workers=4]             (the same queue from its
       end through the `claude` CLI on the subscription; resumable, appends to opus_t1t3_cli.jsonl)
       .venv/bin/python scripts/linking/16_opus_adjudicate.py rescue | submit t1t3_b3 | collect t1t3_b3     (set B3: one-judge-same
       pairs of the set-B recalls that keep no confirmed pair)
Output: data/linking/opus/ (requests_<tag>.jsonl, sets_<tag>.csv, batch_id_<tag>.txt, opus_<tag>.jsonl)."""
import hashlib
import json
import re
import sys
import types

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from rules import LINK, ROOT, build_event, load_env, load_recalls  # noqa: E402

MODEL, EFFORT, MAX_TOKENS, SEED = "claude-opus-5-5", "high", 16000, 20261122
CAND, OUT = LINK / "candidates", LINK / "opus"
TAG = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] in ("submit", "collect") else "t1t3"          # t1t3 = first batch, t1t3_b2 = follow-up of set B
FIELDS = ["pair_id", "device_match", "problem_match", "known_recall", "recall_response", "confidence"]
MODELS = {"q": "qwen3_8_flash_next_awq_int4", "g": "gemma_4_31b_it"}
KNOWN_FULL_MAX = 15


def judge_instruction():
    src = (ROOT / "scripts" / "linking" / "08_llm_judge.py").read_text()
    a, b = src.index('INSTR = """You are auditing'), src.index("if args.set in PAIR_SETS and not args.dry_run:\n    print(")
    ns = {"re": re, "hashlib": hashlib, "PAIR_SETS": {"core_t1t3"}, "COMPACT_FIELDS": FIELDS,
          "args": types.SimpleNamespace(set="core_t1t3", dry_run=False, output_format="compact")}
    exec(compile(src[a:b], "08_llm_judge.py", "exec"), ns)
    assert ns["PROMPT_HASH"] == "77bec19babb6", ns["PROMPT_HASH"]
    return ns["INSTR"]


def verdicts(tag):
    rows = []
    with open(CAND / f"judge_results_core_t1t3__{tag}__compact.jsonl") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return pd.DataFrame(rows).drop_duplicates("pair_id", keep="last")[["pair_id", "problem_match", "known_recall"]]


def renderer(pairs):
    """-> function(row, label) giving the prompt text of 08 pair_block (render v1.0), for the given sample rows."""
    keys = set(pairs.mdr_report_key)
    narr = pd.concat(c[c.mdr_report_key.isin(keys)] for c in pd.read_csv(
        CAND / "narratives_core_t1t3.csv.gz", dtype=str, keep_default_na=False,
        usecols=["mdr_report_key", "event_type", "narrative"], chunksize=500_000)).drop_duplicates("mdr_report_key")
    narr["narrative"] = narr.narrative.str.replace(r"\(B\)\(\d\)", " ", regex=True).str.slice(0, 6000)
    narr = narr.set_index("mdr_report_key")
    cols = ["date_received", "mfr", "brand", "model", "catalog", "lot", "udi", "pma_pmn", "product_code"]
    rows = pd.concat(c[c.mdr_report_key.isin(keys)] for c in pd.read_csv(
        CAND / "index_rows_core_t1t3.csv.gz", dtype=str, keep_default_na=False, usecols=["mdr_report_key", *cols],
        chunksize=500_000)).drop_duplicates("mdr_report_key").set_index("mdr_report_key")
    by_event, _ = load_recalls()

    def known_entry(ev, short):
        rs = by_event.get(ev, [])
        r = max(rs, key=lambda x: len(x.get("reason_for_recall") or "")) if rs else {}
        head = f"    - recall {ev} | initiated {r.get('event_date_initiated', '')} | firm {r.get('recalling_firm', '')}"
        prod = (r.get("product_description") or "")[:120 if short else 200]
        return head + (f" | product: {prod}\n" if short else f"\n      product: {prod}\n      reason: {(r.get('reason_for_recall') or '')[:400]}\n")

    def block(r, label):
        e = build_event(by_event[r.res_event_number])
        row = rows.loc[r.mdr_report_key] if r.mdr_report_key in rows.index else None
        n = narr.loc[r.mdr_report_key] if r.mdr_report_key in narr.index else None
        g = {c: (row[c] if row is not None else "") for c in cols}
        known = [k for k in (r.known_recalls or "").split(";") if k]
        ktxt = "".join(known_entry(k, i >= KNOWN_FULL_MAX) for i, k in enumerate(known)) or "    none\n"
        return (f"=== PAIR {label} ===\n"
                f"RECALL: firm={e['firm']} | product codes={';'.join(sorted(e['codes']))}\n"
                f"  product: {e['product_description'][:600]}\n"
                f"  lot/model codes: {e['code_info'][:400]}\n"
                f"  reason for recall: {e['reason'][:2500]}\n"
                f"REPORT: received {g['date_received']} | manufacturer={g['mfr']} | brand={g['brand']} | model={g['model']} | catalog={g['catalog']} "
                f"| lot={g['lot']} | UDI={g['udi']} | premarket={g['pma_pmn']} | product code={g['product_code']} | event type={n['event_type'] if n is not None else ''}\n"
                f"  narrative: {n['narrative'] if n is not None else ''}\n"
                f"  KNOWN EARLIER RECALLS of this device at the report date:\n{ktxt}")
    return block


def build():
    OUT.mkdir(exist_ok=True)
    V = verdicts(MODELS["q"]).merge(verdicts(MODELS["g"]), on="pair_id", suffixes=("_q", "_g")).rename(columns={"pair_id": "rep_id"})
    named = lambda s: s.fillna("").astype(str).str.match(r"\d")
    sq, sg = V.problem_match_q == "SAME_PROBLEM", V.problem_match_g == "SAME_PROBLEM"
    V["echo"] = named(V.known_recall_q) | named(V.known_recall_g)
    V["grp"] = np.select([sq & sg, sq ^ sg], ["both", "one"], "neither")
    V = V[~V.echo]
    S = pd.read_csv(CAND / "judge_sample_core_t1t3.csv.gz", dtype=str, keep_default_na=False)
    D = pd.read_parquet(CAND / "judge_dups_core_t1t3.parquet")[["pair_id", "rep_id"]]
    P = D.merge(V[["rep_id", "grp"]], on="rep_id").merge(S[["pair_id", "res_event_number"]], on="pair_id")
    warned = set(P.res_event_number[P.grp == "both"])
    rng = np.random.default_rng(SEED)
    sets = {}
    sets["A"] = set(P[(P.grp == "one") & ~P.res_event_number.isin(warned)].rep_id)
    ev = rng.choice(sorted(warned), 1000, replace=False)
    pb = P[(P.grp == "both") & P.res_event_number.isin(set(ev))].drop_duplicates(["res_event_number", "rep_id"])
    pb = pb.iloc[rng.permutation(len(pb))].groupby("res_event_number").head(3)
    sets["B"] = set(pb.rep_id)
    for nm, grp, n in (("C1", "both", 1000), ("C2", "one", 1000), ("C3", "neither", 500)):
        sets[nm] = set(rng.choice(np.sort(V.rep_id[V.grp == grp].values), n, replace=False))
    reps = sorted(set().union(*sets.values()))
    rows = S[S.pair_id.isin(set(reps))].set_index("pair_id").loc[reps].reset_index()
    block, instr = renderer(rows), judge_instruction()
    # control: the rendering reproduces the G1 booklet text (the exact model view written by 13)
    K = pd.read_csv(ROOT / "data" / "gold" / "g1" / "g1_key.csv", dtype=str, keep_default_na=False)
    g1 = S[S.pair_id.isin(set(K.pair_id))].set_index("pair_id").loc[K.pair_id].reset_index()
    bg = renderer(g1)
    ref = re.split(r"(?m)^(?==== PAIR G\d{3} ===)", (ROOT / "data" / "gold" / "g1" / "g1_pairs_as_prompt.txt").read_text(encoding="utf-8"))
    ref = {re.match(r"=== PAIR (G\d{3}) ===", p).group(1): p.rstrip("\n") for p in ref if p.startswith("=== PAIR")}
    bad = [gid for r, gid in zip(g1.itertuples(index=False), K.gid) if bg(r, gid).rstrip("\n") != ref[gid]]
    assert not bad, f"rendering differs from the G1 booklet for {bad[:5]}"
    with open(OUT / "requests_t1t3.jsonl", "w") as fh:
        for r in rows.itertuples(index=False):
            fh.write(json.dumps({"custom_id": r.pair_id, "prompt": instr + "\n" + block(r, r.pair_id)}) + "\n")
    M = pd.DataFrame({"rep_id": reps}).merge(V[["rep_id", "grp", "problem_match_q", "problem_match_g"]], on="rep_id")
    for nm, s in sets.items():
        M[nm] = M.rep_id.isin(s)
    M = M.merge(rows[["pair_id", "res_event_number", "tier", "class"]].rename(columns={"pair_id": "rep_id"}), on="rep_id")
    M.to_csv(OUT / "sets_t1t3.csv", index=False)
    L = pd.Series([len(json.loads(l)["prompt"]) for l in open(OUT / "requests_t1t3.jsonl")])
    print("rendering control on the 100 G1 pairs: identical")
    print({k: len(v) for k, v in sets.items()}, "| distinct requests", len(reps), "| recalls in A", M[M.A].res_event_number.nunique(),
          "| recalls in B", M[M.B].res_event_number.nunique())
    print(f"prompt chars: mean {L.mean():,.0f}, max {L.max():,}; cost estimate at the G1 rate ($0.0083 per pair, batch): ${0.0083 * len(reps):.0f}")


def followup(cap=20):
    """Set B2: for the sampled recalls of set B whose (up to 3) sent pairs Opus did not confirm, up to `cap` further
    confirmed pairs each, so that "keeps a warning" is less of a lower bound."""
    R = pd.DataFrame([json.loads(l) for l in open(OUT / "opus_t1t3.jsonl")])
    R["hit"] = R.answer.map(lambda a: isinstance(a, dict) and a.get("problem_match") == "SAME_PROBLEM" and not str(a.get("known_recall") or "")[:1].isdigit())
    M = pd.read_csv(OUT / "sets_t1t3.csv", dtype={"res_event_number": str}).merge(R[["rep_id", "hit"]], on="rep_id")
    keep = M[M.B].groupby("res_event_number").hit.any()
    lost = set(keep.index[~keep])
    V = verdicts(MODELS["q"]).merge(verdicts(MODELS["g"]), on="pair_id", suffixes=("_q", "_g")).rename(columns={"pair_id": "rep_id"})
    named = lambda s: s.fillna("").astype(str).str.match(r"\d")
    V = V[(V.problem_match_q == "SAME_PROBLEM") & (V.problem_match_g == "SAME_PROBLEM") & ~(named(V.known_recall_q) | named(V.known_recall_g))]
    S = pd.read_csv(CAND / "judge_sample_core_t1t3.csv.gz", dtype=str, keep_default_na=False)
    D = pd.read_parquet(CAND / "judge_dups_core_t1t3.parquet")[["pair_id", "rep_id"]]
    P = D.merge(V[["rep_id"]], on="rep_id").merge(S[["pair_id", "res_event_number"]], on="pair_id")
    P = P[P.res_event_number.isin(lost) & ~P.rep_id.isin(set(R.rep_id))].drop_duplicates(["res_event_number", "rep_id"]).sort_values("rep_id")
    P = P.iloc[np.random.default_rng(SEED + 1).permutation(len(P))].groupby("res_event_number").head(cap)
    reps = sorted(set(P.rep_id))
    rows = S[S.pair_id.isin(set(reps))].set_index("pair_id").loc[reps].reset_index()
    block, instr = renderer(rows), judge_instruction()
    with open(OUT / "requests_t1t3_b2.jsonl", "w") as fh:
        for r in rows.itertuples(index=False):
            fh.write(json.dumps({"custom_id": r.pair_id, "prompt": instr + "\n" + block(r, r.pair_id)}) + "\n")
    P[["rep_id", "res_event_number"]].to_csv(OUT / "sets_t1t3_b2.csv", index=False)
    print(f"set B: {len(lost)} recalls without an Opus-confirmed pair, {P.res_event_number.nunique()} of them have further confirmed pairs; "
          f"requests {len(reps)} (cap {cap} per recall)")


def rescue(cap=20):
    """Set B3: for the sampled recalls of set B that keep no Opus-confirmed pair after B and B2, up to `cap` of their
    one-judge-same pairs, so that the sample's "recall has a warning under Opus" also counts warnings on conflicting pairs."""
    hit = lambda a: isinstance(a, dict) and a.get("problem_match") == "SAME_PROBLEM" and not str(a.get("known_recall") or "")[:1].isdigit()   # a stored answer can be None (unparsed reply)
    R = pd.concat([pd.DataFrame([json.loads(l) for l in open(OUT / f"opus_{t}.jsonl")]) for t in ("t1t3", "t1t3_b2")])
    R["hit"] = R.answer.map(hit)
    M = pd.read_csv(OUT / "sets_t1t3.csv", dtype={"res_event_number": str})
    B = pd.concat([M[M.B][["rep_id", "res_event_number"]], pd.read_csv(OUT / "sets_t1t3_b2.csv", dtype={"res_event_number": str})]).merge(R[["rep_id", "hit"]], on="rep_id")
    keep = B.groupby("res_event_number").hit.any()
    lost = set(keep.index[~keep])
    V = verdicts(MODELS["q"]).merge(verdicts(MODELS["g"]), on="pair_id", suffixes=("_q", "_g")).rename(columns={"pair_id": "rep_id"})
    named = lambda s: s.fillna("").astype(str).str.match(r"\d")
    V = V[((V.problem_match_q == "SAME_PROBLEM") ^ (V.problem_match_g == "SAME_PROBLEM")) & ~(named(V.known_recall_q) | named(V.known_recall_g))]
    S = pd.read_csv(CAND / "judge_sample_core_t1t3.csv.gz", dtype=str, keep_default_na=False)
    D = pd.read_parquet(CAND / "judge_dups_core_t1t3.parquet")[["pair_id", "rep_id"]]
    P = D.merge(V[["rep_id"]], on="rep_id").merge(S[["pair_id", "res_event_number"]], on="pair_id")
    P = P[P.res_event_number.isin(lost) & ~P.rep_id.isin(set(R.rep_id))].drop_duplicates(["res_event_number", "rep_id"]).sort_values("rep_id")
    P = P.iloc[np.random.default_rng(SEED + 2).permutation(len(P))].groupby("res_event_number").head(cap)
    reps = sorted(set(P.rep_id))
    rows = S[S.pair_id.isin(set(reps))].set_index("pair_id").loc[reps].reset_index()
    block, instr = renderer(rows), judge_instruction()
    with open(OUT / "requests_t1t3_b3.jsonl", "w") as fh:
        for r in rows.itertuples(index=False):
            fh.write(json.dumps({"custom_id": r.pair_id, "prompt": instr + "\n" + block(r, r.pair_id)}) + "\n")
    P[["rep_id", "res_event_number"]].to_csv(OUT / "sets_t1t3_b3.csv", index=False)
    print(f"set B: {len(lost)} recalls without an Opus-confirmed pair, {P.res_event_number.nunique()} have unread one-judge-same pairs; requests {len(reps)} (cap {cap})")


# ---------------------------------------------------------------- all remaining one-judge-same pairs (author, 2026-11-22)
def already_sent():
    """rep_ids in any submitted batch or answered through the CLI."""
    done = set()
    for f in OUT.glob("sets_*.csv"):
        done |= set(pd.read_csv(f, usecols=["rep_id"]).rep_id)
    if (OUT / "opus_t1t3_cli.jsonl").exists():
        done |= {json.loads(l)["rep_id"] for l in open(OUT / "opus_t1t3_cli.jsonl")}
    return done


def queue():
    """Priority order of every one-judge-same pair (no earlier recall named) not yet sent: (1) dated before the recall's
    earliest confirmed warning (can move a lead time), (2) Class I recalls, (3) the rest; random inside a group."""
    V = verdicts(MODELS["q"]).merge(verdicts(MODELS["g"]), on="pair_id", suffixes=("_q", "_g")).rename(columns={"pair_id": "rep_id"})
    named = lambda s: s.fillna("").astype(str).str.match(r"\d")
    sq, sg = V.problem_match_q == "SAME_PROBLEM", V.problem_match_g == "SAME_PROBLEM"
    V["grp"] = np.select([sq & sg, sq ^ sg], ["both", "one"], "neither")
    V = V[~(named(V.known_recall_q) | named(V.known_recall_g)) & (V.grp != "neither")]
    S = pd.read_csv(CAND / "judge_sample_core_t1t3.csv.gz", dtype=str, keep_default_na=False, usecols=["pair_id", "res_event_number", "class", "days_before_recall"])
    D = pd.read_parquet(CAND / "judge_dups_core_t1t3.parquet")[["pair_id", "rep_id"]]
    P = D.merge(V[["rep_id", "grp"]], on="rep_id").merge(S, on="pair_id")
    P["d"] = pd.to_numeric(P.days_before_recall, errors="coerce")
    first = P[P.grp == "both"].groupby("res_event_number").d.max().rename("first_conf")
    one = P[P.grp == "one"].merge(first, on="res_event_number", how="left")
    one["prio"] = np.select([one.d > one.first_conf, one["class"] == "Class I"], [1, 2], 3)
    Q = one.groupby("rep_id").prio.min().reset_index()
    Q = Q[~Q.rep_id.isin(already_sent())].sort_values("rep_id")
    Q = Q.iloc[np.random.default_rng(SEED + 3).permutation(len(Q))].sort_values("prio", kind="stable").reset_index(drop=True)
    Q.to_csv(OUT / "queue_t1t3.csv", index=False)
    print("queue:", len(Q), "pairs;", Q.prio.value_counts().sort_index().to_dict())


def _render(reps):
    S = pd.read_csv(CAND / "judge_sample_core_t1t3.csv.gz", dtype=str, keep_default_na=False)
    rows = S[S.pair_id.isin(set(reps))].set_index("pair_id").loc[reps].reset_index()
    block, instr = renderer(rows), judge_instruction()
    return [(r.pair_id, instr + "\n" + block(r, r.pair_id)) for r in rows.itertuples(index=False)]


def take(n, from_end=False):
    Q = pd.read_csv(OUT / "queue_t1t3.csv")
    Q = Q[~Q.rep_id.isin(already_sent())]
    return list((Q.tail(n) if from_end else Q.head(n)).rep_id)


def next_batch():
    """`next_batch N TAG`: the next N pairs of the queue as a batch request file (then `submit TAG`, `collect TAG`)."""
    global TAG
    n, TAG = int(sys.argv[2]), sys.argv[3]
    reps = take(n)
    with open(OUT / f"requests_{TAG}.jsonl", "w") as fh:
        for cid, prompt in _render(reps):
            fh.write(json.dumps({"custom_id": cid, "prompt": prompt}) + "\n")
    pd.DataFrame({"rep_id": reps}).to_csv(OUT / f"sets_{TAG}.csv", index=False)
    print(f"{TAG}: {len(reps)} requests written; estimate ${0.0073 * len(reps):.0f}")


def cli():
    """`cli N [WORKERS]`: N pairs from the END of the queue through the local `claude` CLI on the user's subscription
    (bare model call as in 14: neutral system prompt, no tools, effort high). Resumable; stops on repeated failures."""
    import subprocess, tempfile, threading, time
    from concurrent.futures import ThreadPoolExecutor
    n, workers = int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4
    todo = _render(take(n, from_end=True))
    cwd, lock, fails, t0 = tempfile.mkdtemp(prefix="opus_cli_"), threading.Lock(), [0], time.time()
    cmd = ["claude", "-p", "--model", MODEL, "--effort", EFFORT, "--output-format", "json", "--tools", "",
           "--system-prompt", "Follow the user's instructions exactly.", "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence"]

    def one(item):
        if fails[0] >= 8:
            return
        cid, prompt = item
        try:
            o = json.loads(subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=600, cwd=cwd).stdout)
        except Exception as e:
            o = {"is_error": True, "result": repr(e)[:300]}
        if o.get("is_error"):
            with lock:
                fails[0] += 1
            print(cid, "FAILED:", str(o.get("result"))[:160], flush=True)
            return
        text = o.get("result") or ""
        rec = {"rep_id": cid, "type": "succeeded", "model": MODEL, "effort": EFFORT, "provider": "cli", "stop_reason": o.get("stop_reason"),
               "answer": parse(text) if o.get("stop_reason") == "end_turn" else None, "raw": text, "usage": o.get("usage"),
               "models": list((o.get("modelUsage") or {}).keys()), "cost_usd_equiv": o.get("total_cost_usd")}
        with lock, open(OUT / "opus_t1t3_cli.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    recs = [json.loads(l) for l in open(OUT / "opus_t1t3_cli.jsonl")] if (OUT / "opus_t1t3_cli.jsonl").exists() else []
    print(f"cli: asked {len(todo)}, failures {fails[0]}, {time.time() - t0:.0f} s ({(time.time() - t0) / max(len(todo), 1):.1f} s per pair at {workers} workers); "
          f"file holds {len(recs)} answers, models {sorted({m for r in recs for m in r['models']})}, cost equivalent ${sum(r.get('cost_usd_equiv') or 0 for r in recs):.2f}")


def client():
    import anthropic
    load_env()
    return anthropic.Anthropic(max_retries=4)


def submit():
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    if (OUT / f"batch_id_{TAG}.txt").exists():
        sys.exit(f"already submitted: {(OUT / f'batch_id_{TAG}.txt').read_text().strip()} (collect it, or delete batch_id.txt on purpose)")
    reqs = [json.loads(l) for l in open(OUT / f"requests_{TAG}.jsonl")]
    b = client().messages.batches.create(requests=[Request(custom_id=q["custom_id"], params=MessageCreateParamsNonStreaming(
        model=MODEL, max_tokens=MAX_TOKENS, output_config={"effort": EFFORT}, messages=[{"role": "user", "content": q["prompt"]}])) for q in reqs])
    (OUT / f"batch_id_{TAG}.txt").write_text(b.id + "\n")
    print("submitted", len(reqs), "requests:", b.processing_status)


def parse(text):
    m = re.search(r"\[.*\]", text, flags=re.S)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    a = arr[0] if arr and isinstance(arr[0], (list, dict)) else arr
    d = dict(zip(FIELDS, a)) if isinstance(a, list) else a
    return {k: (str(d.get(k)).strip() if d.get(k) is not None else None) for k in FIELDS}


def collect():
    c, bid = client(), (OUT / f"batch_id_{TAG}.txt").read_text().strip()
    b = c.messages.batches.retrieve(bid)
    print("status", b.processing_status, b.request_counts)
    if b.processing_status != "ended":
        return
    n = tin = tout = 0
    with open(OUT / f"opus_{TAG}.jsonl", "w") as fh:
        for res in c.messages.batches.results(bid):
            rec = {"rep_id": res.custom_id, "type": res.result.type, "model": MODEL, "effort": EFFORT}
            if res.result.type == "succeeded":
                m = res.result.message
                text = "".join(x.text for x in m.content if x.type == "text")
                rec.update(stop_reason=m.stop_reason, answer=parse(text) if m.stop_reason == "end_turn" else None, raw=text,
                           input_tokens=m.usage.input_tokens, output_tokens=m.usage.output_tokens)
                tin += m.usage.input_tokens; tout += m.usage.output_tokens
            fh.write(json.dumps(rec) + "\n"); n += 1
    print(f"{n} results; input {tin:,}, output {tout:,} tokens; cost at the batch price ${(tin * 2 + tout * 10) / 1e6:.2f}")


if __name__ == "__main__":
    {"build": build, "followup": followup, "rescue": rescue, "queue": queue, "next_batch": next_batch, "cli": cli, "submit": submit, "collect": collect}[sys.argv[1]]()
