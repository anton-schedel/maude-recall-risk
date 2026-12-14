#!/usr/bin/env python3
"""Gold standard G1: the 100 pairs answered by a larger model (Claude Sonnet 5.5) before the human annotation, as a
third reference next to Qwen and Gemma (supervisor, 2026-10-28: "how does a bigger model perform first").

Same input as the judges and the humans:
- instruction: the frozen judge instruction of 08_llm_judge.py (core sets, four questions, compact answer format),
  rebuilt from the 08 source and checked against its prompt hash 77bec19babb6; the label definitions are the same text
  the annotators get in the codebook (asserted in 13).
- pairs: g1_pairs_as_prompt.txt, the exact model view written by 13 (render v1.0), under the neutral ids G001-G100.
- prompt = instruction + "\\n" + one pair block (the judges got several pairs per call; one pair per call here).
Differences to the judges, by necessity: Sonnet 5.5 thinks (adaptive thinking, default effort high; it cannot be
switched off) and takes no temperature (sampling parameters are rejected), so it is not deterministic.
No refusal fallback on purpose: an answer from another model would not be a Sonnet answer; refusals are recorded.

Providers (PROVIDER env):
- cli (default): the local `claude` CLI in headless mode on the user's subscription, as 08 did for Haiku, but stripped to
  a bare model call: neutral one-line system prompt instead of the Claude Code prompt, no tools, no settings / hooks /
  MCP, no session persistence, run from an empty directory; effort high (= the API default). `modelUsage` in the CLI
  output records the model that answered. (--bare would be cleaner but accepts only API keys.)
- api: Anthropic SDK with ANTHROPIC_API_KEY from .env.

Output: data/gold/g1/g1_sonnet55.jsonl (one line per pair: gid, parsed answer, raw text, stop reason, usage, models
that answered), resumable.
Usage: [SET=g1|g2] [SMOKE=1] [PROVIDER=cli|api] [WORKERS=4] .venv/bin/python scripts/linking/14_gold_g1_sonnet.py   (SMOKE: 2 pairs)
       .venv/bin/python scripts/linking/14_gold_g1_sonnet.py --compare      (agreement with Qwen / Gemma)"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import types
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from rules import ROOT, load_env  # noqa: E402

MODEL = os.environ.get("MODEL", "claude-sonnet-5-5")     # MODEL=claude-opus-5-5 for the Opus reference (2026-11-22)
SET = os.environ.get("SET", "g1")                         # SET=g2: the 50 pairs of the second gold set (ids H001-H050)
G1 = ROOT / "data" / "gold" / SET
OUT = G1 / {"claude-sonnet-5-5": f"{SET}_sonnet55.jsonl", "claude-opus-5-5": f"{SET}_opus55.jsonl"}[MODEL]
FIELDS = ["pair_id", "device_match", "problem_match", "known_recall", "recall_response", "confidence"]
QS = ["device_match", "problem_match", "known_recall", "recall_response"]


def judge_instruction():
    """The core-set compact instruction of 08, rebuilt from its source; asserts the frozen prompt hash."""
    src = (ROOT / "scripts" / "linking" / "08_llm_judge.py").read_text()
    a, b = src.index('INSTR = """You are auditing'), src.index("if args.set in PAIR_SETS and not args.dry_run:\n    print(")
    ns = {"re": re, "hashlib": hashlib, "PAIR_SETS": {"core_t1t3"}, "COMPACT_FIELDS": FIELDS,
          "args": types.SimpleNamespace(set="core_t1t3", dry_run=False, output_format="compact")}
    exec(compile(src[a:b], "08_llm_judge.py", "exec"), ns)
    assert ns["PROMPT_HASH"] == "77bec19babb6", f"prompt hash {ns['PROMPT_HASH']} differs from the judge run"
    return ns["INSTR"]


def pair_blocks():
    txt = (G1 / f"{SET}_pairs_as_prompt.txt").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^(?==== PAIR [GH]\d{3} ===)", txt)
    blocks = {re.match(r"=== PAIR ([GH]\d{3}) ===", p).group(1): p.rstrip("\n") + "\n" for p in parts if p.startswith("=== PAIR")}
    assert len(blocks) == {"g1": 100, "g2": 50}[SET], len(blocks)
    return blocks


def parse(text):
    """First JSON array in the answer -> dict of the compact fields (same mapping as 08)."""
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


SYSTEM_CLI = "Follow the user's instructions exactly."


def ask_cli(prompt, cwd):
    cmd = ["claude", "-p", "--model", MODEL, "--effort", "high", "--output-format", "json", "--tools", "",
           "--system-prompt", SYSTEM_CLI, "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence"]
    for attempt in range(3):
        try:
            p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=600, cwd=cwd)
            o = json.loads(p.stdout)
        except subprocess.TimeoutExpired:           # one slow call must not end the whole run
            o = {"is_error": True, "result": "timeout after 600 s"}
        except json.JSONDecodeError:
            o = {"is_error": True, "result": (p.stdout + p.stderr)[:500]}
        if not o.get("is_error"):
            return {"raw": o.get("result") or "", "stop_reason": o.get("stop_reason"), "usage": o.get("usage"),
                    "models": list((o.get("modelUsage") or {}).keys()), "cost_usd_equiv": o.get("total_cost_usd")}
    return {"error": str(o.get("result"))[:500]}


def ask_api(prompt, client):
    import anthropic
    try:
        r = client.messages.create(model=MODEL, max_tokens=16000, messages=[{"role": "user", "content": prompt}],
                                   extra_body={"output_config": {"effort": "high"}})     # explicit: the Opus 5.5 default is medium
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError, anthropic.BadRequestError) as e:
        sys.exit(f"{type(e).__name__}: {e.message}")       # not retryable: fix the setup first
    except (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as e:
        return {"error": f"{type(e).__name__} after retries"}
    return {"raw": "".join(b.text for b in r.content if b.type == "text"), "stop_reason": r.stop_reason,
            "stop_details": r.stop_details.to_dict() if getattr(r, "stop_details", None) else None,
            "usage": r.usage.to_dict(), "models": [r.model], "request_id": r._request_id}


def run():
    provider = os.environ.get("PROVIDER", "cli")
    instr, blocks = judge_instruction(), pair_blocks()
    done = {json.loads(l)["gid"] for l in OUT.open()} if OUT.exists() else set()
    todo = [g for g in sorted(blocks) if g not in done][: 2 if os.environ.get("SMOKE") else None]
    print(f"{MODEL} via {provider}: {len(done)} done, {len(todo)} to do", flush=True)
    if provider == "api":
        import anthropic
        load_env()
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("ANTHROPIC_API_KEY missing in .env")
        client = anthropic.Anthropic(max_retries=4)
        ask = lambda p: ask_api(p, client)
    else:
        empty = tempfile.mkdtemp(prefix="g1_cli_")          # no CLAUDE.md, no project memory
        ask = lambda p: ask_cli(p, empty)
    lock = threading.Lock()

    def one(g):
        r = ask(instr + "\n" + blocks[g])
        if "error" in r:
            print(g, "FAILED:", r["error"][:200], "(rerun to resume)", flush=True)
            return
        ans = parse(r["raw"]) if r["stop_reason"] == "end_turn" else None
        rec = {"gid": g, "model": MODEL, "provider": provider, "answer": ans, **r}
        with lock, OUT.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(g, r["stop_reason"], r["models"], {k: ans.get(k) for k in QS} if ans else "UNPARSED", flush=True)

    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "4"))) as ex:
        list(ex.map(one, todo))


def compare():
    import pandas as pd
    K = pd.read_csv(G1 / f"{SET}_key.csv", dtype=str, keep_default_na=False).set_index("gid")
    S = pd.DataFrame([{"gid": d["gid"], **{f"{q}_sonnet": (d["answer"] or {}).get(q) for q in QS}}
                      for d in map(json.loads, OUT.open())]).set_index("gid")
    D = K.join(S, how="inner")
    print(f"pairs with a Sonnet answer: {len(D)} (parsed {D.problem_match_sonnet.notna().sum()})")
    for q in QS:
        qs, gs, ss = D[f"{q}_qwen"], D[f"{q}_gemma"], D[f"{q}_sonnet"].fillna("")
        print(f"\n{q}: agreement Sonnet-Qwen {(ss == qs).mean():.0%}, Sonnet-Gemma {(ss == gs).mean():.0%}, Qwen-Gemma {(qs == gs).mean():.0%}")
        print(pd.crosstab(ss.rename("Sonnet"), [qs.rename("Qwen"), gs.rename("Gemma")]).to_string())
    print("\nSAME_PROBLEM by stratum (Sonnet share):")
    print(D.groupby("stratum").problem_match_sonnet.apply(lambda s: (s == "SAME_PROBLEM").mean()).round(2).to_string())
    recs = [json.loads(l) for l in OUT.open()]
    u = pd.DataFrame([r["usage"] for r in recs])
    print(f"\nmodels that answered: {sorted({m for r in recs for m in r['models']})}; output tokens {u.output_tokens.sum():,}; "
          f"cost equivalent ${sum(r.get('cost_usd_equiv') or 0 for r in recs):.2f}")


if __name__ == "__main__":
    compare() if "--compare" in sys.argv else run()
