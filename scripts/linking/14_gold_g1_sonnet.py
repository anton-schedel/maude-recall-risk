#!/usr/bin/env python3
"""Gold standard G1: the 100 pairs answered by a larger model (Claude Sonnet 5.5) before the human annotation, as a
third reference next to Qwen and Gemma (supervisor, 2026-10-28: "how does a bigger model perform first").

Same input as the judges and the humans:
- instruction: the frozen judge instruction of 08_llm_judge.py (core sets, four questions, compact answer format),
  built by the functions of 08 and checked against its prompt hash 77bec19babb6; the label definitions are the same
  text the annotators get in the codebook (asserted in 13).
- pairs: g1_pairs_as_prompt.txt, the exact model view written by 13 (render v1.0), under the neutral ids G001-G100.
- prompt = instruction + "\\n" + one pair block (the judges got several pairs per call; one pair per call here).
Differences to the judges, by necessity: Sonnet 5.5 thinks (adaptive thinking, default effort high; it cannot be
switched off) and takes no temperature (sampling parameters are rejected), so it is not deterministic.
No refusal fallback on purpose: an answer from another model would not be a Sonnet answer; refusals are recorded.

Providers (PROVIDER env):
- cli (default): the local `claude` CLI in headless mode on the user's subscription, as 08 did for Haiku, but stripped
  to a bare model call: neutral one-line system prompt instead of the Claude Code prompt, no tools, no settings /
  hooks / MCP, no session persistence, run from an empty directory; effort high (= the API default). `modelUsage` in
  the CLI output records the model that answered. (--bare would be cleaner but accepts only API keys.)
- api: Anthropic SDK with ANTHROPIC_API_KEY from .env.

Output: data/gold/g1/g1_sonnet55.jsonl (one line per pair: gid, parsed answer, raw text, stop reason, usage, models
that answered), resumable.
Usage: [SET=g1|g2] [SMOKE=1] [PROVIDER=cli|api] [WORKERS=4] .venv/bin/python scripts/linking/14_gold_g1_sonnet.py
       (SMOKE: 2 pairs)
       .venv/bin/python scripts/linking/14_gold_g1_sonnet.py --compare      (agreement with Qwen / Gemma)"""

import functools
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import anthropic
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import ROOT, load_env  # noqa: E402

type Answer = dict[str, str | None]  # the compact fields of one verdict
type Reply = dict[str, Any]  # one call: raw text, stop reason, usage and models that answered; or only an error

MODEL = os.environ.get("MODEL", "claude-sonnet-5-5")  # MODEL=claude-opus-5-5 for the Opus reference (2026-11-22)
SET = os.environ.get("SET", "g1")  # SET=g2: the 50 pairs of the second gold set (ids H001-H050)
GOLD_DIR = ROOT / "data" / "gold" / SET
OUT = GOLD_DIR / {"claude-sonnet-5-5": f"{SET}_sonnet55.jsonl", "claude-opus-5-5": f"{SET}_opus55.jsonl"}[MODEL]
N_PAIRS = {"g1": 100, "g2": 50}
FIELDS = ["pair_id", "device_match", "problem_match", "known_recall", "recall_response", "confidence"]
QS = ["device_match", "problem_match", "known_recall", "recall_response"]
JUDGE_SCRIPT = ROOT / "scripts" / "linking" / "08_llm_judge.py"
JUDGE_PROMPT_HASH = "77bec19babb6"
SYSTEM_CLI = "Follow the user's instructions exactly."
CLI_ATTEMPTS = 3
CLI_TIMEOUT_SECONDS = 600


def judge_instruction() -> str:
    """The core-set compact instruction of 08, built by its own functions; asserts the frozen prompt hash."""
    spec = importlib.util.spec_from_file_location("llm_judge", JUDGE_SCRIPT)
    assert spec is not None and spec.loader is not None
    judge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(judge)
    text = judge.instruction("core_t1t3", "compact")
    found = judge.prompt_hash(text)
    assert found == JUDGE_PROMPT_HASH, f"prompt hash {found} differs from the judge run"
    return text


def pair_blocks() -> dict[str, str]:
    """Read the pairs as the models saw them: neutral id -> block of text."""
    text = (GOLD_DIR / f"{SET}_pairs_as_prompt.txt").read_text(encoding="utf-8")
    blocks = {}
    for part in re.split(r"(?m)^(?==== PAIR [GH]\d{3} ===)", text):
        if part.startswith("=== PAIR"):
            gid = re.match(r"=== PAIR ([GH]\d{3}) ===", part).group(1)  # pyright: ignore[reportOptionalMemberAccess]
            blocks[gid] = part.rstrip("\n") + "\n"
    assert len(blocks) == N_PAIRS[SET], len(blocks)
    return blocks


def parse(text: str) -> Answer | None:
    """First JSON array in the answer -> dict of the compact fields (same mapping as 08)."""
    array = re.search(r"\[.*\]", text, flags=re.S)
    if not array:
        return None
    try:
        answers = json.loads(array.group(0))
    except json.JSONDecodeError:
        return None
    first = answers[0] if answers and isinstance(answers[0], (list, dict)) else answers
    fields = dict(zip(FIELDS, first)) if isinstance(first, list) else first
    return {name: (str(fields.get(name)).strip() if fields.get(name) is not None else None) for name in FIELDS}


def ask_cli(prompt: str, cwd: str) -> Reply:
    """Ask the model through the local `claude` CLI, as a bare model call."""
    command = ["claude", "-p", "--model", MODEL, "--effort", "high", "--output-format", "json", "--tools", ""]
    command += ["--system-prompt", SYSTEM_CLI, "--setting-sources", "", "--strict-mcp-config"]
    command += ["--no-session-persistence"]
    output: dict[str, Any] = {}
    for _ in range(CLI_ATTEMPTS):
        try:
            process = subprocess.run(
                command, input=prompt, capture_output=True, text=True, timeout=CLI_TIMEOUT_SECONDS, cwd=cwd
            )
            output = json.loads(process.stdout)
        except subprocess.TimeoutExpired:  # one slow call must not end the whole run
            output = {"is_error": True, "result": "timeout after 600 s"}
        except json.JSONDecodeError:
            output = {"is_error": True, "result": (process.stdout + process.stderr)[:500]}  # pyright: ignore[reportPossiblyUnboundVariable]
        if not output.get("is_error"):
            return {
                "raw": output.get("result") or "",
                "stop_reason": output.get("stop_reason"),
                "usage": output.get("usage"),
                "models": list((output.get("modelUsage") or {}).keys()),
                "cost_usd_equiv": output.get("total_cost_usd"),
            }
    return {"error": str(output.get("result"))[:500]}


def ask_api(prompt: str, client: anthropic.Anthropic) -> Reply:
    """Ask the model through the Anthropic API."""
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            messages=[{"role": "user", "content": prompt}],
            extra_body={"output_config": {"effort": "high"}},  # explicit: the Opus 5.5 default is medium
        )
    except (
        anthropic.AuthenticationError,
        anthropic.PermissionDeniedError,
        anthropic.NotFoundError,
        anthropic.BadRequestError,
    ) as error:
        sys.exit(f"{type(error).__name__}: {error.message}")  # not retryable: fix the setup first
    except (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as error:
        return {"error": f"{type(error).__name__} after retries"}
    return {
        "raw": "".join(block.text for block in response.content if block.type == "text"),
        "stop_reason": response.stop_reason,
        "stop_details": response.stop_details.to_dict() if getattr(response, "stop_details", None) else None,  # pyright: ignore[reportAttributeAccessIssue, reportOptionalMemberAccess]
        "usage": response.usage.to_dict(),
        "models": [response.model],
        "request_id": response._request_id,
    }


def ask_function(provider: str) -> Callable[[str], Reply]:
    """Return the function that sends one prompt to the model through the given provider."""
    if provider == "api":
        load_env()
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("ANTHROPIC_API_KEY missing in .env")
        return functools.partial(ask_api, client=anthropic.Anthropic(max_retries=4))
    empty_folder = tempfile.mkdtemp(prefix="g1_cli_")  # no CLAUDE.md, no project memory
    return functools.partial(ask_cli, cwd=empty_folder)


def run() -> None:
    """Ask the model about every pair that has no answer yet and append the answers to the output file."""
    provider = os.environ.get("PROVIDER", "cli")
    instruction, blocks = judge_instruction(), pair_blocks()
    done = {json.loads(line)["gid"] for line in OUT.open()} if OUT.exists() else set()
    todo = [gid for gid in sorted(blocks) if gid not in done][: 2 if os.environ.get("SMOKE") else None]
    print(f"{MODEL} via {provider}: {len(done)} done, {len(todo)} to do", flush=True)
    ask = ask_function(provider)
    lock = threading.Lock()

    def answer_pair(gid: str) -> None:
        reply = ask(instruction + "\n" + blocks[gid])
        if "error" in reply:
            print(gid, "FAILED:", reply["error"][:200], "(rerun to resume)", flush=True)
            return
        answer = parse(reply["raw"]) if reply["stop_reason"] == "end_turn" else None
        record = {"gid": gid, "model": MODEL, "provider": provider, "answer": answer, **reply}
        with lock, OUT.open("a") as file:
            file.write(json.dumps(record) + "\n")
        shown = {question: answer.get(question) for question in QS} if answer else "UNPARSED"
        print(gid, reply["stop_reason"], reply["models"], shown, flush=True)

    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "4"))) as executor:
        list(executor.map(answer_pair, todo))


def compare() -> None:
    """Print the agreement of the model's answers with the two judges, question by question."""
    key = pd.read_csv(GOLD_DIR / f"{SET}_key.csv", dtype=str, keep_default_na=False).set_index("gid")
    records = [json.loads(line) for line in OUT.open()]
    sonnet = pd.DataFrame(
        [
            {"gid": record["gid"], **{f"{question}_sonnet": (record["answer"] or {}).get(question) for question in QS}}
            for record in records
        ]
    ).set_index("gid")
    joined = key.join(sonnet, how="inner")
    print(f"pairs with a Sonnet answer: {len(joined)} (parsed {joined.problem_match_sonnet.notna().sum()})")
    for question in QS:
        qwen, gemma = joined[f"{question}_qwen"], joined[f"{question}_gemma"]
        model = joined[f"{question}_sonnet"].fillna("")
        print(
            f"\n{question}: agreement Sonnet-Qwen {(model == qwen).mean():.0%}, "
            f"Sonnet-Gemma {(model == gemma).mean():.0%}, Qwen-Gemma {(qwen == gemma).mean():.0%}"
        )
        print(pd.crosstab(model.rename("Sonnet"), [qwen.rename("Qwen"), gemma.rename("Gemma")]).to_string())
    print("\nSAME_PROBLEM by stratum (Sonnet share):")
    same_share = joined.groupby("stratum").problem_match_sonnet.apply(
        lambda answers: (answers == "SAME_PROBLEM").mean()
    )
    print(same_share.round(2).to_string())
    usage = pd.DataFrame([record["usage"] for record in records])
    models = sorted({model for record in records for model in record["models"]})
    cost = sum(record.get("cost_usd_equiv") or 0 for record in records)
    print(f"\nmodels that answered: {models}; output tokens {usage.output_tokens.sum():,}; cost equivalent ${cost:.2f}")


def main() -> None:
    """Compare with the judges (--compare) or ask the model."""
    if "--compare" in sys.argv:
        compare()
    else:
        run()


if __name__ == "__main__":
    main()
