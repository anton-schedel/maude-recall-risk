"""LLM labels for the manufacturer-narrative reader: an LLM reads each manufacturer narrative of the label sample
(42_mfr_label_sample) and answers five closed questions about the manufacturer's own investigation. The prompt never
mentions recalls. 43_mfr_distill then teaches a small model these answers.

Morpheus (OpenAI-compatible, key MORPHEUS_API_KEY in .env, never printed), Qwen3.8 Flash Next, thinking off,
temperature 0, 6 items per call; resumable (appends to the output file).

Usage:
  nice -n 19 .venv/bin/python scripts/prediction/exploratory/36_mfr_llm_labels.py [workers=6]
  other input / output inside data/prediction/exploratory: IN=<file.parquet> OUT=<file.jsonl>
"""

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

type Answer = list[str]  # item_id and the five answers of one narrative

ROOT = Path(__file__).resolve().parents[3]
EXPLORATORY = ROOT / "data" / "prediction" / "exploratory"
IN = EXPLORATORY / os.environ.get("IN", "mfr_label_sample.parquet")
OUT = EXPLORATORY / os.environ.get("OUT", "mfr_llm_labels.jsonl")
ENV_FILE = ROOT / ".env"
KEY_NAME = "MORPHEUS_API_KEY"
URL = "https://morpheus.cit.tum.de/api/chat/completions"
MODEL = os.environ.get("MODEL", "cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4")
BATCH_SIZE = 6  # narratives per call
DEFAULT_WORKERS = 6
ATTEMPTS = 4  # tries per call
ANSWER_LENGTH = 6  # item_id and five answers
PROGRESS_EVERY = 100  # print one progress line per this many calls
INSTR = """You read manufacturer narratives from FDA MAUDE medical device adverse event reports. The manufacturer narrative
describes what the manufacturer did and found after receiving the complaint. Firm names are masked as [FIRM].
For each narrative answer five questions using ONLY what the narrative states:
Q1 evaluated: did the manufacturer evaluate the device, the data or the event? EVALUATED / NOT_EVALUATED
   (NOT_EVALUATED = device not returned, no investigation described, or only "if information becomes available").
Q2 finding: CONFIRMED_DEFECT (a malfunction, failure or nonconformance of the device was confirmed) /
   NO_DEFECT_FOUND (device met specifications, could not reproduce) / USE_OR_PATIENT (attributed to use, handling or
   patient factors) / UNDETERMINED.
Q3 cause: the cause the manufacturer names: DESIGN / MANUFACTURING (process, component, supplier, material, lot) /
   SOFTWARE / LABELING / NONE_OR_UNKNOWN.
Q4 beyond_unit: does the narrative say the issue concerns more than this single unit (a trend, several complaints,
   a lot or batch, a known issue, an investigation across units or products)? YES / NO.
Q5 action: does the manufacturer state a corrective or preventive action beyond handling this complaint (CAPA, design
   or process change, supplier action, field action, customer notification, escalated investigation)? YES / NO.
Reply with ONLY a JSON array, one inner array per narrative, in the given order, no explanations:
[["<item_id>", "<evaluated>", "<finding>", "<cause>", "<beyond_unit>", "<action>"], ...]"""  # noqa: E501


def load_key() -> str:
    """The API key from the .env file; the script stops if it is missing."""
    key = None
    with open(ENV_FILE) as lines:
        for line in lines:
            if line.startswith(KEY_NAME + "="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        sys.exit(f"{KEY_NAME} is missing in .env")
    return key


def call(batch: pd.DataFrame, key: str) -> list[Answer]:
    """Ask the model about a batch of narratives (columns item_id, text).

    Returns one answer per narrative, or an empty list if no try gave a complete answer.
    """
    prompt = INSTR + "\n\n" + "\n\n".join(f"item_id={row.item_id}\nNARRATIVE: {row.text}" for row in batch.itertuples())
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 120 + 60 * len(batch),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    for attempt in range(ATTEMPTS):
        try:
            response = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=300)
            if response.status_code != 200:
                time.sleep(20 * (attempt + 1))
                continue
            content = response.json()["choices"][0]["message"].get("content") or ""
            answers = json.loads(re.search(r"\[.*\]", content, flags=re.DOTALL).group(0))  # pyright: ignore[reportOptionalMemberAccess]
            complete = [
                answer
                for answer in answers
                if isinstance(answer, list) and len(answer) == ANSWER_LENGTH and answer[0] in set(batch.item_id)
            ]
            if len(complete) == len(batch):
                return complete
        except Exception:  # noqa: BLE001 (any failure of a try, also a reply without a JSON array, is retried)
            time.sleep(5)
    return []


def main() -> None:
    """Label every narrative that has no answer yet and append the answers to the output file."""
    key = load_key()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_WORKERS
    sample = pd.read_parquet(IN)
    if OUT.exists():
        with open(OUT) as lines:
            done = {json.loads(line)[0] for line in lines}
    else:
        done = set()
    todo = sample[~sample.item_id.isin(done)].sample(frac=1, random_state=0)
    batches = [todo.iloc[i : i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
    print(f"items {len(sample):,}, done {len(done):,}, calls {len(batches):,}", flush=True)
    n_ok = n_failed = 0
    with open(OUT, "a") as out, ThreadPoolExecutor(workers) as executor:
        for answers in executor.map(lambda batch: call(batch, key), batches):
            if answers:
                for answer in answers:
                    out.write(json.dumps(answer) + "\n")
                out.flush()
                n_ok += 1
            else:
                n_failed += 1
            if (n_ok + n_failed) % PROGRESS_EVERY == 0:
                print(f"calls ok {n_ok} failed {n_failed}", flush=True)
    print(f"DONE calls ok {n_ok} failed {n_failed}", flush=True)


if __name__ == "__main__":
    main()
