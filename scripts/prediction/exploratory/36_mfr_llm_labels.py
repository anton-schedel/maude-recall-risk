"""LLM labels for the manufacturer-narrative reader: an LLM reads each manufacturer narrative of the label sample
(42_mfr_label_sample) and answers five closed questions about the manufacturer's own investigation. The prompt never
mentions recalls. 43_mfr_distill then teaches a small model these answers.
Morpheus (OpenAI-compatible, key MORPHEUS_API_KEY in .env, never printed), Qwen3.8 Flash Next, thinking off,
temperature 0, 6 items per call; resumable (appends to the output file).
  nice -n 19 .venv/bin/python scripts/prediction/exploratory/36_mfr_llm_labels.py [workers=6]
  other input / output inside data/prediction/exploratory: IN=<file.parquet> OUT=<file.jsonl>"""
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "data" / "prediction" / "exploratory"
IN = S / os.environ.get("IN", "mfr_label_sample.parquet")
OUT = S / os.environ.get("OUT", "mfr_llm_labels.jsonl")
URL = "https://morpheus.cit.tum.de/api/chat/completions"
MODEL = os.environ.get("MODEL", "cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4")
KEY = None
for line in open(ROOT / ".env"):
    if line.startswith("MORPHEUS_API_KEY="):
        KEY = line.split("=", 1)[1].strip().strip('"').strip("'")
if not KEY:
    sys.exit("MORPHEUS_API_KEY is missing in .env")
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
[["<item_id>", "<evaluated>", "<finding>", "<cause>", "<beyond_unit>", "<action>"], ...]"""


def call(batch):
    prompt = INSTR + "\n\n" + "\n\n".join(f"item_id={r.item_id}\nNARRATIVE: {r.text}" for r in batch.itertuples())
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": 120 + 60 * len(batch), "chat_template_kwargs": {"enable_thinking": False}}
    for attempt in range(4):
        try:
            p = requests.post(URL, headers={"Authorization": f"Bearer {KEY}"}, json=body, timeout=300)
            if p.status_code != 200:
                time.sleep(20 * (attempt + 1))
                continue
            res = p.json()["choices"][0]["message"].get("content") or ""
            arr = json.loads(re.search(r"\[.*\]", res, flags=re.S).group(0))
            got = [a for a in arr if isinstance(a, list) and len(a) == 6 and a[0] in set(batch.item_id)]
            if len(got) == len(batch):
                return got
        except Exception:  # noqa: BLE001
            time.sleep(5)
    return []


if __name__ == "__main__":
    S_ = pd.read_parquet(IN)
    done = {json.loads(l)[0] for l in open(OUT)} if OUT.exists() else set()
    todo = S_[~S_.item_id.isin(done)].sample(frac=1, random_state=0)
    batches = [todo.iloc[i:i + 6] for i in range(0, len(todo), 6)]
    print(f"items {len(S_):,}, done {len(done):,}, calls {len(batches):,}", flush=True)
    n_ok = n_fail = 0
    with open(OUT, "a") as fh, ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as ex:
        for got in ex.map(call, batches):
            if got:
                for a in got:
                    fh.write(json.dumps(a) + "\n")
                fh.flush()
                n_ok += 1
            else:
                n_fail += 1
            if (n_ok + n_fail) % 100 == 0:
                print(f"calls ok {n_ok} failed {n_fail}", flush=True)
    print(f"DONE calls ok {n_ok} failed {n_fail}", flush=True)
