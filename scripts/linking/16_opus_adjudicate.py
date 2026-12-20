#!/usr/bin/env python3
"""Claude Opus 5.5 as a third reader on selected core_t1t3 pairs (supervisor, 2026-11-22: "a higher intelligence where
the two judges are not sure"). Same instruction (prompt hash 77bec19babb6) and the same pair text as the judges (render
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
       .venv/bin/python scripts/linking/16_opus_adjudicate.py followup | submit t1t3_b2 | collect t1t3_b2
       (set B2: up to 20 further confirmed pairs for the set-B recalls whose first pairs Opus did not confirm)
       .venv/bin/python scripts/linking/16_opus_adjudicate.py queue | next_batch <n pairs> <tag>
       (all remaining pairs with one judge "same", by priority; next_batch cuts the next API batch from the queue)
       .venv/bin/python scripts/linking/16_opus_adjudicate.py cli <n pairs> [workers=4]
       (the same queue from its end through the `claude` CLI on the subscription; resumable, appends to
       opus_t1t3_cli.jsonl)
       .venv/bin/python scripts/linking/16_opus_adjudicate.py rescue | submit t1t3_b3 | collect t1t3_b3
       (set B3: one-judge-same pairs of the set-B recalls that keep no confirmed pair)
Output: data/linking/opus/ (requests_<tag>.jsonl, sets_<tag>.csv, batch_id_<tag>.txt, opus_<tag>.jsonl)."""

import contextlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic
import numpy as np
import pandas as pd
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import LINK, ROOT, Record, build_event, load_env, load_recalls  # noqa: E402

type Answer = dict[str, str | None]  # the compact fields of one verdict
type Prompt = tuple[str, str]  # (id of the pair, text sent to the model)
type RecallsByEvent = dict[str | None, list[Record]]

MODEL, EFFORT, MAX_TOKENS, SEED = "claude-opus-5-5", "high", 16000, 20261122
CAND, OUT = LINK / "candidates", LINK / "opus"
GOLD_G1 = ROOT / "data" / "gold" / "g1"
FIRST_BATCH = "t1t3"  # tag of the first batch; t1t3_b2 = follow-up of set B, t1t3_b3 = rescue
CLI_ANSWERS = OUT / "opus_t1t3_cli.jsonl"
QUEUE = OUT / "queue_t1t3.csv"
FIELDS = ["pair_id", "device_match", "problem_match", "known_recall", "recall_response", "confidence"]
MODELS = {"q": "qwen3_8_flash_next_awq_int4", "g": "gemma_4_31b_it"}
JUDGE_SCRIPT = ROOT / "scripts" / "linking" / "08_llm_judge.py"
JUDGE_PROMPT_HASH = "77bec19babb6"
# cuts of the text the models saw (08 render v1.0)
KNOWN_FULL_MAX = 15
REASON_CHARS, PRODUCT_CHARS, CODE_INFO_CHARS, NARRATIVE_CHARS = 2500, 600, 400, 6000
REDACTION = r"\(B\)\(\d\)"
CHUNK_ROWS = 500_000
REPORT_COLUMNS = ["date_received", "mfr", "brand", "model", "catalog", "lot", "udi", "pma_pmn", "product_code"]
# sizes of the sets
N_RECALLS_B, PAIRS_PER_RECALL_B = 1000, 3
RANDOM_SETS = (("C1", "both", 1000), ("C2", "one", 1000), ("C3", "neither", 500))
FURTHER_PAIRS_PER_RECALL = 20
COST_PER_PAIR_G1, COST_PER_PAIR_QUEUE = 0.0083, 0.0073  # US dollars per pair at the batch price
BATCH_PRICE_INPUT, BATCH_PRICE_OUTPUT = 2, 10  # US dollars per million tokens
CLI_SYSTEM_PROMPT = "Follow the user's instructions exactly."
CLI_TIMEOUT_SECONDS = 600
CLI_MAX_FAILURES = 8


@dataclass
class Texts:
    """The texts behind a set of pairs."""

    narratives: pd.DataFrame  # event type and narrative, indexed by report key
    index_rows: pd.DataFrame  # the identifiers of the report, indexed by report key
    recalls: RecallsByEvent


# ---------------------------------------------------------------- the judges' verdicts and the prompt


def judge_instruction() -> str:
    """The core-set compact instruction of 08, built by its own functions; asserts the frozen prompt hash."""
    spec = importlib.util.spec_from_file_location("llm_judge", JUDGE_SCRIPT)
    assert spec is not None and spec.loader is not None
    judge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(judge)
    text = judge.instruction("core_t1t3", "compact")
    found = judge.prompt_hash(text)
    assert found == JUDGE_PROMPT_HASH, found
    return text


def verdicts(tag: str) -> pd.DataFrame:
    """Read the problem verdict and the known-recall answer of one judge, the last answer per prompt."""
    rows = []
    with open(CAND / f"judge_results_core_t1t3__{tag}__compact.jsonl") as file:
        for line in file:
            with contextlib.suppress(json.JSONDecodeError):
                rows.append(json.loads(line))
    return pd.DataFrame(rows).drop_duplicates("pair_id", keep="last")[["pair_id", "problem_match", "known_recall"]]


def both_judges() -> pd.DataFrame:
    """Put the verdicts of the two judges side by side, one row per distinct prompt (rep_id)."""
    both = verdicts(MODELS["q"]).merge(verdicts(MODELS["g"]), on="pair_id", suffixes=("_q", "_g"))
    return both.rename(columns={"pair_id": "rep_id"})


def names_recall(known_recall: pd.Series) -> pd.Series:
    """Tell where a judge names an earlier recall (the answer starts with a digit)."""
    return known_recall.fillna("").astype(str).str.match(r"\d")


def echo(both: pd.DataFrame) -> pd.Series:
    """Tell where either judge names an earlier recall: such a pair cannot become a hit."""
    return names_recall(both.known_recall_q) | names_recall(both.known_recall_g)


def is_hit(answer: object) -> bool:
    """Tell whether Opus confirms a warning: same problem and no earlier recall named.

    A stored answer can be None (unparsed reply).
    """
    if not isinstance(answer, dict):
        return False
    same = answer.get("problem_match") == "SAME_PROBLEM"
    return same and not str(answer.get("known_recall") or "")[:1].isdigit()


def load_sample() -> pd.DataFrame:
    """Read the pairs of the judge run."""
    return pd.read_csv(CAND / "judge_sample_core_t1t3.csv.gz", dtype=str, keep_default_na=False)


def load_twins() -> pd.DataFrame:
    """Read which pair stands for which (pairs with identical prompts were judged once)."""
    return pd.read_parquet(CAND / "judge_dups_core_t1t3.parquet")[["pair_id", "rep_id"]]


def rows_of(sample: pd.DataFrame, pair_ids: list[str]) -> pd.DataFrame:
    """Return the sample rows of the given pairs, in the given order."""
    return sample[sample.pair_id.isin(set(pair_ids))].set_index("pair_id").loc[pair_ids].reset_index()


def rows_of_reports(file_name: str, columns: list[str], reports: set[str]) -> pd.DataFrame:
    """Read the rows of the given reports from a big table, one row per report."""
    chunks = pd.read_csv(CAND / file_name, dtype=str, keep_default_na=False, usecols=columns, chunksize=CHUNK_ROWS)
    return pd.concat(chunk[chunk.mdr_report_key.isin(reports)] for chunk in chunks).drop_duplicates("mdr_report_key")


def load_texts(pairs: pd.DataFrame) -> Texts:
    """Read the narratives and identifiers of the reports of the given sample rows."""
    reports = set(pairs.mdr_report_key)
    narratives = rows_of_reports("narratives_core_t1t3.csv.gz", ["mdr_report_key", "event_type", "narrative"], reports)
    narratives["narrative"] = narratives.narrative.str.replace(REDACTION, " ", regex=True).str.slice(0, NARRATIVE_CHARS)
    index_rows = rows_of_reports("index_rows_core_t1t3.csv.gz", ["mdr_report_key", *REPORT_COLUMNS], reports)
    recalls, _ = load_recalls()
    return Texts(narratives.set_index("mdr_report_key"), index_rows.set_index("mdr_report_key"), recalls)


def known_entry(event: str, short: bool, recalls: RecallsByEvent) -> str:
    """Render one known earlier recall (short: id, date and product only)."""
    product_rows = recalls.get(event, [])
    longest: Record = max(product_rows, key=lambda row: len(row.get("reason_for_recall") or "")) if product_rows else {}
    head = (
        f"    - recall {event} | initiated {longest.get('event_date_initiated', '')} "
        f"| firm {longest.get('recalling_firm', '')}"
    )
    product = (longest.get("product_description") or "")[: 120 if short else 200]
    if short:
        return head + f" | product: {product}\n"
    return head + f"\n      product: {product}\n      reason: {(longest.get('reason_for_recall') or '')[:400]}\n"


def pair_block(pair: Any, label: str, texts: Texts) -> str:  # noqa: ANN401
    """The prompt text of 08 pair_block (render v1.0) for one sample row."""
    event = build_event(texts.recalls[pair.res_event_number])
    report = pair.mdr_report_key
    index_row = texts.index_rows.loc[report] if report in texts.index_rows.index else None
    narrative = texts.narratives.loc[report] if report in texts.narratives.index else None
    ids = {column: (index_row[column] if index_row is not None else "") for column in REPORT_COLUMNS}
    known = [known_event for known_event in (pair.known_recalls or "").split(";") if known_event]
    known_text = (
        "".join(known_entry(known_event, i >= KNOWN_FULL_MAX, texts.recalls) for i, known_event in enumerate(known))
        or "    none\n"
    )
    return (
        f"=== PAIR {label} ===\n"
        f"RECALL: firm={event['firm']} | product codes={';'.join(sorted(event['codes']))}\n"
        f"  product: {event['product_description'][:PRODUCT_CHARS]}\n"
        f"  lot/model codes: {event['code_info'][:CODE_INFO_CHARS]}\n"
        f"  reason for recall: {event['reason'][:REASON_CHARS]}\n"
        f"REPORT: received {ids['date_received']} | manufacturer={ids['mfr']} | brand={ids['brand']} "
        f"| model={ids['model']} | catalog={ids['catalog']} "
        f"| lot={ids['lot']} | UDI={ids['udi']} | premarket={ids['pma_pmn']} | product code={ids['product_code']} "
        f"| event type={narrative['event_type'] if narrative is not None else ''}\n"
        f"  narrative: {narrative['narrative'] if narrative is not None else ''}\n"
        f"  KNOWN EARLIER RECALLS of this device at the report date:\n{known_text}"
    )


def prompts_of(rows: pd.DataFrame) -> list[Prompt]:
    """Render the prompt of every given sample row: instruction and the one pair, under the pair's own id."""
    texts, instruction = load_texts(rows), judge_instruction()
    prompts = []
    pair: Any
    for pair in rows.itertuples(index=False):
        prompts.append((pair.pair_id, instruction + "\n" + pair_block(pair, pair.pair_id, texts)))
    return prompts


def write_requests(tag: str, prompts: list[Prompt]) -> None:
    """Write the request file of a batch."""
    with open(OUT / f"requests_{tag}.jsonl", "w") as file:
        for pair_id, prompt in prompts:
            file.write(json.dumps({"custom_id": pair_id, "prompt": prompt}) + "\n")


def assert_rendering_matches_booklet(sample: pd.DataFrame) -> None:
    """Control: the rendering reproduces the G1 booklet text (the exact model view written by 13)."""
    key = pd.read_csv(GOLD_G1 / "g1_key.csv", dtype=str, keep_default_na=False)
    g1_rows = sample[sample.pair_id.isin(set(key.pair_id))].set_index("pair_id").loc[key.pair_id].reset_index()
    texts = load_texts(g1_rows)
    booklet = (GOLD_G1 / "g1_pairs_as_prompt.txt").read_text(encoding="utf-8")
    reference = {}
    for part in re.split(r"(?m)^(?==== PAIR G\d{3} ===)", booklet):
        if part.startswith("=== PAIR"):
            gid = re.match(r"=== PAIR (G\d{3}) ===", part).group(1)  # pyright: ignore[reportOptionalMemberAccess]
            reference[gid] = part.rstrip("\n")
    different = [
        gid
        for pair, gid in zip(g1_rows.itertuples(index=False), key.gid)
        if pair_block(pair, gid, texts).rstrip("\n") != reference[gid]
    ]
    assert not different, f"rendering differs from the G1 booklet for {different[:5]}"


# ---------------------------------------------------------------- the sets


def build() -> None:
    """Draw the sets A, B, C1-C3 and write the requests of the first batch."""
    OUT.mkdir(exist_ok=True)
    both = both_judges()
    same_q, same_g = both.problem_match_q == "SAME_PROBLEM", both.problem_match_g == "SAME_PROBLEM"
    both["echo"] = echo(both)
    both["grp"] = np.select([same_q & same_g, same_q ^ same_g], ["both", "one"], "neither")
    both = both[~both.echo]
    sample = load_sample()
    pairs = load_twins().merge(both[["rep_id", "grp"]], on="rep_id")
    pairs = pairs.merge(sample[["pair_id", "res_event_number"]], on="pair_id")
    warned = set(pairs.res_event_number[pairs.grp == "both"])
    rng = np.random.default_rng(SEED)
    sets = {}
    sets["A"] = set(pairs[(pairs.grp == "one") & ~pairs.res_event_number.isin(warned)].rep_id)
    recalls_b = rng.choice(sorted(warned), N_RECALLS_B, replace=False)
    confirmed = pairs[(pairs.grp == "both") & pairs.res_event_number.isin(set(recalls_b))]
    confirmed = confirmed.drop_duplicates(["res_event_number", "rep_id"])
    confirmed = confirmed.iloc[rng.permutation(len(confirmed))].groupby("res_event_number").head(PAIRS_PER_RECALL_B)
    sets["B"] = set(confirmed.rep_id)
    for name, group, n in RANDOM_SETS:
        of_group = np.sort(both.rep_id[both.grp == group].values)  # pyright: ignore[reportArgumentType, reportCallIssue]
        sets[name] = set(rng.choice(of_group, n, replace=False))
    reps = sorted(set().union(*sets.values()))
    rows = rows_of(sample, reps)
    prompts = prompts_of(rows)
    assert_rendering_matches_booklet(sample)
    write_requests(FIRST_BATCH, prompts)
    members = pd.DataFrame({"rep_id": reps}).merge(
        both[["rep_id", "grp", "problem_match_q", "problem_match_g"]], on="rep_id"
    )
    for name, rep_ids in sets.items():
        members[name] = members.rep_id.isin(rep_ids)
    described = rows[["pair_id", "res_event_number", "tier", "class"]].rename(columns={"pair_id": "rep_id"})
    members = members.merge(described, on="rep_id")
    members.to_csv(OUT / f"sets_{FIRST_BATCH}.csv", index=False)
    with open(OUT / f"requests_{FIRST_BATCH}.jsonl") as file:
        prompt_chars = pd.Series([len(json.loads(line)["prompt"]) for line in file])
    print("rendering control on the 100 G1 pairs: identical")
    print(
        {name: len(rep_ids) for name, rep_ids in sets.items()},
        "| distinct requests",
        len(reps),
        "| recalls in A",
        members[members.A].res_event_number.nunique(),
        "| recalls in B",
        members[members.B].res_event_number.nunique(),
    )
    print(
        f"prompt chars: mean {prompt_chars.mean():,.0f}, max {prompt_chars.max():,}; "
        f"cost estimate at the G1 rate ($0.0083 per pair, batch): ${COST_PER_PAIR_G1 * len(reps):.0f}"
    )


def unread_pairs_of(
    lost: set[str], both: pd.DataFrame, answered: pd.DataFrame, seed: int, cap: int
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Pick up to `cap` not yet sent pairs per recall, among the given prompts, for the given recalls.

    Returns the picked pairs, their distinct prompts (rep_id, sorted) and the sample rows of these prompts.
    """
    sample = load_sample()
    pairs = load_twins().merge(both[["rep_id"]], on="rep_id")
    pairs = pairs.merge(sample[["pair_id", "res_event_number"]], on="pair_id")
    pairs = pairs[pairs.res_event_number.isin(lost) & ~pairs.rep_id.isin(set(answered.rep_id))]
    pairs = pairs.drop_duplicates(["res_event_number", "rep_id"]).sort_values("rep_id")
    pairs = pairs.iloc[np.random.default_rng(seed).permutation(len(pairs))].groupby("res_event_number").head(cap)
    reps = sorted(set(pairs.rep_id))
    return pairs, reps, rows_of(sample, reps)


def read_answers(tag: str) -> pd.DataFrame:
    """Read the answers of one batch."""
    with open(OUT / f"opus_{tag}.jsonl") as file:
        return pd.DataFrame([json.loads(line) for line in file])


def followup(cap: int = FURTHER_PAIRS_PER_RECALL) -> None:
    """Set B2: further confirmed pairs for the recalls of set B that lost their warning.

    For the sampled recalls of set B whose (up to 3) sent pairs Opus did not confirm, up to `cap` further confirmed
    pairs each, so that "keeps a warning" is less of a lower bound.
    """
    answered = read_answers(FIRST_BATCH)
    answered["hit"] = answered.answer.map(is_hit)
    members = pd.read_csv(OUT / f"sets_{FIRST_BATCH}.csv", dtype={"res_event_number": str})
    members = members.merge(answered[["rep_id", "hit"]], on="rep_id")
    keeps_warning = members[members.B].groupby("res_event_number").hit.any()
    lost = set(keeps_warning.index[~keeps_warning])
    both = both_judges()
    both_same = (both.problem_match_q == "SAME_PROBLEM") & (both.problem_match_g == "SAME_PROBLEM")
    both = both[both_same & ~echo(both)]
    pairs, reps, rows = unread_pairs_of(lost, both, answered, SEED + 1, cap)
    write_requests("t1t3_b2", prompts_of(rows))
    pairs[["rep_id", "res_event_number"]].to_csv(OUT / "sets_t1t3_b2.csv", index=False)
    print(
        f"set B: {len(lost)} recalls without an Opus-confirmed pair, "
        f"{pairs.res_event_number.nunique()} of them have further confirmed pairs; "
        f"requests {len(reps)} (cap {cap} per recall)"
    )


def rescue(cap: int = FURTHER_PAIRS_PER_RECALL) -> None:
    """Set B3: one-judge-same pairs for the recalls of set B that keep no confirmed pair.

    For the sampled recalls of set B that keep no Opus-confirmed pair after B and B2, up to `cap` of their
    one-judge-same pairs, so that the sample's "recall has a warning under Opus" also counts warnings on conflicting
    pairs.
    """
    answered = pd.concat([read_answers(tag) for tag in (FIRST_BATCH, "t1t3_b2")])
    answered["hit"] = answered.answer.map(is_hit)
    members = pd.read_csv(OUT / f"sets_{FIRST_BATCH}.csv", dtype={"res_event_number": str})
    further = pd.read_csv(OUT / "sets_t1t3_b2.csv", dtype={"res_event_number": str})
    sent = pd.concat([members[members.B][["rep_id", "res_event_number"]], further])
    sent = sent.merge(answered[["rep_id", "hit"]], on="rep_id")
    keeps_warning = sent.groupby("res_event_number").hit.any()
    lost = set(keeps_warning.index[~keeps_warning])
    both = both_judges()
    one_same = (both.problem_match_q == "SAME_PROBLEM") ^ (both.problem_match_g == "SAME_PROBLEM")
    both = both[one_same & ~echo(both)]
    pairs, reps, rows = unread_pairs_of(lost, both, answered, SEED + 2, cap)
    write_requests("t1t3_b3", prompts_of(rows))
    pairs[["rep_id", "res_event_number"]].to_csv(OUT / "sets_t1t3_b3.csv", index=False)
    print(
        f"set B: {len(lost)} recalls without an Opus-confirmed pair, "
        f"{pairs.res_event_number.nunique()} have unread one-judge-same pairs; requests {len(reps)} (cap {cap})"
    )


# ---------------------------------------------------------- all remaining one-judge-same pairs (author, 2026-11-22)


def already_sent() -> set[str]:
    """rep_ids in any submitted batch or answered through the CLI."""
    done: set[str] = set()
    for sets_file in OUT.glob("sets_*.csv"):
        done |= set(pd.read_csv(sets_file, usecols=["rep_id"]).rep_id)
    if CLI_ANSWERS.exists():
        with open(CLI_ANSWERS) as file:
            done |= {json.loads(line)["rep_id"] for line in file}
    return done


def queue() -> None:
    """Write the priority order of every one-judge-same pair (no earlier recall named) not yet sent.

    (1) dated before the recall's earliest confirmed warning (can move a lead time), (2) Class I recalls, (3) the
    rest; random inside a group.
    """
    both = both_judges()
    same_q, same_g = both.problem_match_q == "SAME_PROBLEM", both.problem_match_g == "SAME_PROBLEM"
    both["grp"] = np.select([same_q & same_g, same_q ^ same_g], ["both", "one"], "neither")
    both = both[~echo(both) & (both.grp != "neither")]
    sample = pd.read_csv(
        CAND / "judge_sample_core_t1t3.csv.gz",
        dtype=str,
        keep_default_na=False,
        usecols=["pair_id", "res_event_number", "class", "days_before_recall"],
    )
    pairs = load_twins().merge(both[["rep_id", "grp"]], on="rep_id").merge(sample, on="pair_id")
    pairs["d"] = pd.to_numeric(pairs.days_before_recall, errors="coerce")
    first_confirmed = pairs[pairs.grp == "both"].groupby("res_event_number").d.max().rename("first_conf")
    one_same = pairs[pairs.grp == "one"].merge(first_confirmed, on="res_event_number", how="left")
    one_same["prio"] = np.select([one_same.d > one_same.first_conf, one_same["class"] == "Class I"], [1, 2], 3)
    order = one_same.groupby("rep_id").prio.min().reset_index()
    order = order[~order.rep_id.isin(already_sent())].sort_values("rep_id")
    order = order.iloc[np.random.default_rng(SEED + 3).permutation(len(order))]
    order = order.sort_values("prio", kind="stable").reset_index(drop=True)
    order.to_csv(QUEUE, index=False)
    print("queue:", len(order), "pairs;", order.prio.value_counts().sort_index().to_dict())


def take(n: int, from_end: bool = False) -> list[str]:
    """Return the next n pairs of the queue that are not yet sent (from its end for the CLI)."""
    waiting = pd.read_csv(QUEUE)
    waiting = waiting[~waiting.rep_id.isin(already_sent())]
    return list((waiting.tail(n) if from_end else waiting.head(n)).rep_id)


def next_batch() -> None:
    """`next_batch N TAG`: the next N pairs of the queue as a batch request file (then `submit TAG`, `collect TAG`)."""
    n, tag = int(sys.argv[2]), sys.argv[3]
    reps = take(n)
    write_requests(tag, prompts_of(rows_of(load_sample(), reps)))
    pd.DataFrame({"rep_id": reps}).to_csv(OUT / f"sets_{tag}.csv", index=False)
    print(f"{tag}: {len(reps)} requests written; estimate ${COST_PER_PAIR_QUEUE * len(reps):.0f}")


# ---------------------------------------------------------------- asking Opus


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


def cli() -> None:
    """`cli N [WORKERS]`: N pairs from the END of the queue through the local `claude` CLI on the user's subscription.

    Bare model call as in 14: neutral system prompt, no tools, effort high. Resumable; stops on repeated failures.
    """
    n, workers = int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4
    todo = prompts_of(rows_of(load_sample(), take(n, from_end=True)))
    cwd, lock, failures, started = tempfile.mkdtemp(prefix="opus_cli_"), threading.Lock(), [0], time.time()
    command = ["claude", "-p", "--model", MODEL, "--effort", EFFORT, "--output-format", "json", "--tools", ""]
    command += ["--system-prompt", CLI_SYSTEM_PROMPT, "--setting-sources", "", "--strict-mcp-config"]
    command += ["--no-session-persistence"]

    def answer_pair(item: Prompt) -> None:
        if failures[0] >= CLI_MAX_FAILURES:
            return
        pair_id, prompt = item
        try:
            process = subprocess.run(
                command, input=prompt, capture_output=True, text=True, timeout=CLI_TIMEOUT_SECONDS, cwd=cwd
            )
            output = json.loads(process.stdout)
        except Exception as error:  # noqa: BLE001
            output = {"is_error": True, "result": repr(error)[:300]}
        if output.get("is_error"):
            with lock:
                failures[0] += 1
            print(pair_id, "FAILED:", str(output.get("result"))[:160], flush=True)
            return
        text = output.get("result") or ""
        record = {
            "rep_id": pair_id,
            "type": "succeeded",
            "model": MODEL,
            "effort": EFFORT,
            "provider": "cli",
            "stop_reason": output.get("stop_reason"),
            "answer": parse(text) if output.get("stop_reason") == "end_turn" else None,
            "raw": text,
            "usage": output.get("usage"),
            "models": list((output.get("modelUsage") or {}).keys()),
            "cost_usd_equiv": output.get("total_cost_usd"),
        }
        with lock, open(CLI_ANSWERS, "a") as file:
            file.write(json.dumps(record) + "\n")

    with ThreadPoolExecutor(workers) as executor:
        list(executor.map(answer_pair, todo))
    records = []
    if CLI_ANSWERS.exists():
        with open(CLI_ANSWERS) as file:
            records = [json.loads(line) for line in file]
    models = sorted({model for record in records for model in record["models"]})
    cost = sum(record.get("cost_usd_equiv") or 0 for record in records)
    print(
        f"cli: asked {len(todo)}, failures {failures[0]}, {time.time() - started:.0f} s "
        f"({(time.time() - started) / max(len(todo), 1):.1f} s per pair at {workers} workers); "
        f"file holds {len(records)} answers, models {models}, cost equivalent ${cost:.2f}"
    )


def batch_tag() -> str:
    """Tag of the batch named on the command line of submit / collect (default: the first batch)."""
    return sys.argv[2] if len(sys.argv) > 2 else FIRST_BATCH


def client() -> anthropic.Anthropic:
    """Open the Anthropic client with the key from .env."""
    load_env()
    return anthropic.Anthropic(max_retries=4)


def submit() -> None:
    """Send the request file of a batch to the Message Batches API and keep the batch id."""
    tag = batch_tag()
    id_file = OUT / f"batch_id_{tag}.txt"
    if id_file.exists():
        sys.exit(f"already submitted: {id_file.read_text().strip()} (collect it, or delete batch_id.txt on purpose)")
    with open(OUT / f"requests_{tag}.jsonl") as file:
        requests = [json.loads(line) for line in file]
    batch = client().messages.batches.create(
        requests=[
            Request(
                custom_id=request["custom_id"],
                params=MessageCreateParamsNonStreaming(
                    model=MODEL,
                    max_tokens=MAX_TOKENS,
                    output_config={"effort": EFFORT},
                    messages=[{"role": "user", "content": request["prompt"]}],
                ),
            )
            for request in requests
        ]
    )
    id_file.write_text(batch.id + "\n")
    print("submitted", len(requests), "requests:", batch.processing_status)


def collect() -> None:
    """Fetch the results of a batch, once it has ended, and write one line per pair."""
    tag = batch_tag()
    api, batch_id = client(), (OUT / f"batch_id_{tag}.txt").read_text().strip()
    batch = api.messages.batches.retrieve(batch_id)
    print("status", batch.processing_status, batch.request_counts)
    if batch.processing_status != "ended":
        return
    n_results = input_tokens = output_tokens = 0
    with open(OUT / f"opus_{tag}.jsonl", "w") as file:
        for item in api.messages.batches.results(batch_id):
            record: dict[str, Any] = {
                "rep_id": item.custom_id,
                "type": item.result.type,
                "model": MODEL,
                "effort": EFFORT,
            }
            if item.result.type == "succeeded":
                message = item.result.message
                text = "".join(block.text for block in message.content if block.type == "text")
                record.update(
                    stop_reason=message.stop_reason,
                    answer=parse(text) if message.stop_reason == "end_turn" else None,
                    raw=text,
                    input_tokens=message.usage.input_tokens,
                    output_tokens=message.usage.output_tokens,
                )
                input_tokens += message.usage.input_tokens
                output_tokens += message.usage.output_tokens
            file.write(json.dumps(record) + "\n")
            n_results += 1
    cost = (input_tokens * BATCH_PRICE_INPUT + output_tokens * BATCH_PRICE_OUTPUT) / 1e6
    print(
        f"{n_results} results; input {input_tokens:,}, output {output_tokens:,} tokens; "
        f"cost at the batch price ${cost:.2f}"
    )


def main() -> None:
    """Run the command named on the command line."""
    commands = {
        "build": build,
        "followup": followup,
        "rescue": rescue,
        "queue": queue,
        "next_batch": next_batch,
        "cli": cli,
        "submit": submit,
        "collect": collect,
    }
    commands[sys.argv[1]]()


if __name__ == "__main__":
    main()
