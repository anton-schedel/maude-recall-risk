"""A model judges the open pairs of `owners.entries`: two company keys under one registered owner whose report names
do not resemble each other (baselines section 76). Were they one company on a list date, or was one bought later?

Scope: pairs where both boxes are among the 5,000 highest-ranked devices of a January list 2017-2019 (the pairs that
can meet on a list), plus controls with a known answer: pairs with the same registration number on their reports and
unlike names (same firm) and pairs of listed boxes of one product code under different owners (different firms).
The model sees the names on the manufacturer reports of each key and today's registered owner, nothing about recalls.
It answers with the relation and the year from which both belonged to one corporate group. `owners.entries(year)`
joins a pair only if the model is sure and that year lies before the list year.
A judged table, not data: the answers come from the model's knowledge of company histories and are not reproducible
from our files. The controls and a read sample say how far to trust it.

Output: bench/owner_pairs_llm.csv. Needs ANTHROPIC_API_KEY in .env (never printed).

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/93_owner_pairs_llm.py [dry]
       dry: print the number of pairs and a sample, and call no model
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, NamedTuple

import anthropic
import numpy as np
import pandas as pd
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import owners  # noqa: E402
from bench import BOX, MODEL_S, Bench  # noqa: E402
from pred_rules import BENCH_DIR, ROOT  # noqa: E402

type Answer = tuple[str, int | None, str, str, int, int]  # the columns ANSWER_COLUMNS of one judged pair

MODEL = "claude-opus-5-5"
PATH = BENCH_DIR / "owner_pairs_llm.csv"
ENV_FILE = ROOT / ".env"
ANSWER_COLUMNS = ["relation", "same_group_since", "confidence", "reason", "tok_in", "tok_out"]
LIST_YEARS = (2017, 2018, 2019)
NAMES_USED_BEFORE = 2020  # only names that appear on a box before this year are shown to the model
NAMES_PER_KEY = 6
TOP_PER_SIDE = 2500  # the 5,000 highest-ranked devices of a January list: 2,500 of each side
CONTROL_SHARE = 0.004  # share of the pairs under different owners that are drawn as controls
CONTROLS_PER_KIND = 60
WORKERS = 6
DRY_SAMPLE = 8
# price per million tokens used for the printed cost estimate
PRICE_IN, PRICE_OUT = 4, 20
PROMPT = """Two groups of adverse event reports about medical devices were filed with the FDA under the manufacturer names below. Decide from what you know about these companies whether group A and group B are the same company.

Group A names: {a}
Group B names: {b}
{owner}
Names can be misspelled, can be a division, a plant, an address or a product. Answer:
- relation "same_company": both are names, divisions, plants or brands of one company and have been for as long as you know (same_group_since = null).
- relation "same_group_after_takeover": they were separate companies and one acquired the other, or a third company acquired both, or they merged. Give same_group_since = the first full calendar year in which both belonged to one corporate group (a deal closed in March 2015 gives 2016).
- relation "different_companies": they do not belong to one corporate group (a supplier or contract manufacturer and its customer are different companies).
- relation "unknown": you cannot tell who one of the groups is.
Give confidence "high" only if you know both companies and, for a takeover, the year. One sentence of reason."""  # noqa: E501


class Verdict(BaseModel):  # noqa: D101 (a docstring would be sent to the model as part of the answer format)
    relation: Literal["same_company", "same_group_after_takeover", "different_companies", "unknown"]
    # first full calendar year in which both belonged to one corporate group; null if always, never or unknown
    same_group_since: int | None
    confidence: Literal["high", "medium", "low"]
    reason: str


class Pair(NamedTuple):
    """The columns of one row of the pair table that the prompt uses."""

    names_a: str
    names_b: str
    owner_today: str


def load_env() -> None:
    """Put the settings of the .env file into the environment; values that are already set stay."""
    for line in ENV_FILE.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip().strip('"'))


def pairs() -> pd.DataFrame:
    """The pairs to judge: a, b (company keys), kind, names_a, names_b, owner_today.

    kind "open": open pairs of `owners.entries` where both boxes are among the highest-ranked devices of a January
    list; "control same number": same registration number on the reports and unlike names; "control different
    owners": a random draw of listed boxes of one product code under different owners.
    """
    bench = Bench(feats=False)
    scores = bench.scores(MODEL_S)
    name_years = pd.read_parquet(BENCH_DIR / "box_name_years.parquet")
    names = (
        name_years[name_years.first_year < NAMES_USED_BEFORE]
        .groupby("firm_key")
        .mfr_n.agg(lambda used: list(used.value_counts().index[:NAMES_PER_KEY]))
        .to_dict()
    )
    box_owner = owners.box_owner()
    name_of_owner: dict[str | None, str] = {}  # owner -> the first of its names in the listings
    for name, owner in owners.lookups().by_name.items():
        name_of_owner.setdefault(owner, name)
    key_owner = box_owner.groupby("firm_key").owner.agg(lambda box_owners: box_owners.mode().iloc[0]).to_dict()

    kind_of_pair: dict[tuple[str, ...], str] = {}
    rng = np.random.default_rng(0)
    for year in LIST_YEARS:
        january = scores[(scores.cohort == year) & (scores["T"] == year * 12 - 1)].sort_values("p", ascending=False)
        top_boxes = pd.concat(
            [january[january.has_hist].head(TOP_PER_SIDE), january[~january.has_hist].head(TOP_PER_SIDE)]
        )
        top = set(map(tuple, top_boxes[BOX].values))
        open_pairs = pd.read_csv(BENCH_DIR / f"box_entries_open_{year}.csv")
        for code, a, b in zip(open_pairs.product_code, open_pairs.a, open_pairs.b):
            if (a, code) in top and (b, code) in top:
                kind_of_pair.setdefault(tuple(sorted((a, b))), "open")
        entries = pd.read_parquet(BENCH_DIR / f"box_entries_{year}.parquet")
        entries = entries[[box in top for box in zip(entries.firm_key, entries.product_code)]]
        for _, code_boxes in entries.groupby("product_code"):
            keys = list(code_boxes.firm_key)
            for i, a in enumerate(keys):
                for b in keys[i + 1 :]:
                    number_a, number_b = code_boxes.reg.iloc[i], code_boxes.reg[code_boxes.firm_key == b].iloc[0]
                    pair = tuple(sorted((a, b)))
                    if pair in kind_of_pair:
                        continue
                    same_number = isinstance(number_a, str) and number_a and number_a == number_b
                    if same_number and not (set(names.get(a, [])) & set(names.get(b, []))):
                        kind_of_pair[pair] = "control same number"
                    elif key_owner.get(a) != key_owner.get(b) and rng.random() < CONTROL_SHARE:
                        kind_of_pair[pair] = "control different owners"

    table = pd.DataFrame([(a, b, kind) for (a, b), kind in kind_of_pair.items()], columns=["a", "b", "kind"])
    table = pd.concat(
        [
            table[table.kind == "open"],
            table[table.kind == "control same number"].head(CONTROLS_PER_KIND),
            table[table.kind == "control different owners"].head(CONTROLS_PER_KIND),
        ]
    )

    def shown_names(key: str) -> str:
        """The names of a key as the model sees them; without report names, the key without its prefix."""
        return "; ".join(names.get(key, [key[2:]]))

    table["names_a"] = table.a.map(shown_names)
    table["names_b"] = table.b.map(shown_names)
    table["owner_today"] = [
        name_of_owner.get(key_owner.get(a), "") if kind == "open" else "" for a, kind in zip(table.a, table.kind)
    ]
    return table.reset_index(drop=True)


def judge(client: anthropic.Anthropic, pair: Pair) -> Answer:
    """Ask the model about one pair. A refusal, a missing answer or an API error gives the relation "unknown"."""
    owner = (
        f"FDA's listing today registers both under the owner: {pair.owner_today}. "
        "That says nothing about earlier years.\n"
        if pair.owner_today
        else ""
    )
    try:
        message = client.messages.parse(
            model=MODEL,
            max_tokens=4000,
            output_format=Verdict,
            messages=[{"role": "user", "content": PROMPT.format(a=pair.names_a, b=pair.names_b, owner=owner)}],
        )
        usage = message.usage
        if message.stop_reason == "refusal" or message.parsed_output is None:
            return (
                "unknown",
                None,
                "low",
                "no answer: " + str(message.stop_reason),
                usage.input_tokens,
                usage.output_tokens,
            )
        verdict = message.parsed_output
        return (
            verdict.relation,
            verdict.same_group_since,
            verdict.confidence,
            verdict.reason,
            usage.input_tokens,
            usage.output_tokens,
        )
    except anthropic.RateLimitError as error:
        return ("unknown", None, "low", "rate limit: " + str(error)[:80], 0, 0)
    except anthropic.APIStatusError as error:
        return ("unknown", None, "low", f"api error {error.status_code}", 0, 0)
    except anthropic.APIConnectionError:
        return ("unknown", None, "low", "connection error", 0, 0)


def main() -> None:
    """Judge every pair and write the table; with `dry` only show the pairs."""
    load_env()
    table = pairs()
    print("pairs to judge:", table.kind.value_counts().to_dict(), flush=True)
    if "dry" in sys.argv:
        print(table.sample(DRY_SAMPLE, random_state=0).to_string())
        sys.exit()
    client = anthropic.Anthropic(max_retries=4)
    with ThreadPoolExecutor(WORKERS) as executor:
        answers = list(executor.map(lambda pair: judge(client, pair), table.itertuples()))
    for i, column in enumerate(ANSWER_COLUMNS):
        table[column] = [answer[i] for answer in answers]
    table["model"] = MODEL
    table.to_csv(PATH, index=False)
    print(
        "tokens in / out:",
        int(table.tok_in.sum()),
        int(table.tok_out.sum()),
        f"| cost about ${(table.tok_in.sum() * PRICE_IN + table.tok_out.sum() * PRICE_OUT) / 1e6:.2f}",
    )
    print(table.groupby("kind").relation.value_counts().to_string())
    print(table.groupby("kind").confidence.value_counts().to_string())


if __name__ == "__main__":
    main()
