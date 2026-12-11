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
Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/93_owner_pairs_llm.py"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, Optional

import anthropic
import numpy as np
import pandas as pd
from pydantic import BaseModel

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
import owners  # noqa: E402
from bench import BOX, OUT, Bench, S  # noqa: E402

MODEL = "claude-opus-5-5"
PATH = OUT + "owner_pairs_llm.csv"
for line in open(ROOT + "/.env").read().splitlines():
    if "=" in line and not line.strip().startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"'))


class Verdict(BaseModel):
    relation: Literal["same_company", "same_group_after_takeover", "different_companies", "unknown"]
    same_group_since: Optional[int]   # first full calendar year in which both belonged to one corporate group; null if always, never or unknown
    confidence: Literal["high", "medium", "low"]
    reason: str


PROMPT = """Two groups of adverse event reports about medical devices were filed with the FDA under the manufacturer names below. Decide from what you know about these companies whether group A and group B are the same company.

Group A names: {a}
Group B names: {b}
{owner}
Names can be misspelled, can be a division, a plant, an address or a product. Answer:
- relation "same_company": both are names, divisions, plants or brands of one company and have been for as long as you know (same_group_since = null).
- relation "same_group_after_takeover": they were separate companies and one acquired the other, or a third company acquired both, or they merged. Give same_group_since = the first full calendar year in which both belonged to one corporate group (a deal closed in March 2015 gives 2016).
- relation "different_companies": they do not belong to one corporate group (a supplier or contract manufacturer and its customer are different companies).
- relation "unknown": you cannot tell who one of the groups is.
Give confidence "high" only if you know both companies and, for a takeover, the year. One sentence of reason."""


def pairs():
    B = Bench(feats=False)
    sc = B.scores(S)
    N = pd.read_parquet(OUT + "box_name_years.parquet")
    names = N[N.first_year < 2020].groupby("firm_key").mfr_n.agg(lambda s: list(s.value_counts().index[:6])).to_dict()
    bo = owners.box_owner()
    _, name, _ = owners.lookups()
    oname = {}
    for n, o in name.items():
        oname.setdefault(o, n)
    key_owner = bo.groupby("firm_key").owner.agg(lambda s: s.mode().iloc[0]).to_dict()
    rows, rng = {}, np.random.default_rng(0)
    for yr in (2017, 2018, 2019):
        J = sc[(sc.cohort == yr) & (sc["T"] == yr * 12 - 1)].sort_values("p", ascending=False)
        top = set(map(tuple, pd.concat([J[J.has_hist].head(2500), J[~J.has_hist].head(2500)])[BOX].values))
        O = pd.read_csv(OUT + f"box_entries_open_{yr}.csv")
        for c, a, b in zip(O.product_code, O.a, O.b):
            if (a, c) in top and (b, c) in top:
                rows.setdefault(tuple(sorted((a, b))), "open")
        E = pd.read_parquet(OUT + f"box_entries_{yr}.parquet")
        E = E[[t in top for t in zip(E.firm_key, E.product_code)]]
        for code, g in E.groupby("product_code"):
            ks = list(g.firm_key)
            for i, a in enumerate(ks):
                for b in ks[i + 1:]:
                    ra, rb_ = g.reg.iloc[i], g.reg[g.firm_key == b].iloc[0]
                    k = tuple(sorted((a, b)))
                    if k in rows:
                        continue
                    if isinstance(ra, str) and ra and ra == rb_ and not (set(names.get(a, [])) & set(names.get(b, []))):
                        rows[k] = "control same number"
                    elif key_owner.get(a) != key_owner.get(b) and rng.random() < 0.004:
                        rows[k] = "control different owners"
    P = pd.DataFrame([(a, b, kind) for (a, b), kind in rows.items()], columns=["a", "b", "kind"])
    P = pd.concat([P[P.kind == "open"], P[P.kind == "control same number"].head(60), P[P.kind == "control different owners"].head(60)])
    P["names_a"] = P.a.map(lambda k: "; ".join(names.get(k, [k[2:]])))
    P["names_b"] = P.b.map(lambda k: "; ".join(names.get(k, [k[2:]])))
    P["owner_today"] = [oname.get(key_owner.get(a), "") if kind == "open" else "" for a, kind in zip(P.a, P.kind)]
    return P.reset_index(drop=True)


def judge(client, r):
    owner = f"FDA's listing today registers both under the owner: {r.owner_today}. That says nothing about earlier years.\n" if r.owner_today else ""
    try:
        m = client.messages.parse(model=MODEL, max_tokens=4000, output_format=Verdict,
                                  messages=[{"role": "user", "content": PROMPT.format(a=r.names_a, b=r.names_b, owner=owner)}])
        if m.stop_reason == "refusal" or m.parsed_output is None:
            return ("unknown", None, "low", "no answer: " + str(m.stop_reason), m.usage.input_tokens, m.usage.output_tokens)
        v = m.parsed_output
        return (v.relation, v.same_group_since, v.confidence, v.reason, m.usage.input_tokens, m.usage.output_tokens)
    except anthropic.RateLimitError as e:
        return ("unknown", None, "low", "rate limit: " + str(e)[:80], 0, 0)
    except anthropic.APIStatusError as e:
        return ("unknown", None, "low", f"api error {e.status_code}", 0, 0)
    except anthropic.APIConnectionError:
        return ("unknown", None, "low", "connection error", 0, 0)


if __name__ == "__main__":
    P = pairs()
    print("pairs to judge:", P.kind.value_counts().to_dict(), flush=True)
    if "dry" in sys.argv:
        print(P.sample(8, random_state=0).to_string()); sys.exit()
    client = anthropic.Anthropic(max_retries=4)
    with ThreadPoolExecutor(6) as ex:
        out = list(ex.map(lambda r: judge(client, r), P.itertuples()))
    for i, c in enumerate(["relation", "same_group_since", "confidence", "reason", "tok_in", "tok_out"]):
        P[c] = [o[i] for o in out]
    P["model"] = MODEL
    P.to_csv(PATH, index=False)
    print("tokens in / out:", int(P.tok_in.sum()), int(P.tok_out.sum()), f"| cost about ${(P.tok_in.sum() * 4 + P.tok_out.sum() * 20) / 1e6:.2f}")
    print(P.groupby("kind").relation.value_counts().to_string())
    print(P.groupby("kind").confidence.value_counts().to_string())
