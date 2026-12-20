#!/usr/bin/env python3
"""Aggregate the LLM judgements (08_llm_judge.py) into per-sub-tier precision
of the deterministic filter, and cross them with the similarity score the
judge never saw.

  device precision  = share judged SAME_PRODUCT or SAME_FAMILY   (identifier tier claims device identity)
  firm precision    = share judged anything but DIFFERENT_FIRM/UNCLEAR
  problem hit rate  = share judged SAME_PROBLEM (+RELATED)        (what the semantic layer must find)

The pair's sub-tiers are recomputed from the current coverage table (full firm
names), so pairs sampled as T5 that are really same-firm are re-labelled.

Output: data/linking/semantic/judge_summary.json + printed tables
Run: .venv/bin/python scripts/linking/09_judge_summary.py

--set repeat_recalls  (echo design step E2, docs/echo-attribution-2026-09-13.md): aggregate the
  recall-vs-prior-recall judgements of every model found in
  candidates/judge_results_repeat_recalls__<model>.jsonl -> per follow-up recall B: is any prior
  A judged SAME_PROBLEM (B = repeat recall)? by class, by model, model agreement, and against the
  MiniLM reason similarity. Output: candidates/repeat_recalls_summary.json + repeat_recalls_events.csv

--set first_recall_all  (E3 summary, works on partial results): per tier device/problem precision per model,
  known-recall attribution, recall_response, model agreement, MiniLM cross-check, T2 vs T3 test.
  -> candidates/first_recall_all_summary.json
  EXPORT_DISAGREEMENTS=N also writes a hand-grading file: N pairs where the two models disagree on SAME_PROBLEM
  (both directions), plus N/4 where both say SAME_PROBLEM and N/4 where both say UNRELATED as controls, rendered
  with the texts the judges saw -> candidates/hand_grade_first_recall_all.csv
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Any, cast

import pandas as pd
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import LINK, SEM, SUBTIERS, best_tier, build_event, load_recalls, pair_subtiers  # noqa: E402

type ModelTag = str  # name of a judge model as it appears in the result file name
type Summary = dict[str, Any]

C = LINK / "candidates"
DEV_OK = ["SAME_PRODUCT", "SAME_FAMILY"]
FIRM_OK = [*DEV_OK, "SAME_FIRM_OTHER_PRODUCT"]
SAME_OR_RELATED = ["SAME_PROBLEM", "RELATED_PROBLEM"]
VERDICT_COLUMNS = ["device_match", "problem_match", "known_recall", "recall_response"]
FIRM_TIERS = ["T1", "T2", "T3", "T4"]
SIM_BANDS = [-1, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01]
STRONG = 0.6  # similarity of a strong candidate
MIN_PAIRS_PER_SUBTIER = 50
MIN_PAIRS_T2_VS_T3 = 100
EXPORT_SEED = 20260914
EXPORT_DISAGREEMENTS = int(os.environ.get("EXPORT_DISAGREEMENTS", 0))
RELATIONS = ["SAME_PROBLEM", "RELATED_PROBLEM", "DIFFERENT_PROBLEM", "UNCLEAR"]
MONTHS_BETWEEN_BANDS = [-1, 3, 6, 12, 24, 37]
REASON_MODEL = "all-MiniLM-L6-v2"
JUDGE_MODEL = "claude-haiku-4-5"  # judged the stratified sample
LABELLED_SIM_BANDS = [-1, 0.4, 0.5, 0.6, 0.7, 1.01]
SIM_BAND_LABELS = ["<0.40", "0.40-0.50", "0.50-0.60", "0.60-0.70", ">=0.70"]
MIN_PAIRS_PER_CELL = 5
SHOWN_EXAMPLES = 15


def read_verdicts(path: str | Path) -> pd.DataFrame:
    """The judgements of one result file, the last one per pair."""
    with open(path) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return pd.DataFrame(rows).drop_duplicates("pair_id", keep="last")


def verdicts_by_model(pattern: str, strip_labels: bool) -> dict[ModelTag, pd.DataFrame]:
    """The judgements of every model with a result file, indexed by pair id."""
    models: dict[ModelTag, pd.DataFrame] = {}
    for result_file in sorted(glob.glob(str(C / pattern))):
        tag = Path(result_file).stem.split("__", 1)[1]
        verdicts = read_verdicts(result_file)
        if strip_labels:
            for column in VERDICT_COLUMNS:
                verdicts[column] = verdicts[column].astype(str).str.strip()
        models[tag] = verdicts.set_index("pair_id")
    return models


# ------------------------------------------------------------ --set first_recall_all
def known_recall_kind(answer: str) -> str:
    """The answer to the known-recall question; every recall number becomes "ID"."""
    return "ID" if answer[:1].isdigit() else answer


def precision_block(pairs: pd.DataFrame, tag: ModelTag) -> Summary:
    """Device and problem precision of one model on a group of judged pairs."""
    device, problem = pairs[f"device_match_{tag}"], pairs[f"problem_match_{tag}"]
    known_recall, recall_response = pairs[f"known_recall_{tag}"], pairs[f"recall_response_{tag}"]
    has_known = pairs.known_recalls != ""
    same_problem = problem == "SAME_PROBLEM"
    return {
        "n": int(len(pairs)),
        "device_precision_pct": round(100 * float(device.isin(DEV_OK).mean()), 1),
        "same_product_pct": round(100 * float((device == "SAME_PRODUCT").mean()), 1),
        "firm_precision_pct": round(100 * float(device.isin(FIRM_OK).mean()), 1),
        "different_firm_pct": round(100 * float((device == "DIFFERENT_FIRM").mean()), 1),
        "same_problem_pct": round(100 * float(same_problem.mean()), 1),
        "same_or_related_pct": round(100 * float(problem.isin(SAME_OR_RELATED).mean()), 1),
        "pairs_with_known_list_pct": round(100 * float(has_known.mean()), 1),
        "attributed_to_known_recall_pct_of_listed": round(
            100 * float(known_recall[has_known].str.match(r"\d+").mean()), 1
        )
        if has_known.any()
        else None,
        "attributed_and_same_problem_for_B_pct_of_listed": round(
            100 * float((known_recall[has_known].str.match(r"\d+") & (problem[has_known] == "SAME_PROBLEM")).mean()),
            1,
        )
        if has_known.any()
        else None,
        "recall_response_yes_pct": round(100 * float((recall_response == "YES").mean()), 1),
        "same_problem_below_sim_060_share_pct": round(
            100 * float((same_problem & (pairs.sim < STRONG)).sum() / max(1, same_problem.sum())), 1
        ),
    }


def model_summary(pairs: pd.DataFrame, tag: ModelTag) -> Summary:
    """Everything one model says about its judged pairs: precision per tier and sub-tier, events, similarity bands."""
    judged = pairs[pairs[f"device_match_{tag}"] != ""]
    events = judged.groupby("res_event_number").agg(
        cls=("class", "first"),
        any_same=(f"problem_match_{tag}", lambda labels: (labels == "SAME_PROBLEM").any()),
        n=("pair_id", "size"),
    )
    summary: Summary = {
        "judged_pairs": int(len(judged)),
        "events_touched": int(len(events)),
        "all": precision_block(judged, tag),
        "by_tier": {
            tier: precision_block(judged[judged.tier == tier], tag)
            for tier in FIRM_TIERS
            if (judged.tier == tier).any()
        },
        "by_subtier": {
            subtier: precision_block(group, tag)
            for subtier, group in judged.groupby("subtier")
            if len(group) >= MIN_PAIRS_PER_SUBTIER
        },
        "events_with_same_problem_pair_pct": round(100 * float(events.any_same.mean()), 1),
        "events_with_same_problem_pair_by_class_pct": {
            name: round(100 * float(group.any_same.mean()), 1) for name, group in events.groupby("cls")
        },
        "same_problem_pct_by_sim_band": {
            str(band): {
                "n": int(len(group)),
                "same_problem_pct": round(100 * float((group[f"problem_match_{tag}"] == "SAME_PROBLEM").mean()), 1),
            }
            for band, group in judged.groupby(pd.cut(judged.sim, SIM_BANDS), observed=True)
        },
        "known_recall_values": judged[f"known_recall_{tag}"].map(known_recall_kind).value_counts().to_dict(),
    }
    # T2 vs T3 test on this model
    t2, t3 = judged[judged.tier == "T2"], judged[judged.tier == "T3"]
    if len(t2) >= MIN_PAIRS_T2_VS_T3 and len(t3) >= MIN_PAIRS_T2_VS_T3:
        summary["t2_vs_t3"] = {
            name: {
                "n": int(len(group)),
                "device_precision_pct": precision_block(group, tag)["device_precision_pct"],
                "same_product_pct": precision_block(group, tag)["same_product_pct"],
                "same_problem_pct": precision_block(group, tag)["same_problem_pct"],
            }
            for name, group in (("T2", t2), ("T3", t3))
        }
    return summary


def model_agreement(pairs: pd.DataFrame, a: ModelTag, b: ModelTag) -> Summary:
    """Agreement of the first two models on the pairs both judged; {} if there is none."""
    both = pairs[(pairs[f"device_match_{a}"] != "") & (pairs[f"device_match_{b}"] != "")]
    if not len(both):
        return {}
    same_a, same_b = both[f"problem_match_{a}"] == "SAME_PROBLEM", both[f"problem_match_{b}"] == "SAME_PROBLEM"
    known_a, known_b = both[f"known_recall_{a}"], both[f"known_recall_{b}"]
    agreement = {
        "pairs_judged_by_both": int(len(both)),
        "device_exact_pct": round(100 * float((both[f"device_match_{a}"] == both[f"device_match_{b}"]).mean()), 1),
        "device_ok_binary_pct": round(
            100 * float((both[f"device_match_{a}"].isin(DEV_OK) == both[f"device_match_{b}"].isin(DEV_OK)).mean()), 1
        ),
        "problem_exact_pct": round(100 * float((both[f"problem_match_{a}"] == both[f"problem_match_{b}"]).mean()), 1),
        "same_problem_binary_pct": round(100 * float((same_a == same_b).mean()), 1),
        "same_problem_both_pct": round(100 * float((same_a & same_b).mean()), 2),
        "same_problem_either_pct": round(100 * float((same_a | same_b).mean()), 2),
        "known_recall_exact_pct": round(100 * float((known_a == known_b).mean()), 1),
        "known_recall_binary_attributed_pct": round(
            100 * float((known_a.str.match(r"\d+") == known_b.str.match(r"\d+")).mean()), 1
        ),
        "problem_crosstab": pd.crosstab(both[f"problem_match_{a}"], both[f"problem_match_{b}"]).to_dict(),
    }
    events = both.groupby("res_event_number").agg(
        cls=("class", "first"),
        both=("pair_id", lambda ids: bool((same_a & same_b)[ids.index].any())),
        either=("pair_id", lambda ids: bool((same_a | same_b)[ids.index].any())),
    )
    return {
        "agreement": agreement,
        "events_with_same_problem_pair_pct": {
            "both_models": round(100 * float(events.both.mean()), 1),
            "either_model": round(100 * float(events.either.mean()), 1),
            "both_by_class": {name: round(100 * float(group.both.mean()), 1) for name, group in events.groupby("cls")},
            "events_covered": int(len(events)),
        },
    }


def export_disagreements(pairs: pd.DataFrame, a: ModelTag, b: ModelTag, n: int) -> Summary:
    """Write pairs for hand grading: disagreements on SAME_PROBLEM in both directions plus two control groups."""
    both = pairs[(pairs[f"device_match_{a}"] != "") & (pairs[f"device_match_{b}"] != "")].copy()
    same_a, same_b = both[f"problem_match_{a}"] == "SAME_PROBLEM", both[f"problem_match_{b}"] == "SAME_PROBLEM"
    both_unrelated = (both[f"problem_match_{a}"] == "UNRELATED") & (both[f"problem_match_{b}"] == "UNRELATED")
    seed = EXPORT_SEED
    pick = pd.concat(
        [
            both[same_a & ~same_b]
            .sample(n=min(n // 2, int((same_a & ~same_b).sum())), random_state=seed)
            .assign(stratum=f"same_{a}_only"),
            both[~same_a & same_b]
            .sample(n=min(n // 2, int((~same_a & same_b).sum())), random_state=seed)
            .assign(stratum=f"same_{b}_only"),
            both[same_a & same_b]
            .sample(n=min(n // 4, int((same_a & same_b).sum())), random_state=seed)
            .assign(stratum="both_same"),
            both[both_unrelated].sample(n=n // 4, random_state=seed).assign(stratum="both_unrelated"),
        ]
    )
    by_event, _ = load_recalls()
    coverage = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
    firm_matches = dict(zip(coverage.res_event_number, coverage.firm_matches))
    narrative = (
        pd.read_csv(
            C / "narratives_first_recall_all.csv.gz",
            dtype=str,
            keep_default_na=False,
            usecols=["mdr_report_key", "narrative"],
        )
        .drop_duplicates("mdr_report_key")
        .set_index("mdr_report_key")
        .narrative
    )
    report_columns = ["mfr", "brand", "model", "catalog", "date_received"]
    index_rows = (
        pd.read_csv(
            C / "index_rows_first_recall_all.csv.gz",
            dtype=str,
            keep_default_na=False,
            usecols=["mdr_report_key", *report_columns],
        )
        .drop_duplicates("mdr_report_key")
        .set_index("mdr_report_key")
    )
    events = {
        event: build_event(by_event[event], firm_matches.get(event, "")) for event in pick.res_event_number.unique()
    }
    pick["recall_firm"] = pick.res_event_number.map(lambda event: events[event]["firm"])
    pick["recall_product"] = pick.res_event_number.map(lambda event: events[event]["product_description"][:300])
    pick["recall_reason"] = pick.res_event_number.map(lambda event: events[event]["reason"][:800])
    for column in report_columns:
        pick[f"report_{column}"] = pick.mdr_report_key.map(index_rows[column]) if column in index_rows else ""
    pick["report_narrative"] = (
        pick.mdr_report_key.map(narrative).fillna("").str.replace(r"\(B\)\(\d\)", " ", regex=True).str.slice(0, 1200)
    )
    pick["human_problem_match"] = ""  # SAME_PROBLEM | RELATED_PROBLEM | UNRELATED | UNCLEAR
    pick["human_note"] = ""
    columns = [
        "pair_id",
        "stratum",
        "res_event_number",
        "tier",
        "subtier",
        "sim",
        "recall_firm",
        "recall_product",
        "recall_reason",
        "report_date_received",
        "report_mfr",
        "report_brand",
        "report_model",
        "report_catalog",
        "report_narrative",
        f"problem_match_{a}",
        f"problem_match_{b}",
        f"device_match_{a}",
        f"device_match_{b}",
        "human_problem_match",
        "human_note",
    ]
    pick = pick.sample(frac=1, random_state=seed)[columns]
    pick.to_csv(C / "hand_grade_first_recall_all.csv", index=False)
    return {
        "file": str(C / "hand_grade_first_recall_all.csv"),
        "n": int(len(pick)),
        "strata": pick.stratum.value_counts().to_dict(),
    }


def first_recall_all_summary() -> None:
    """--set first_recall_all: summary of the judged first-recall candidates, per model and between models."""
    pairs = pd.read_csv(C / "judge_sample_first_recall_all.csv.gz", dtype=str, keep_default_na=False)
    models = verdicts_by_model("judge_results_first_recall_all__*.jsonl", strip_labels=True)
    tags = list(models)
    print("models:", {tag: len(verdicts) for tag, verdicts in models.items()})
    for tag in tags:
        for column in VERDICT_COLUMNS:
            pairs[f"{column}_{tag}"] = pairs.pair_id.map(models[tag][column]).fillna("")
    scores = pd.read_parquet(
        C / "scores_first_recall_all.parquet", columns=["res_event_number", "mdr_report_key", "sim"]
    )
    pairs = pairs.merge(
        scores.drop_duplicates(["res_event_number", "mdr_report_key"]),
        on=["res_event_number", "mdr_report_key"],
        how="left",
    )
    out: Summary = {
        "n_pairs_total": int(len(pairs)),
        "n_events": int(pairs.res_event_number.nunique()),
        "models": tags,
    }
    for tag in tags:
        out[tag] = model_summary(pairs, tag)
    if len(tags) >= 2:
        out.update(model_agreement(pairs, tags[0], tags[1]))
    if EXPORT_DISAGREEMENTS and len(tags) >= 2:
        out["hand_grade_export"] = export_disagreements(pairs, tags[0], tags[1], EXPORT_DISAGREEMENTS)
    with open(C / "first_recall_all_summary.json", "w") as handle:
        json.dump(out, handle, indent=1, default=str)
    print(json.dumps({name: value for name, value in out.items() if name not in tags}, indent=1, default=str))
    shown = [
        "n",
        "device_precision_pct",
        "same_product_pct",
        "different_firm_pct",
        "same_problem_pct",
        "attributed_to_known_recall_pct_of_listed",
        "recall_response_yes_pct",
    ]
    for tag in tags:
        print(f"\n{tag}: judged {out[tag]['judged_pairs']:,} pairs, {out[tag]['events_touched']:,} events")
        print(pd.DataFrame(out[tag]["by_tier"]).T[shown].to_string())
        print(
            " events with >=1 same-problem pair:",
            out[tag]["events_with_same_problem_pair_pct"],
            out[tag]["events_with_same_problem_pair_by_class_pct"],
        )
        print(
            " same-problem % by sim band:",
            {band: block["same_problem_pct"] for band, block in out[tag]["same_problem_pct_by_sim_band"].items()},
        )


# ------------------------------------------------------------ --set repeat_recalls
def reason_similarity(pairs: pd.DataFrame) -> list[float]:
    """MiniLM similarity of the reasons of a recall and its earlier recall, per pair (the judge never saw it)."""
    events = sorted(set(pairs.res_event_number) | set(pairs.prior))
    reason = dict(zip(pairs.res_event_number, pairs.B_reason))
    reason.update(dict(zip(pairs.prior, pairs.A_reason)))
    model = SentenceTransformer(REASON_MODEL, device="mps")
    vectors = model.encode(
        [reason.get(event, "") for event in events], batch_size=256, normalize_embeddings=True, show_progress_bar=False
    )
    embedding = dict(zip(events, vectors))
    return [float(embedding[later] @ embedding[earlier]) for later, earlier in zip(pairs.res_event_number, pairs.prior)]


def repeat_model_summary(pairs: pd.DataFrame, tag: ModelTag) -> Summary:
    """What one model says about the recall pairs: relation shares, repeat recalls per event, by similarity and gap."""
    judged = pairs[pairs[f"rel_{tag}"] != ""]
    same = judged[f"rel_{tag}"] == "SAME_PROBLEM"
    events = judged.groupby("res_event_number").agg(
        cls=("B_class", "first"),
        any_same=(f"rel_{tag}", lambda labels: (labels == "SAME_PROBLEM").any()),
        any_related=(f"rel_{tag}", lambda labels: labels.isin(SAME_OR_RELATED).any()),
        any_expansion=(f"exp_{tag}", lambda labels: (labels == "YES").any()),
        n_priors=("prior", "size"),
    )
    return {
        "n_pairs": int(len(judged)),
        "n_events": int(len(events)),
        "pair_relation_pct": {
            relation: round(100 * float((judged[f"rel_{tag}"] == relation).mean()), 1) for relation in RELATIONS
        },
        "pair_expansion_yes_pct": round(100 * float((judged[f"exp_{tag}"] == "YES").mean()), 1),
        "events_with_same_problem_prior_pct": round(100 * float(events.any_same.mean()), 1),
        "events_with_same_or_related_prior_pct": round(100 * float(events.any_related.mean()), 1),
        "events_with_expansion_prior_pct": round(100 * float(events.any_expansion.mean()), 1),
        "events_with_same_problem_prior_by_class_pct": {
            name: round(100 * float(group.any_same.mean()), 1) for name, group in events.groupby("cls")
        },
        "same_problem_pct_by_sim_band": {
            str(band): {
                "n": int(len(group)),
                "same_problem_pct": round(100 * float((group[f"rel_{tag}"] == "SAME_PROBLEM").mean()), 1),
            }
            for band, group in judged.groupby(pd.cut(judged.sim, SIM_BANDS), observed=True)
        },
        "same_problem_pct_by_months_between": {
            str(band): round(100 * float((group[f"rel_{tag}"] == "SAME_PROBLEM").mean()), 1)
            for band, group in judged.groupby(pd.cut(judged.months_between, MONTHS_BETWEEN_BANDS), observed=True)
        },
        "same_problem_share_of_pairs_below_sim_060_pct": round(
            100 * float((same & (judged.sim < STRONG)).sum() / max(1, same.sum())), 1
        ),
    }


def repeat_recalls_summary() -> None:
    """--set repeat_recalls: is a recall a repeat of an earlier recall of the same firm and product code?"""
    pairs = pd.read_csv(C / "judge_sample_repeat_recalls.csv.gz", dtype=str, keep_default_na=False)
    pairs["months_between"] = pairs.months_between.astype(float)
    models = verdicts_by_model("judge_results_repeat_recalls__*.jsonl", strip_labels=False)
    print("models:", {tag: len(verdicts) for tag, verdicts in models.items()})
    for tag, verdicts in models.items():
        pairs[f"rel_{tag}"] = pairs.pair_id.map(verdicts.relation).fillna("")
        pairs[f"exp_{tag}"] = pairs.pair_id.map(verdicts.expansion).fillna("")
    pairs["sim"] = reason_similarity(pairs)

    tags = list(models)
    judged = pairs[(pairs[[f"rel_{tag}" for tag in tags]] != "").all(axis=1)] if tags else pairs.iloc[0:0]
    out: Summary = {
        "n_pairs": int(len(pairs)),
        "n_events": int(pairs.res_event_number.nunique()),
        "models": tags,
        "n_pairs_judged_by_all_models": int(len(judged)),
    }
    for tag in tags:
        out[tag] = repeat_model_summary(pairs, tag)
    if len(tags) >= 2 and len(judged):
        a, b = tags[0], tags[1]
        same_a, same_b = judged[f"rel_{a}"] == "SAME_PROBLEM", judged[f"rel_{b}"] == "SAME_PROBLEM"
        out["agreement"] = {
            "pairs": int(len(judged)),
            "relation_exact_pct": round(100 * float((judged[f"rel_{a}"] == judged[f"rel_{b}"]).mean()), 1),
            "same_problem_binary_pct": round(100 * float((same_a == same_b).mean()), 1),
            "same_problem_both_pct": round(100 * float((same_a & same_b).mean()), 1),
            "same_problem_either_pct": round(100 * float((same_a | same_b).mean()), 1),
            "crosstab": pd.crosstab(judged[f"rel_{a}"], judged[f"rel_{b}"]).to_dict(),
        }
        events = judged.groupby("res_event_number").agg(
            cls=("B_class", "first"),
            both=("pair_id", lambda ids: bool((same_a & same_b)[ids.index].any())),
            either=("pair_id", lambda ids: bool((same_a | same_b)[ids.index].any())),
        )
        out["events_repeat_pct"] = {
            "both_models_agree": round(100 * float(events.both.mean()), 1),
            "either_model": round(100 * float(events.either.mean()), 1),
            "both_by_class": {name: round(100 * float(group.both.mean()), 1) for name, group in events.groupby("cls")},
        }
        events.to_csv(C / "repeat_recalls_events.csv")
    pairs.to_csv(C / "repeat_recalls_joined.csv.gz", index=False)
    with open(C / "repeat_recalls_summary.json", "w") as handle:
        json.dump(out, handle, indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


# ------------------------------------------------------------ default: the stratified sample
def block(frame: pd.DataFrame) -> Summary:
    """Device precision, problem hit rate and median similarity of a group of judged pairs."""
    return {
        "n": int(len(frame)),
        "device_precision_pct": round(100 * frame.device_match.isin(DEV_OK).mean(), 1),
        "same_product_pct": round(100 * (frame.device_match == "SAME_PRODUCT").mean(), 1),
        "firm_precision_pct": round(100 * frame.device_match.isin(FIRM_OK).mean(), 1),
        "different_firm_pct": round(100 * (frame.device_match == "DIFFERENT_FIRM").mean(), 1),
        "unclear_device_pct": round(100 * (frame.device_match == "UNCLEAR").mean(), 1),
        "same_problem_pct": round(100 * (frame.problem_match == "SAME_PROBLEM").mean(), 1),
        "same_or_related_problem_pct": round(100 * frame.problem_match.isin(SAME_OR_RELATED).mean(), 1),
        "median_sim": round(float(frame.sim.median()), 3),
    }


def with_current_subtiers(judged: pd.DataFrame) -> pd.DataFrame:
    """Re-derive the sub-tiers of every judged pair with the current (untruncated) firm names.

    Adds subtiers_now, best_tier_now and top_sub: the sampled sub-tier stays the stratum; the most specific sub-tier
    the pair satisfies is 'top_sub'.
    """
    coverage = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
    firm_matches = dict(zip(coverage.res_event_number, coverage.firm_matches))
    by_event, _ = load_recalls()
    index_rows = pd.read_csv(SEM / "pool_index_rows.csv.gz", dtype=str, keep_default_na=False).set_index(
        "mdr_report_key"
    )
    events = {
        event: build_event(by_event[event], firm_matches.get(event, "")) for event in judged.res_event_number.unique()
    }
    subtiers: list[set[str]] = []
    for pair in judged.itertuples(index=False):
        report_key = cast(str, pair.mdr_report_key)
        if report_key in index_rows.index:
            report = cast(dict[str, Any], cast(pd.Series, index_rows.loc[report_key]).to_dict())
            subtiers.append(pair_subtiers(events[cast(str, pair.res_event_number)], report))
        else:
            subtiers.append(set())
    judged["subtiers_now"] = [";".join(sorted(subs)) for subs in subtiers]
    judged["best_tier_now"] = [best_tier(subs) for subs in subtiers]
    rank = {subtier: position for position, subtier in enumerate(SUBTIERS)}
    judged["top_sub"] = [min(subs, key=rank.get) if subs else "none" for subs in subtiers]  # pyright: ignore[reportCallIssue, reportArgumentType]
    return judged


def stratified_sample_summary() -> None:
    """Default: precision of every sub-tier on the stratified judged sample, crossed with the similarity score."""
    sample = pd.read_csv(SEM / "judge_sample.csv", dtype=str, keep_default_na=False)
    judged = sample.merge(read_verdicts(SEM / "judge_results.jsonl"), on="pair_id", how="inner")
    judged = judged[judged.device_match != "ERROR"]
    judged["sim"] = judged.sim.astype(float)
    judged = with_current_subtiers(judged)

    out: Summary = {
        "n_judged": int(len(judged)),
        "model": JUDGE_MODEL,
        "by_sampled_subtier": {
            subtier: block(judged[judged.subtier == subtier])
            for subtier in SUBTIERS
            if (judged.subtier == subtier).any()
        },
        "by_most_specific_subtier_now": {
            subtier: block(judged[judged.top_sub == subtier])
            for subtier in [*SUBTIERS, "none"]
            if (judged.top_sub == subtier).any()
        },
        "by_tier_now": {
            tier: block(judged[judged.best_tier_now == tier])
            for tier in ["T1", "T2", "T3", "T4", "T5", "T0"]
            if (judged.best_tier_now == tier).any()
        },
    }
    # similarity vs judged problem match (the judge never saw sim)
    judged["band"] = pd.cut(judged.sim, LABELLED_SIM_BANDS, labels=SIM_BAND_LABELS)
    out["problem_match_by_sim_band"] = {
        str(band): {
            "n": int(len(group)),
            "same_problem_pct": round(100 * (group.problem_match == "SAME_PROBLEM").mean(), 1),
            "same_or_related_pct": round(100 * group.problem_match.isin(SAME_OR_RELATED).mean(), 1),
        }
        for band, group in judged.groupby("band", observed=True)
    }
    # tier x band: where do the true problem matches sit?
    out["same_problem_pct_by_tier_and_band"] = {
        tier: {
            str(band): round(100 * (group.problem_match == "SAME_PROBLEM").mean(), 1)
            for band, group in judged[judged.best_tier_now == tier].groupby("band", observed=True)
            if len(group) >= MIN_PAIRS_PER_CELL
        }
        for tier in ["T1", "T2", "T3", "T4", "T5"]
    }
    out["relabelled_by_full_firm_names"] = {
        "sampled_as_code_now_higher": int(((judged.subtier == "code") & (judged.best_tier_now != "T5")).sum()),
        "total_changed_best_tier": int((judged.best_tier_now != judged.tier).sum()),
    }
    # failure examples: DIFFERENT_FIRM judged inside T1-T4, for inspection
    wrong_firm = judged[(judged.best_tier_now.isin(FIRM_TIERS)) & (judged.device_match == "DIFFERENT_FIRM")]
    example_columns = ["top_sub", "recall_firm", "report_mfr", "report_brand", "rationale"]
    out["different_firm_inside_T1_T4_examples"] = (
        wrong_firm[["pair_id", *example_columns]].head(SHOWN_EXAMPLES).to_dict("records")
    )
    judged.to_csv(SEM / "judge_results_joined.csv", index=False)
    with open(SEM / "judge_summary.json", "w") as handle:
        json.dump(out, handle, indent=1)

    pd.set_option("display.width", 200)
    print(f"judged pairs: {len(judged)}\n")
    print("by sampled sub-tier:")
    print(pd.DataFrame(out["by_sampled_subtier"]).T.to_string())
    print("\nby most specific sub-tier the pair satisfies (full firm names):")
    print(pd.DataFrame(out["by_most_specific_subtier_now"]).T.to_string())
    print("\nby tier:")
    print(pd.DataFrame(out["by_tier_now"]).T.to_string())
    print("\nproblem match by similarity band (judge blind to sim):")
    print(pd.DataFrame(out["problem_match_by_sim_band"]).T.to_string())
    print("\nsame-problem % by tier x band:")
    print(pd.DataFrame(out["same_problem_pct_by_tier_and_band"]).T.to_string())
    print("\nrelabelled:", out["relabelled_by_full_firm_names"])
    print("\nDIFFERENT_FIRM inside T1-T4:")
    print(wrong_firm[example_columns].to_string(index=False))


def main() -> None:
    """Summarise the judged set given with --set, or the stratified sample."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="")
    args = parser.parse_args()
    if args.set == "first_recall_all":
        first_recall_all_summary()
    elif args.set == "repeat_recalls":
        repeat_recalls_summary()
    else:
        stratified_sample_summary()


if __name__ == "__main__":
    main()
