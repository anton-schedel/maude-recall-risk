#!/usr/bin/env python3
"""Phase C of the semantic step: embed pooled report narratives and each
recall's reason_for_recall (all-MiniLM-L6-v2, normalized), score cosine
similarity inside the identifier pools, and answer three questions:

 1. Does identifier tier predict semantic relevance?  Similarity distribution
    per tier (T1..T5) across ~300 sampled events, vs the T5 category background.
 2. Where do the June hand-graded pairs land?  For each graded pair (PLAUSIBLE /
    BORDERLINE / SPURIOUS): its similarity under this embedding, its identifier
    tier relative to the recall, and its rank inside the event's pool.
    -> precision-by-tier x similarity-band table on real labels.
 3. Candidate lists: per event, top-10 reports by similarity with tier + score.

Design rule from the feasibility phase (docs/archive/FINDINGS-feasibility-2026-05-to-08.md):
score narrative-vs-reason text only (no brand / model tokens in the embedding input).

Inputs : data/linking/semantic/{pool_members.csv.gz, narratives.csv.gz,
          events_meta.json}; data/audit_labels/extended_precision_graded_reason_only_stale.csv
Outputs: data/linking/semantic/{scores.csv.gz, tier_similarity_summary.json,
          graded_pairs_scored.csv, top10_candidates.csv}
Run: .venv/bin/python scripts/linking/05_semantic_similarity.py

SET=first_recall_all : score the candidate table (03, EVENTS=all) for the first-recall benchmark
events instead of the 310-event pool sample. Needs candidates/narratives_<SET>.csv.gz (04 with
KEYS=...). Writes candidates/scores_<SET>.parquet + summary.
SET=report_sample : text attribution of the report sample (03 PAIRS_SAMPLE): echo or recall ahead?
See report_attribution() below. Needs candidates/narratives_report_sample.csv.gz (04 with KEYS=...).
"""

import gzip
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import LINK, first_recall_events  # noqa: E402

type EventMeta = dict[str, dict[str, Any]]  # res_event_number -> stratum, firm, codes, init_ord, class, reason
type Side = str  # "prior" (recall before receipt) or "forward" (recall after receipt)
type GridRow = dict[str, Any]  # one (floor, margin) setting of the decision rule with its validation numbers

ROOT = Path(__file__).resolve().parents[2]
SEM = ROOT / "data" / "linking" / "semantic"
CAND = ROOT / "data" / "linking" / "candidates"
GRADED = ROOT / "data" / "audit_labels" / "extended_precision_graded_reason_only_stale.csv"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TIER_ORDER = ["T1", "T2", "T3", "T4", "T5"]

SET = os.environ.get("SET", "")
CLASSIFY_ONLY = bool(os.environ.get("CLASSIFY_ONLY"))  # report sample: reuse the scored pairs, embed nothing
RULE = os.environ.get("RULE")  # report sample: "<floor>,<margin>" instead of the rule chosen from the grid

MIN_NARRATIVE_CHARS = 20
MAX_TEXT_CHARS = 2000
EMBED_CHUNK = 50_000
PAIR_CHUNK = 1_000_000
STRONG = 0.6  # similarity of a strong candidate
DAYS_PER_MONTH = 30.44
SIM_BANDS = [-1, 0.4, 0.5, 0.6, 0.7, 1.01]
SIM_BAND_LABELS = ["<0.40", "0.40-0.50", "0.50-0.60", "0.60-0.70", ">=0.70"]
RULE_FLOORS = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
RULE_MARGINS = (0.0, 0.05, 0.10, 0.15)
MIN_BALANCED_ACCURACY = 0.80
REPORT_CLASSES = ["echo", "T1", "T2", "T3", "T4", "undecided", "none"]
FORWARD_CLASSES = REPORT_CLASSES[1:5]
TOP_CANDIDATES = 10
SHOWN_TEXT_CHARS = 300


class PoolInputs(NamedTuple):
    """The pools to score."""

    members: pd.DataFrame  # res_event_number, stratum, tier, subtier, mdr_report_key, day, days_before_recall
    narratives: pd.DataFrame  # mdr_report_key, narrative (+ report columns in the sample mode)
    meta: EventMeta


class Rule(NamedTuple):
    """The text rule that decides between an earlier recall and a recall ahead."""

    floor: float  # least similarity of the winning side
    margin: float  # least lead of the winning side over the other


def load_model() -> SentenceTransformer:
    """The sentence embedding model, on the Apple GPU if there is one."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(MODEL).to(device)
    print(f"model on {device}", flush=True)
    return model


def clean(text: str | None) -> str:
    """Text as it is embedded: redaction markers removed, single blanks, at most 2,000 characters."""
    text = re.sub(r"\(B\)\(\d\)", " ", text or "", flags=re.I)  # redaction markers carry no meaning
    return re.sub(r"\s+", " ", text).strip()[:MAX_TEXT_CHARS]


def embed_chunked(model: SentenceTransformer, text_series: pd.Series, chunk: int = EMBED_CHUNK) -> np.ndarray:
    """Normalised MiniLM embeddings, 50k texts at a time (1.2M narratives as one list exceeded RAM)."""
    dimension = cast(int, model.get_sentence_embedding_dimension())
    embeddings = np.zeros((len(text_series), dimension), dtype=np.float32)
    for start in range(0, len(text_series), chunk):
        texts = [clean(text) for text in text_series.iloc[start : start + chunk].tolist()]
        embeddings[start : start + len(texts)] = model.encode(
            texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
        )
        print(f"  embedded {min(start + chunk, len(text_series)):,}/{len(text_series):,}", flush=True)
    return embeddings


def embed_reasons(model: SentenceTransformer, meta: EventMeta, events: list[str]) -> np.ndarray:
    """Normalised embeddings of the recall reasons of the given events, in their order."""
    return model.encode(
        [clean(meta[event]["reason"]) for event in events],
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def tier_name(rank: int) -> str:
    """Tier of a rank in TIER_ORDER."""
    return TIER_ORDER[rank]


def year_of_day(ordinal: int) -> int:
    """Calendar year of an ordinal day."""
    return pd.Timestamp.fromordinal(int(ordinal)).year


def with_narrative(narratives: pd.DataFrame) -> pd.DataFrame:
    """One row per report whose narrative has at least 20 characters."""
    return narratives[narratives.narrative.str.len() >= MIN_NARRATIVE_CHARS].drop_duplicates("mdr_report_key")


def read_json(path: Path) -> Any:  # noqa: ANN401
    """The content of a JSON file."""
    with open(path) as handle:
        return json.load(handle)


# ------------------------------------------------------------ SET=report_sample
def score_report_pairs(
    model: SentenceTransformer, pairs: pd.DataFrame, narratives: pd.DataFrame, meta: EventMeta
) -> pd.DataFrame:
    """Similarity of every sampled pair: narrative of the report against the reason of the recall.

    Narrative embeddings are cached (~1.1 GB, 745k x 384 float32): the embedding pass takes ~1.5 h on the laptop
    and does not change when only the pair side (03 rebuild) changes. Cache is reused only if the key list matches.
    """
    embedding_file, key_file = CAND / "report_sample_emb.npy", CAND / "report_sample_emb_keys.parquet"
    if (
        embedding_file.exists()
        and key_file.exists()
        and pd.read_parquet(key_file).mdr_report_key.tolist() == narratives.mdr_report_key.tolist()
    ):
        embeddings = np.load(embedding_file)
        print(f"  narrative embeddings loaded from cache {embeddings.shape}", flush=True)
    else:
        embeddings = embed_chunked(model, narratives.narrative)
        np.save(embedding_file, embeddings)
        narratives[["mdr_report_key"]].to_parquet(key_file, index=False)
    row_of_report = {key: position for position, key in enumerate(narratives.mdr_report_key)}
    events = sorted(set(pairs.res_event_number))
    reason_embeddings = embed_reasons(model, meta, events)
    row_of_event = {event: position for position, event in enumerate(events)}
    scored = pairs[pairs.mdr_report_key.isin(row_of_report)].copy()
    # dot products in 1M-pair chunks: gathering both sides for all ~9.4M pairs at once needs 2 x 14 GB and got the
    # process killed on a 16 GB machine (v7 rebuild, 2026-09-21)
    event_rows = scored.res_event_number.map(row_of_event).to_numpy()
    report_rows = scored.mdr_report_key.map(row_of_report).to_numpy()
    similarity = np.empty(len(scored), dtype=np.float32)
    for start in range(0, len(scored), PAIR_CHUNK):
        chunk = slice(start, start + PAIR_CHUNK)
        similarity[chunk] = np.einsum("ij,ij->i", reason_embeddings[event_rows[chunk]], embeddings[report_rows[chunk]])
    scored["sim"] = similarity
    del embeddings, event_rows, report_rows, similarity
    scored.to_parquet(CAND / "report_pairs_sample_scored.parquet", index=False)
    return scored


def side_facts(pairs: pd.DataFrame, scored: pd.DataFrame, side: Side) -> pd.DataFrame:
    """Per report and direction: identifier facts from all pairs, text facts from the scored pairs.

    Columns n_<side> (recalls), tier_<side> (most specific tier), s_<side> (best similarity), ev_<side> (its recall).
    """
    identifiers = (
        pairs[pairs.direction == side]
        .groupby("mdr_report_key")
        .agg(n=("res_event_number", "nunique"), tr=("tr", "min"))
    )
    best = (
        scored[scored.direction == side]
        .sort_values("sim", ascending=False)
        .drop_duplicates("mdr_report_key")
        .set_index("mdr_report_key")
    )
    facts = pd.DataFrame({f"n_{side}": identifiers.n, f"tier_{side}": identifiers.tr.map(tier_name)})
    return facts.join(pd.DataFrame({f"s_{side}": best.sim, f"ev_{side}": best.res_event_number}))


def named_recalls(pairs: pd.DataFrame, report_keys: set[str]) -> dict[str, set[tuple[Side, str]]]:
    """Per report the recalls the label channel names, with their side.

    Truth from the label channel, only where the named recall is among the report's identifier matches on that side:
    an "echo" link to a recall before receipt, a manufacturer precursor label to a recall after receipt.
    """
    links = pd.read_parquet(
        LINK / "report_recall_links.parquet", columns=["mdr_report_key", "res_event_number", "relation"]
    )
    links = links[links.mdr_report_key.isin(report_keys)]
    is_prior, is_forward = pairs.direction == "prior", pairs.direction == "forward"
    prior_pairs = set(zip(pairs.mdr_report_key[is_prior], pairs.res_event_number[is_prior]))
    forward_pairs = set(zip(pairs.mdr_report_key[is_forward], pairs.res_event_number[is_forward]))
    named: dict[str, set[tuple[Side, str]]] = {}
    for report_key, event, relation in links.itertuples(index=False):
        if relation == "echo" and (report_key, event) in prior_pairs:
            named.setdefault(report_key, set()).add(("prior", event))
        elif relation == "precursor_label" and (report_key, event) in forward_pairs:
            named.setdefault(report_key, set()).add(("forward", event))
    return named


def decide(reports: pd.DataFrame, floor: float, margin: float) -> np.ndarray:
    """Two-sided rule; only defined when the report has a recall on BOTH sides, otherwise undecided."""
    prior, forward = reports.s_prior.fillna(-1).to_numpy(), reports.s_forward.fillna(-1).to_numpy()
    both = (prior >= 0) & (forward >= 0)
    return np.select(
        [both & (prior >= floor) & (prior - forward > margin), both & (forward >= floor) & (forward - prior > margin)],
        ["prior", "forward"],
        default="undecided",
    )


def rule_grid(labelled: pd.DataFrame) -> list[GridRow]:
    """Share decided and accuracy of every (floor, margin) on the labelled reports with a recall on both sides."""
    grid = []
    for floor in RULE_FLOORS:
        for margin in RULE_MARGINS:
            decision = decide(labelled, floor, margin)
            row: GridRow = {"floor": floor, "margin": margin}
            for truth in ("prior", "forward"):
                is_truth = (labelled.truth == truth).to_numpy()
                decided = decision[is_truth] != "undecided"
                row[f"{truth}_n"] = int(is_truth.sum())
                row[f"{truth}_decided"] = round(float(decided.mean()), 3)
                row[f"{truth}_acc"] = (
                    round(float((decision[is_truth][decided] == truth).mean()), 3) if decided.any() else None
                )
            row["bal_acc"] = round(((row["prior_acc"] or 0) + (row["forward_acc"] or 0)) / 2, 3)
            row["decided"] = round((row["prior_decided"] + row["forward_decided"]) / 2, 3)
            grid.append(row)
    return grid


def choose_rule(grid: list[GridRow]) -> Rule:
    """The rule given in RULE, else the one that decides most at a balanced accuracy of at least 0.80."""
    if RULE:
        floor, margin = (float(value) for value in RULE.split(","))
        return Rule(floor, margin)
    accurate = [row for row in grid if row["bal_acc"] >= MIN_BALANCED_ACCURACY]
    if accurate:
        pick = max(accurate, key=lambda row: row["decided"])
    else:
        pick = max(grid, key=lambda row: row["bal_acc"] * row["decided"])
    return Rule(pick["floor"], pick["margin"])


def right_recall_shares(
    labelled: pd.DataFrame, rule: Rule, named: dict[str, set[tuple[Side, str]]]
) -> dict[Side, float | None]:
    """Among the correctly decided labelled reports: how often the best-scoring recall is the named one."""
    decision = decide(labelled, rule.floor, rule.margin)
    right: dict[Side, float | None] = {}
    for truth in ("prior", "forward"):
        correct = ((labelled.truth == truth).to_numpy()) & (decision == truth)
        best_event = labelled[f"ev_{truth}"].to_numpy()
        right[truth] = (
            round(
                float(
                    np.mean(
                        [
                            (truth, event) in named[report_key]
                            for report_key, event in zip(
                                labelled.mdr_report_key.to_numpy()[correct], best_event[correct]
                            )
                        ]
                    )
                ),
                3,
            )
            if correct.any()
            else None
        )
    return right


def validation_by_prior_tier(labelled: pd.DataFrame, rule: Rule) -> dict[str, dict[str, Any]]:
    """Per tier of the earlier recall: how many named echoes the rule catches and how many precursor labels it keeps."""
    by_tier = {}
    for tier, group in labelled.groupby("tier_prior"):
        decision = decide(group, rule.floor, rule.margin)
        is_prior = (group.truth == "prior").to_numpy()
        is_forward = (group.truth == "forward").to_numpy()
        by_tier[tier] = {
            "prior_n": int(is_prior.sum()),
            "prior_caught": round(float((decision[is_prior] == "prior").mean()), 3) if is_prior.any() else None,
            "forward_n": int(is_forward.sum()),
            "forward_kept": round(float((decision[is_forward] == "forward").mean()), 3) if is_forward.any() else None,
        }
    return by_tier


def classify_reports(reports: pd.DataFrame, rule: Rule, abs_floor: float) -> pd.DataFrame:
    """Give every sampled report its class (echo, tier of the recall ahead, undecided, none) and its text decision."""
    decision = decide(reports, rule.floor, rule.margin)
    forward_tier = reports.tier_forward.fillna("none").to_numpy()
    hard_echo = reports.hard_echo.fillna(False).to_numpy()
    reports["cls"] = np.select(
        [
            hard_echo,
            reports.precursor_label.to_numpy() & reports.fwd_any.to_numpy(),
            ~reports.exposed.to_numpy() & reports.fwd_any.to_numpy(),
            ~reports.exposed.to_numpy(),
            ~reports.has_text.to_numpy(),
            decision == "prior",
            decision == "forward",
            ~reports.fwd_any.to_numpy() & (reports.s_prior.fillna(-1).to_numpy() >= abs_floor),
        ],
        ["echo", forward_tier, forward_tier, "none", "undecided", "echo", forward_tier, "echo"],
        default="undecided",
    )
    reports["decision"] = np.where(reports.exposed, decision, "")
    return reports


def class_shares_by_year(population: pd.DataFrame, reports_of_year: dict[int, int]) -> dict[int, dict[str, Any]]:
    """Class shares of the sampled population per receipt year (unweighted within the year)."""
    by_year = {}
    for year_value, group in population.groupby("year"):
        year = int(year_value)  # pyright: ignore[reportArgumentType]
        shares = group.cls.value_counts(normalize=True)
        by_year[year] = {
            "reports": reports_of_year.get(year),
            "sampled": int(len(group)),
            "censored_pct": round(100 * float(group.censored.fillna(True).mean()), 1),
            "cls_pct": {name: round(100 * float(shares.get(name, 0)), 2) for name in REPORT_CLASSES},
            # echo verified by the report itself
            "echo_named_pct": round(100 * float(((group.cls == "echo") & group.hard_echo.fillna(False)).mean()), 2),
            # T1-T4 decided by text
            "forward_from_exposed_pct": round(100 * float((group.exposed & group.cls.isin(FORWARD_CLASSES)).mean()), 2),
            "exposed_pct": round(100 * float(group.exposed.mean()), 2),
            "exposed_decision_pct": {
                kind: round(100 * float((group.decision[group.exposed] == kind).mean()), 1)
                for kind in ("prior", "forward", "undecided")
            }
            if group.exposed.any()
            else None,
        }
    return by_year


def report_attribution(model: SentenceTransformer) -> None:
    """SET=report_sample: is a sampled report echo of an earlier recall or linked to a recall ahead?

    For every sampled report with an earlier recall of its device (03 PAIRS_SAMPLE), is the
    narrative closer to the reason of one of those earlier recalls (-> echo) or to the reason of a recall of the
    device initiated in the 36 months after receipt (-> a link the pipeline wants)? Decision rule = similarity floor
    + margin between the two sides, both chosen on the hard-labelled reports: reports whose correction number or
    text names an earlier recall (truth prior) and manufacturer precursor labels (truth forward). Reports the rule
    cannot decide stay 'undecided' (the honest bucket the LLM reader takes over later, same sample).
    Outputs: candidates/report_pairs_sample_scored.parquet (per pair sim), report_attribution_sample.parquet (per
    report class), report_attribution_sample_summary.json (rule grid, validation, per-year class shares).
    """
    sample = pd.read_parquet(CAND / "report_sample_keys.parquet")
    pairs = pd.read_parquet(CAND / "report_pairs_sample.parquet")
    narratives = with_narrative(
        pd.read_csv(
            CAND / "narratives_report_sample.csv.gz",
            dtype=str,
            keep_default_na=False,
            usecols=["mdr_report_key", "narrative"],
        )
    )
    meta = read_json(CAND / "events_meta.json")
    print(
        f"report sample: {len(sample):,} reports ({int(sample.in_pop.sum()):,} population), {len(pairs):,} pairs, "
        f"{len(narratives):,} narratives",
        flush=True,
    )
    if CLASSIFY_ONLY:  # iterate on the rule without re-embedding: reuse the scored pairs
        scored = pd.read_parquet(CAND / "report_pairs_sample_scored.parquet")
    else:
        scored = score_report_pairs(model, pairs, narratives, meta)
    reports_with_text = set(narratives.mdr_report_key)
    pairs["tr"] = pairs.tier.map({tier: rank for rank, tier in enumerate(TIER_ORDER)})

    reports = sample.merge(
        side_facts(pairs, scored, "prior"), left_on="mdr_report_key", right_index=True, how="left"
    ).merge(side_facts(pairs, scored, "forward"), left_on="mdr_report_key", right_index=True, how="left")
    reports["has_text"] = reports.mdr_report_key.isin(reports_with_text)
    reports["exposed"] = reports.n_prior.fillna(0) > 0
    reports["fwd_any"] = reports.n_forward.fillna(0) > 0
    report_keys = set(reports.mdr_report_key)
    coverage = pd.read_parquet(
        CAND / "report_coverage.parquet", columns=["mdr_report_key", "hard_echo", "censored", "t5_any"]
    )
    reports = reports.merge(coverage[coverage.mdr_report_key.isin(report_keys)], on="mdr_report_key", how="left")
    named = named_recalls(pairs, report_keys)
    truth = {
        report_key: next(iter({side for side, _ in recalls}))
        for report_key, recalls in named.items()
        if len({side for side, _ in recalls}) == 1
    }
    reports["truth"] = reports.mdr_report_key.map(truth).fillna("")
    reports["precursor_label"] = reports.truth == "forward"

    # ---- calibration on labelled reports that have BOTH sides (the only case where the decision matters)
    labelled = reports[reports.has_text & (reports.truth != "") & reports.s_prior.notna() & reports.s_forward.notna()]
    grid = rule_grid(labelled)
    rule = choose_rule(grid)
    right = right_recall_shares(labelled, rule, named)
    by_tier = validation_by_prior_tier(labelled, rule)
    named_echo_without_forward = reports[reports.has_text & (reports.truth == "prior") & ~reports.fwd_any]
    # exposed reports WITHOUT a recall ahead have nothing to compare against, so the prior side must beat the
    # background: the similarity that unexposed reports reach against their own device's later recalls (top decile).
    # Below that, an earlier recall of the device says nothing about the report -> undecided.
    background = reports[reports.in_pop & ~reports.exposed & reports.s_forward.notna()].s_forward
    abs_floor = float(background.quantile(0.9))

    # ---- classify the whole sample
    reports = classify_reports(reports, rule, abs_floor)
    reports.to_parquet(CAND / "report_attribution_sample.parquet", index=False)

    # ---- population estimates: per receipt year (unweighted within year = share estimate), overall weighted by
    # year totals
    reports_of_year = {
        int(year): block["reports"]
        for year, block in read_json(CAND / "report_coverage_summary.json")["by_year"].items()
    }
    population = reports[reports.in_pop]
    by_year = class_shares_by_year(population, reports_of_year)
    full = population[population.censored == False]  # noqa: E712
    sampled_of_year = population.year.value_counts()
    # one sampled report stands for (reports of its year) / (sampled reports of its year) reports
    weight = full.year.map(
        lambda year: reports_of_year[int(year)] / sampled_of_year[year]  # pyright: ignore[reportArgumentType, reportCallIssue]
    )
    overall = {name: round(100 * float(weight[full.cls == name].sum() / weight.sum()), 2) for name in REPORT_CLASSES}
    overall["echo_named"] = round(
        100 * float(weight[(full.cls == "echo") & full.hard_echo.fillna(False)].sum() / weight.sum()), 2
    )
    overall["forward_from_exposed"] = round(
        100 * float(weight[full.exposed & full.cls.isin(FORWARD_CLASSES)].sum() / weight.sum()), 2
    )
    exposed = full[full.exposed]
    exposed_weight = weight.loc[exposed.index]
    summary = {
        "set": SET,
        "model": MODEL,
        "rule": {"floor": rule.floor, "margin": rule.margin, "abs_floor_no_forward": round(abs_floor, 3)},
        "background_unexposed_s_forward_quantiles": {
            q: round(float(background.quantile(q)), 3) for q in (0.5, 0.75, 0.9, 0.95)
        },
        "grid": grid,
        "validation": {
            "n_both_sides": int(len(labelled)),
            "n_truth_prior": int((labelled.truth == "prior").sum()),
            "n_truth_forward": int((labelled.truth == "forward").sum()),
            "chosen": next(row for row in grid if row["floor"] == rule.floor and row["margin"] == rule.margin)
            if not RULE
            else None,
            "right_recall_among_decided": right,
            "by_prior_tier": by_tier,
            "hard_echo_without_forward_link": {
                "n": int(len(named_echo_without_forward)),
                "share_ge_abs_floor": round(float((named_echo_without_forward.s_prior >= abs_floor).mean()), 3)
                if len(named_echo_without_forward)
                else None,
                "s_prior_quantiles": {
                    q: round(float(named_echo_without_forward.s_prior.quantile(q)), 3) for q in (0.25, 0.5, 0.75)
                }
                if len(named_echo_without_forward)
                else None,
            },
        },
        "n_sample": int(len(reports)),
        "n_population": int(len(population)),
        "narrative_coverage_pct": round(100 * float(reports.has_text.mean()), 1),
        "complete_followup_cls_pct": overall,
        "exposed_complete_followup": {
            "share_of_reports_pct": round(100 * float(weight[full.exposed].sum() / weight.sum()), 2),
            "decision_pct": {
                kind: round(100 * float(exposed_weight[exposed.decision == kind].sum() / exposed_weight.sum()), 1)
                for kind in ("prior", "forward", "undecided")
            },
            "with_forward_link_pct": round(
                100 * float(exposed_weight[exposed.fwd_any].sum() / exposed_weight.sum()), 1
            ),
            "hard_echo_pct": round(
                100 * float(exposed_weight[exposed.hard_echo.fillna(False)].sum() / exposed_weight.sum()), 1
            ),
        },
        "by_year": by_year,
    }
    with open(CAND / "report_attribution_sample_summary.json", "w") as handle:
        json.dump(summary, handle, indent=1)
    print(json.dumps({name: value for name, value in summary.items() if name not in ("by_year", "grid")}, indent=1))
    print(pd.DataFrame({year: block["cls_pct"] for year, block in by_year.items()}).T.round(1).to_string())
    print(f"DONE -> {CAND / 'report_attribution_sample.parquet'}", flush=True)


# ------------------------------------------------------------ pools: the sample, or the first-recall benchmark
def load_pools() -> PoolInputs:
    """Pool members, narratives and event meta of the sampled pools, or of the first-recall events (SET)."""
    if SET:
        with gzip.open(LINK / "event_keys.json.gz", "rt", encoding="utf-8") as handle:
            first_recalls = first_recall_events(json.load(handle))
        members = pd.read_parquet(CAND / "candidate_table.parquet")
        members = members[members.res_event_number.isin(first_recalls)]
        members = members.drop_duplicates(["res_event_number", "tier", "mdr_report_key"]).rename(
            columns={"class": "stratum"}
        )
        narratives = pd.read_csv(CAND / f"narratives_{SET}.csv.gz", dtype=str, keep_default_na=False)
        events_with_members = set(members.res_event_number)
        meta = {
            event: event_meta
            for event, event_meta in read_json(CAND / "events_meta.json").items()
            if event in events_with_members
        }
    else:
        members = pd.read_csv(SEM / "pool_members.csv.gz", dtype={"mdr_report_key": str, "res_event_number": str})
        narratives = pd.read_csv(SEM / "narratives.csv.gz", dtype=str, keep_default_na=False)
        meta = read_json(SEM / "events_meta.json")
    narratives = with_narrative(narratives)
    print(
        f"set={SET or 'sample'} pool rows {len(members):,}; narratives {len(narratives):,}; events {len(meta)}",
        flush=True,
    )
    return PoolInputs(members, narratives, meta)


def score_pools(model: SentenceTransformer, pools: PoolInputs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Similarity of every pool member to the reason of its recall.

    Returns the members with a narrative (columns sim, tier_rank added) and the same with one row per (event,
    report): a report can sit in several tiers of the same event; its most specific tier is kept for the per-tier
    view.
    """
    narratives, meta = pools.narratives, pools.meta
    print(f"embedding {len(narratives):,} narratives ...", flush=True)
    embeddings = embed_chunked(model, narratives.narrative)
    if SET:
        # the text is large (about 1 GB for the first-recall set) and not needed any more: free it before the pairs
        # are scored; the sample mode still needs it for the graded pairs and the candidate listing
        narratives.drop(columns=["narrative"], inplace=True)
    row_of_report = {key: position for position, key in enumerate(narratives.mdr_report_key.tolist())}
    print("embedding recall reasons ...", flush=True)
    events = list(meta.keys())
    reason_embeddings = embed_reasons(model, meta, events)
    row_of_event = {event: position for position, event in enumerate(events)}

    members = pools.members[pools.members.mdr_report_key.isin(row_of_report)]
    event_rows = np.array([row_of_event[event] for event in members.res_event_number])
    report_rows = np.array([row_of_report[key] for key in members.mdr_report_key])
    members["sim"] = np.einsum("ij,ij->i", reason_embeddings[event_rows], embeddings[report_rows])
    members["tier_rank"] = members.tier.map({tier: rank for rank, tier in enumerate(TIER_ORDER)})
    best = members.sort_values("tier_rank").drop_duplicates(["res_event_number", "mdr_report_key"])
    return members, best


def judged_pairs_by_band(best: pd.DataFrame) -> dict[str, Any] | None:
    """Judge cross-check where available: share judged SAME_PROBLEM per similarity band; None without judgements."""
    results_file = CAND / f"judge_results_{SET}.jsonl"
    sample_file = CAND / f"judge_sample_{SET}.csv.gz"
    if not (results_file.exists() and sample_file.exists()):
        return None
    with open(results_file) as handle:
        judged = pd.DataFrame([json.loads(line) for line in handle if line.strip()]).drop_duplicates("pair_id")
    sample = pd.read_csv(
        sample_file, dtype=str, keep_default_na=False, usecols=["pair_id", "res_event_number", "mdr_report_key"]
    )
    joined = judged.merge(sample, on="pair_id").merge(
        best[["res_event_number", "mdr_report_key", "sim"]], on=["res_event_number", "mdr_report_key"]
    )
    joined["band"] = pd.cut(joined.sim, SIM_BANDS, labels=SIM_BAND_LABELS)
    same_problem = joined.problem_match == "SAME_PROBLEM"
    return {
        "n": int(len(joined)),
        "same_problem_pct_by_band": {
            str(band): {
                "n": int(len(group)),
                "same": round(100 * float((group.problem_match == "SAME_PROBLEM").mean()), 1),
                "same_or_related": round(
                    100 * float(group.problem_match.isin(["SAME_PROBLEM", "RELATED_PROBLEM"]).mean()), 1
                ),
            }
            for band, group in joined.groupby("band", observed=True)
        },
        "share_of_same_problem_pairs_below_060": round(100 * float((joined[same_problem].sim < STRONG).mean()), 1)
        if same_problem.any()
        else None,
    }


def first_recall_summary(best: pd.DataFrame) -> dict[str, Any]:
    """Summary of the first-recall benchmark (SET): similarity per tier, events with a strong candidate, lead times."""
    summary: dict[str, Any] = {
        "set": SET,
        "model": MODEL,
        "n_events": int(best.res_event_number.nunique()),
        "n_pairs": int(len(best)),
        "per_tier": {},
    }
    for tier in TIER_ORDER:
        similarity = best[best.tier == tier].sim
        if len(similarity):
            summary["per_tier"][tier] = {
                "n_pairs": int(len(similarity)),
                "events": int(best[best.tier == tier].res_event_number.nunique()),
                "median": round(float(similarity.median()), 3),
                "share_ge_050": round(float((similarity >= 0.5).mean()), 3),
                "share_ge_060": round(float((similarity >= 0.6).mean()), 3),
            }
    event_max = best.groupby("res_event_number").sim.max()
    event_class = best.groupby("res_event_number").stratum.first()
    summary["events_with_candidate_ge"] = {
        threshold: {
            "all": round(float((event_max >= threshold).mean()), 3),
            **{
                name: round(float((event_max[event_class == name] >= threshold).mean()), 3)
                for name in ["Class I", "Class II", "Class III"]
                if (event_class == name).any()
            },
        }
        for threshold in (0.5, 0.6, 0.7)
    }
    # cumulative by tier: share of events with a candidate >= 0.60 using only T1, T1-T2, T1-T3, T1-T4
    cumulative = {}
    for n_tiers in range(1, 5):
        tiers = TIER_ORDER[:n_tiers]
        tier_max = best[best.tier.isin(tiers)].groupby("res_event_number").sim.max().reindex(event_max.index).fillna(0)
        cumulative["+".join(tiers)] = round(float((tier_max >= STRONG).mean()), 3)
    summary["events_with_candidate_ge_060_cumulative_by_tier"] = cumulative
    strong = best[best.sim >= STRONG]
    summary["lead_months_strong_candidates"] = {
        q: round(float((strong.days_before_recall / DAYS_PER_MONTH).quantile(q)), 1)
        for q in (0.1, 0.25, 0.5, 0.75, 0.9)
    }
    earliest = strong.groupby("res_event_number").days_before_recall.max() / DAYS_PER_MONTH
    summary["earliest_strong_candidate_months_per_event"] = {
        q: round(float(earliest.quantile(q)), 1) for q in (0.25, 0.5, 0.75)
    }
    summary["events_with_strong_candidate_ge_12m_before_pct"] = round(
        100 * float((earliest >= 12).sum() / len(event_max)), 1
    )
    strong_per_event = strong.groupby("res_event_number").size().reindex(event_max.index).fillna(0)
    summary["candidates_ge_060_per_event_quantiles"] = {q: int(strong_per_event.quantile(q)) for q in (0.5, 0.75, 0.9)}
    # by year of initiation
    initiation_day = (
        best.groupby("res_event_number").day.first().add(best.groupby("res_event_number").days_before_recall.first())
    )
    year = initiation_day.map(year_of_day)
    summary["events_with_candidate_ge_060_by_year"] = {
        int(value): round(float((event_max[year == value] >= STRONG).mean()), 3) for value in sorted(year.unique())
    }
    judged = judged_pairs_by_band(best)
    if judged is not None:
        summary["judged_pairs"] = judged
    return summary


def tier_similarity_summary(best: pd.DataFrame) -> dict[str, Any]:
    """Question 1 on the sampled pools: similarity per tier and the best candidate per event and tier."""
    summary: dict[str, Any] = {
        "model": MODEL,
        "n_events": int(best.res_event_number.nunique()),
        "n_pairs": int(len(best)),
        "per_tier": {},
    }
    for tier in TIER_ORDER:
        similarity = best[best.tier == tier].sim
        if len(similarity):
            summary["per_tier"][tier] = {
                "n_pairs": int(len(similarity)),
                "events": int(best[best.tier == tier].res_event_number.nunique()),
                "median": round(float(similarity.median()), 3),
                "p75": round(float(similarity.quantile(0.75)), 3),
                "p90": round(float(similarity.quantile(0.9)), 3),
                "share_ge_050": round(float((similarity >= 0.5).mean()), 3),
                "share_ge_060": round(float((similarity >= 0.6).mean()), 3),
            }
    # per-event maximum by tier: does the best candidate get better as identifiers get more specific?
    event_max = best.groupby(["res_event_number", "tier"]).sim.max().unstack()
    summary["event_max_sim_median_by_tier"] = {
        tier: round(float(event_max[tier].dropna().median()), 3) for tier in TIER_ORDER if tier in event_max
    }
    summary["by_stratum_share_events_with_sim_ge_060_any_tier_T1_T4"] = {
        stratum: round(
            float(
                best[(best.stratum == stratum) & (best.tier != "T5")]
                .groupby("res_event_number")
                .sim.max()
                .ge(STRONG)
                .mean()
            ),
            3,
        )
        for stratum in sorted(best.stratum.unique())
    }
    return summary


def score_graded_pairs(
    model: SentenceTransformer, members: pd.DataFrame, narratives: pd.DataFrame
) -> dict[str, Any] | None:
    """Question 2: similarity and pool tier of the hand-graded pairs; writes graded_pairs_scored.csv.

    Returns the precision per similarity band for the summary, None if no graded pair has a narrative.
    """
    graded = pd.read_csv(GRADED, dtype=str, keep_default_na=False)
    narrative_of = narratives.drop_duplicates("report_number").set_index("report_number")
    grade_column = "grade" if "grade" in graded.columns else "manual_grade"
    rows = []
    for pair in graded.itertuples(index=False):
        report_number = pair.report_number
        if report_number not in narrative_of.index:
            continue
        narrative = clean(narrative_of.loc[report_number, "narrative"])  # pyright: ignore[reportArgumentType, reportCallIssue]
        vectors = model.encode(
            [clean(pair.reason_for_recall), narrative],  # pyright: ignore[reportArgumentType]
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        similarity = float(vectors[0] @ vectors[1])
        report_key = narrative_of.loc[report_number, "mdr_report_key"]  # pyright: ignore[reportArgumentType, reportCallIssue]
        tier = ""
        in_pools = members[(members.mdr_report_key == report_key)]
        if len(in_pools):
            tier = TIER_ORDER[int(in_pools.tier_rank.min())]
        rows.append(
            {
                "product_res_number": pair.product_res_number,
                "report_number": report_number,
                "grade": getattr(pair, grade_column),
                "sim_june": pair.sim,
                "sim_now": round(similarity, 3),
                "tier_in_pool": tier or "not in sampled pools",
            }
        )
    scored = pd.DataFrame(rows)
    scored.to_csv(SEM / "graded_pairs_scored.csv", index=False)
    if not len(scored):
        return None
    scored["sim_now_f"] = scored.sim_now.astype(float)
    scored["band"] = pd.cut(scored.sim_now_f, SIM_BANDS, labels=SIM_BAND_LABELS)
    by_band = scored.groupby("band", observed=True).grade
    strict = by_band.apply(lambda grades: round(float((grades == "PLAUSIBLE").mean()), 2)).to_dict()
    lenient = by_band.apply(lambda grades: round(float(grades.isin(["PLAUSIBLE", "BORDERLINE"]).mean()), 2)).to_dict()
    counts = scored.band.value_counts().to_dict()
    return {
        "n": int(len(scored)),
        "strict_precision_by_band": {str(band): value for band, value in strict.items()},
        "lenient_precision_by_band": {str(band): value for band, value in lenient.items()},
        "n_by_band": {str(band): int(value) for band, value in counts.items()},
        "tier_of_graded_reports": scored.tier_in_pool.value_counts().to_dict(),
        "corr_june_vs_now": round(float(np.corrcoef(scored.sim_june.astype(float), scored.sim_now_f)[0, 1]), 3),
    }


def write_top_candidates(best: pd.DataFrame, narratives: pd.DataFrame, meta: EventMeta) -> None:
    """Question 3: per event the ten most similar reports with tier, score and the texts."""
    report_columns = ["mdr_report_key", "date_received", "brand", "mfr", "event_type", "narrative"]
    top = (
        best.sort_values(["res_event_number", "sim"], ascending=[True, False])
        .groupby("res_event_number")
        .head(TOP_CANDIDATES)
        .merge(narratives[report_columns], on="mdr_report_key", how="left")
    )
    top["narrative"] = top.narrative.str[:SHOWN_TEXT_CHARS]
    top["recall_firm"] = top.res_event_number.map(lambda event: meta[event]["firm"])  # pyright: ignore[reportArgumentType]
    top["recall_reason"] = top.res_event_number.map(lambda event: meta[event]["reason"][:SHOWN_TEXT_CHARS])  # pyright: ignore[reportArgumentType]
    top.to_csv(SEM / "top10_candidates.csv", index=False)


def main() -> None:
    """Score the report sample, the first-recall benchmark or the sampled pools, depending on SET."""
    model = load_model()
    if SET == "report_sample":
        report_attribution(model)
        sys.exit(0)

    pools = load_pools()
    members, best = score_pools(model, pools)
    if SET:
        best.to_parquet(CAND / f"scores_{SET}.parquet", index=False)
        summary = first_recall_summary(best)
        with open(CAND / f"summary_{SET}.json", "w") as handle:
            json.dump(summary, handle, indent=1)
        print(json.dumps(summary, indent=1))
        sys.exit(0)

    best.to_csv(SEM / "scores.csv.gz", index=False)
    summary = tier_similarity_summary(best)
    graded = score_graded_pairs(model, members, pools.narratives)
    if graded is not None:
        summary["graded_pairs"] = graded
    write_top_candidates(best, pools.narratives, pools.meta)
    with open(SEM / "tier_similarity_summary.json", "w") as handle:
        json.dump(summary, handle, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
