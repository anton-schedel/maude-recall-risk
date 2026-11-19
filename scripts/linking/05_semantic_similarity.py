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
"""
import json
import pathlib
import re

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEM = ROOT / "data" / "linking" / "semantic"
GRADED = ROOT / "data" / "audit_labels" / "extended_precision_graded_reason_only_stale.csv"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TIER_ORDER = ["T1", "T2", "T3", "T4", "T5"]

dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = SentenceTransformer(MODEL).to(dev)
print(f"model on {dev}", flush=True)

import os  # noqa: E402
import sys  # noqa: E402
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
# SET=first_recall_all : score the candidate table (03, EVENTS=all) for the first-recall benchmark
# events instead of the 310-event pool sample. Needs candidates/narratives_<SET>.csv.gz (04 with
# KEYS=...). Writes candidates/scores_<SET>.parquet + summary.
# SET=report_sample : text attribution of the report sample (03 PAIRS_SAMPLE): echo or recall ahead?
# See report_attribution() below. Needs candidates/narratives_report_sample.csv.gz (04 with KEYS=...).
SET = os.environ.get("SET", "")
CAND = ROOT / "data" / "linking" / "candidates"
from rules import LINK, first_recall_events  # noqa: E402
if SET == "report_sample":
    members, narr, meta = None, None, {}
elif SET:
    import gzip
    with gzip.open(LINK / "event_keys.json.gz", "rt", encoding="utf-8") as fh:
        first = first_recall_events(json.load(fh))
    members = pd.read_parquet(CAND / "candidate_table.parquet")
    members = members[members.res_event_number.isin(first)]
    members = members.drop_duplicates(["res_event_number", "tier", "mdr_report_key"]).rename(columns={"class": "stratum"})
    narr = pd.read_csv(CAND / f"narratives_{SET}.csv.gz", dtype=str, keep_default_na=False)
    meta = {ev: m for ev, m in json.load(open(CAND / "events_meta.json")).items() if ev in set(members.res_event_number)}
else:
    members = pd.read_csv(SEM / "pool_members.csv.gz", dtype={"mdr_report_key": str, "res_event_number": str})
    narr = pd.read_csv(SEM / "narratives.csv.gz", dtype=str, keep_default_na=False)
    meta = json.load(open(SEM / "events_meta.json"))
if narr is not None:
    narr = narr[narr.narrative.str.len() >= 20].drop_duplicates("mdr_report_key")
    print(f"set={SET or 'sample'} pool rows {len(members):,}; narratives {len(narr):,}; events {len(meta)}", flush=True)


def clean(t):
    t = re.sub(r"\(B\)\(\d\)", " ", t or "", flags=re.I)   # redaction markers carry no meaning
    return re.sub(r"\s+", " ", t).strip()[:2000]


def embed_chunked(text_series, chunk=50_000):
    """normalised MiniLM embeddings, 50k texts at a time (1.2M narratives as one list exceeded RAM)"""
    emb = np.zeros((len(text_series), model.get_sentence_embedding_dimension()), dtype=np.float32)
    for s in range(0, len(text_series), chunk):
        texts = [clean(t) for t in text_series.iloc[s:s + chunk].tolist()]
        emb[s:s + len(texts)] = model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        print(f"  embedded {min(s + chunk, len(text_series)):,}/{len(text_series):,}", flush=True)
    return emb


def report_attribution():
    """SET=report_sample: for every sampled report with an earlier recall of its device (03 PAIRS_SAMPLE), is the
    narrative closer to the reason of one of those earlier recalls (-> echo) or to the reason of a recall of the
    device initiated in the 36 months after receipt (-> a link the pipeline wants)? Decision rule = similarity floor
    + margin between the two sides, both chosen on the hard-labelled reports: reports whose correction number or
    text names an earlier recall (truth prior) and manufacturer precursor labels (truth forward). Reports the rule
    cannot decide stay 'undecided' (the honest bucket the LLM reader takes over later, same sample).
    Outputs: candidates/report_pairs_sample_scored.parquet (per pair sim), report_attribution_sample.parquet (per
    report class), report_attribution_sample_summary.json (rule grid, validation, per-year class shares)."""
    S = pd.read_parquet(CAND / "report_sample_keys.parquet")
    P0 = pd.read_parquet(CAND / "report_pairs_sample.parquet")
    narr = pd.read_csv(CAND / "narratives_report_sample.csv.gz", dtype=str, keep_default_na=False, usecols=["mdr_report_key", "narrative"])
    narr = narr[narr.narrative.str.len() >= 20].drop_duplicates("mdr_report_key")
    meta = json.load(open(CAND / "events_meta.json"))
    print(f"report sample: {len(S):,} reports ({int(S.in_pop.sum()):,} population), {len(P0):,} pairs, {len(narr):,} narratives", flush=True)
    if os.environ.get("CLASSIFY_ONLY"):   # iterate on the rule without re-embedding: reuse the scored pairs
        P = pd.read_parquet(CAND / "report_pairs_sample_scored.parquet")
        key2row = dict.fromkeys(narr.mdr_report_key)
    else:
        # narrative embeddings are cached (~1.1 GB, 745k x 384 float32): the embedding pass takes ~1.5 h on the laptop
        # and does not change when only the pair side (03 rebuild) changes. Cache is reused only if the key list matches.
        emb_f, key_f = CAND / "report_sample_emb.npy", CAND / "report_sample_emb_keys.parquet"
        if emb_f.exists() and key_f.exists() and pd.read_parquet(key_f).mdr_report_key.tolist() == narr.mdr_report_key.tolist():
            emb = np.load(emb_f)
            print(f"  narrative embeddings loaded from cache {emb.shape}", flush=True)
        else:
            emb = embed_chunked(narr.narrative)
            np.save(emb_f, emb)
            narr[["mdr_report_key"]].to_parquet(key_f, index=False)
        key2row = {k: i for i, k in enumerate(narr.mdr_report_key)}
        evs = sorted(set(P0.res_event_number))
        reason_emb = model.encode([clean(meta[e]["reason"]) for e in evs], batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        ev2row = {e: i for i, e in enumerate(evs)}
        P = P0[P0.mdr_report_key.isin(key2row)].copy()
        # dot products in 1M-pair chunks: gathering both sides for all ~9.4M pairs at once needs 2 x 14 GB and got the
        # process killed on a 16 GB machine (v7 rebuild, 2026-09-21)
        rows_e = P.res_event_number.map(ev2row).to_numpy()
        rows_r = P.mdr_report_key.map(key2row).to_numpy()
        sim = np.empty(len(P), dtype=np.float32)
        for s in range(0, len(P), 1_000_000):
            sl = slice(s, s + 1_000_000)
            sim[sl] = np.einsum("ij,ij->i", reason_emb[rows_e[sl]], emb[rows_r[sl]])
        P["sim"] = sim
        del emb, rows_e, rows_r, sim
        P.to_parquet(CAND / "report_pairs_sample_scored.parquet", index=False)
    rank = {t: i for i, t in enumerate(TIER_ORDER)}
    P0["tr"] = P0.tier.map(rank)

    def side(d):   # per report and direction: identifier facts from all pairs, text facts from the scored pairs
        g0 = P0[P0.direction == d].groupby("mdr_report_key").agg(n=("res_event_number", "nunique"), tr=("tr", "min"))
        best = P[P.direction == d].sort_values("sim", ascending=False).drop_duplicates("mdr_report_key").set_index("mdr_report_key")
        out = pd.DataFrame({f"n_{d}": g0.n, f"tier_{d}": g0.tr.map(lambda i: TIER_ORDER[i])})
        return out.join(pd.DataFrame({f"s_{d}": best.sim, f"ev_{d}": best.res_event_number}))
    R = S.merge(side("prior"), left_on="mdr_report_key", right_index=True, how="left").merge(side("forward"), left_on="mdr_report_key", right_index=True, how="left")
    R["has_text"] = R.mdr_report_key.isin(key2row)
    R["exposed"] = R.n_prior.fillna(0) > 0
    R["fwd_any"] = R.n_forward.fillna(0) > 0
    keys = set(R.mdr_report_key)
    cov = pd.read_parquet(CAND / "report_coverage.parquet", columns=["mdr_report_key", "hard_echo", "censored", "t5_any"])
    R = R.merge(cov[cov.mdr_report_key.isin(keys)], on="mdr_report_key", how="left")
    # truth from the label channel, only where the named recall is among the report's identifier matches on that side
    lk = pd.read_parquet(LINK / "report_recall_links.parquet", columns=["mdr_report_key", "res_event_number", "relation"])
    lk = lk[lk.mdr_report_key.isin(keys)]
    pk = set(zip(P0.mdr_report_key[P0.direction == "prior"], P0.res_event_number[P0.direction == "prior"]))
    fk = set(zip(P0.mdr_report_key[P0.direction == "forward"], P0.res_event_number[P0.direction == "forward"]))
    named = {}
    for k, e, rel in lk.itertuples(index=False):
        if rel == "echo" and (k, e) in pk:
            named.setdefault(k, set()).add(("prior", e))
        elif rel == "precursor_label" and (k, e) in fk:
            named.setdefault(k, set()).add(("forward", e))
    truth = {k: next(iter({s for s, _ in v})) for k, v in named.items() if len({s for s, _ in v}) == 1}
    R["truth"] = R.mdr_report_key.map(truth).fillna("")
    R["precursor_label"] = R.truth == "forward"

    def decide(df, floor, margin):
        """two-sided rule; only defined when the report has a recall on BOTH sides, otherwise undecided"""
        sp, sf = df.s_prior.fillna(-1).to_numpy(), df.s_forward.fillna(-1).to_numpy()
        both = (sp >= 0) & (sf >= 0)
        return np.select([both & (sp >= floor) & (sp - sf > margin), both & (sf >= floor) & (sf - sp > margin)], ["prior", "forward"], default="undecided")

    # ---- calibration on labelled reports that have BOTH sides (the only case where the decision matters)
    V = R[R.has_text & (R.truth != "") & R.s_prior.notna() & R.s_forward.notna()]
    grid = []
    for floor in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        for margin in (0.0, 0.05, 0.10, 0.15):
            d = decide(V, floor, margin)
            row = {"floor": floor, "margin": margin}
            for t in ("prior", "forward"):
                m = (V.truth == t).to_numpy()
                dec = d[m] != "undecided"
                row[f"{t}_n"] = int(m.sum()); row[f"{t}_decided"] = round(float(dec.mean()), 3)
                row[f"{t}_acc"] = round(float((d[m][dec] == t).mean()), 3) if dec.any() else None
            row["bal_acc"] = round(((row["prior_acc"] or 0) + (row["forward_acc"] or 0)) / 2, 3)
            row["decided"] = round((row["prior_decided"] + row["forward_decided"]) / 2, 3)
            grid.append(row)
    if os.environ.get("RULE"):
        floor, margin = (float(x) for x in os.environ["RULE"].split(","))
    else:
        ok = [g for g in grid if g["bal_acc"] >= 0.80]
        pick = max(ok, key=lambda g: g["decided"]) if ok else max(grid, key=lambda g: g["bal_acc"] * g["decided"])
        floor, margin = pick["floor"], pick["margin"]
    d = decide(V, floor, margin)
    right = {}
    for t in ("prior", "forward"):
        m = ((V.truth == t).to_numpy()) & (d == t)
        ev_col = V[f"ev_{t}"].to_numpy()
        right[t] = round(float(np.mean([(t, e) in named[k] for k, e in zip(V.mdr_report_key.to_numpy()[m], ev_col[m])])), 3) if m.any() else None
    by_tier = {}
    for t, g in V.groupby("tier_prior"):
        dd = decide(g, floor, margin)
        mp = (g.truth == "prior").to_numpy(); mf = (g.truth == "forward").to_numpy()
        by_tier[t] = {"prior_n": int(mp.sum()), "prior_caught": round(float((dd[mp] == "prior").mean()), 3) if mp.any() else None,
                      "forward_n": int(mf.sum()), "forward_kept": round(float((dd[mf] == "forward").mean()), 3) if mf.any() else None}
    hard_noff = R[R.has_text & (R.truth == "prior") & ~R.fwd_any]
    # exposed reports WITHOUT a recall ahead have nothing to compare against, so the prior side must beat the
    # background: the similarity that unexposed reports reach against their own device's later recalls (top decile).
    # Below that, an earlier recall of the device says nothing about the report -> undecided.
    bg = R[R.in_pop & ~R.exposed & R.s_forward.notna()].s_forward
    abs_floor = float(bg.quantile(0.9))
    # ---- classify the whole sample
    d = decide(R, floor, margin)
    fwd_tier = R.tier_forward.fillna("none").to_numpy()
    hard = R.hard_echo.fillna(False).to_numpy()
    R["cls"] = np.select(
        [hard,
         R.precursor_label.to_numpy() & R.fwd_any.to_numpy(),
         ~R.exposed.to_numpy() & R.fwd_any.to_numpy(),
         ~R.exposed.to_numpy(),
         ~R.has_text.to_numpy(),
         d == "prior",
         d == "forward",
         ~R.fwd_any.to_numpy() & (R.s_prior.fillna(-1).to_numpy() >= abs_floor)],
        ["echo", fwd_tier, fwd_tier, "none", "undecided", "echo", fwd_tier, "echo"], default="undecided")
    R["decision"] = np.where(R.exposed, d, "")
    R.to_parquet(CAND / "report_attribution_sample.parquet", index=False)
    # ---- population estimates: per receipt year (unweighted within year = share estimate), overall weighted by year totals
    tot = {int(y): b["reports"] for y, b in json.load(open(CAND / "report_coverage_summary.json"))["by_year"].items()}
    CLS = ["echo", "T1", "T2", "T3", "T4", "undecided", "none"]
    pop = R[R.in_pop]
    by_year = {}
    for y, g in pop.groupby("year"):
        y = int(y)
        vc = g.cls.value_counts(normalize=True)
        by_year[y] = {"reports": tot.get(y), "sampled": int(len(g)), "censored_pct": round(100 * float(g.censored.fillna(True).mean()), 1),
                      "cls_pct": {c: round(100 * float(vc.get(c, 0)), 2) for c in CLS},
                      "echo_named_pct": round(100 * float(((g.cls == "echo") & g.hard_echo.fillna(False)).mean()), 2),   # echo verified by the report itself
                      "forward_from_exposed_pct": round(100 * float((g.exposed & g.cls.isin(CLS[1:5])).mean()), 2),      # T1-T4 decided by text
                      "exposed_pct": round(100 * float(g.exposed.mean()), 2),
                      "exposed_decision_pct": {k: round(100 * float((g.decision[g.exposed] == k).mean()), 1) for k in ("prior", "forward", "undecided")} if g.exposed.any() else None}
    full = pop[pop.censored == False]  # noqa: E712
    npop = pop.year.value_counts()
    w = full.year.map(lambda y: tot[int(y)] / npop[y])      # one sampled report stands for tot/npop reports of its year
    overall = {c: round(100 * float(w[full.cls == c].sum() / w.sum()), 2) for c in CLS}
    overall["echo_named"] = round(100 * float(w[(full.cls == "echo") & full.hard_echo.fillna(False)].sum() / w.sum()), 2)
    overall["forward_from_exposed"] = round(100 * float(w[full.exposed & full.cls.isin(CLS[1:5])].sum() / w.sum()), 2)
    ex = full[full.exposed]
    summary = {"set": SET, "model": MODEL, "rule": {"floor": floor, "margin": margin, "abs_floor_no_forward": round(abs_floor, 3)},
               "background_unexposed_s_forward_quantiles": {q: round(float(bg.quantile(q)), 3) for q in (.5, .75, .9, .95)}, "grid": grid,
               "validation": {"n_both_sides": int(len(V)), "n_truth_prior": int((V.truth == "prior").sum()), "n_truth_forward": int((V.truth == "forward").sum()),
                              "chosen": next(g for g in grid if g["floor"] == floor and g["margin"] == margin) if not os.environ.get("RULE") else None,
                              "right_recall_among_decided": right, "by_prior_tier": by_tier,
                              "hard_echo_without_forward_link": {"n": int(len(hard_noff)), "share_ge_abs_floor": round(float((hard_noff.s_prior >= abs_floor).mean()), 3) if len(hard_noff) else None,
                                                                 "s_prior_quantiles": {q: round(float(hard_noff.s_prior.quantile(q)), 3) for q in (.25, .5, .75)} if len(hard_noff) else None}},
               "n_sample": int(len(R)), "n_population": int(len(pop)), "narrative_coverage_pct": round(100 * float(R.has_text.mean()), 1),
               "complete_followup_cls_pct": overall,
               "exposed_complete_followup": {"share_of_reports_pct": round(100 * float(w[full.exposed].sum() / w.sum()), 2),
                                             "decision_pct": {k: round(100 * float(w.loc[ex.index][ex.decision == k].sum() / w.loc[ex.index].sum()), 1) for k in ("prior", "forward", "undecided")},
                                             "with_forward_link_pct": round(100 * float(w.loc[ex.index][ex.fwd_any].sum() / w.loc[ex.index].sum()), 1),
                                             "hard_echo_pct": round(100 * float(w.loc[ex.index][ex.hard_echo.fillna(False)].sum() / w.loc[ex.index].sum()), 1)},
               "by_year": by_year}
    json.dump(summary, open(CAND / "report_attribution_sample_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("by_year", "grid")}, indent=1))
    print(pd.DataFrame({y: b["cls_pct"] for y, b in by_year.items()}).T.round(1).to_string())
    print(f"DONE -> {CAND / 'report_attribution_sample.parquet'}", flush=True)


if SET == "report_sample":
    report_attribution()
    sys.exit(0)


# ------------------------------------------------------------ embeddings
print(f"embedding {len(narr):,} narratives ...", flush=True)
keys_list = narr.mdr_report_key.tolist()
emb = embed_chunked(narr.narrative)
narr = narr.drop(columns=["narrative"]) if SET else narr   # sample mode still needs narratives for the candidate listing
key2row = {k: i for i, k in enumerate(keys_list)}
print("embedding recall reasons ...", flush=True)
ev_ids = list(meta.keys())
reason_emb = model.encode([clean(meta[e]["reason"]) for e in ev_ids], batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
ev2row = {e: i for i, e in enumerate(ev_ids)}

# ------------------------------------------------------------ 1. scores inside pools
members = members[members.mdr_report_key.isin(key2row)]
rows_e = np.array([ev2row[e] for e in members.res_event_number])
rows_r = np.array([key2row[k] for k in members.mdr_report_key])
members["sim"] = np.einsum("ij,ij->i", reason_emb[rows_e], emb[rows_r])
# a report can sit in several tiers of the same event; keep its most specific tier for the per-tier view
members["tier_rank"] = members.tier.map({t: i for i, t in enumerate(TIER_ORDER)})
best = members.sort_values("tier_rank").drop_duplicates(["res_event_number", "mdr_report_key"])

if SET:
    # ---------------------------------------------------------- first-recall benchmark summary
    best.to_parquet(CAND / f"scores_{SET}.parquet", index=False)
    S = {"set": SET, "model": MODEL, "n_events": int(best.res_event_number.nunique()), "n_pairs": int(len(best)), "per_tier": {}}
    for t in TIER_ORDER:
        s = best[best.tier == t].sim
        if len(s):
            S["per_tier"][t] = {"n_pairs": int(len(s)), "events": int(best[best.tier == t].res_event_number.nunique()),
                                "median": round(float(s.median()), 3), "share_ge_050": round(float((s >= .5).mean()), 3), "share_ge_060": round(float((s >= .6).mean()), 3)}
    ev_max = best.groupby("res_event_number").sim.max()
    cls = best.groupby("res_event_number").stratum.first()
    S["events_with_candidate_ge"] = {thr: {"all": round(float((ev_max >= thr).mean()), 3),
                                           **{c: round(float((ev_max[cls == c] >= thr).mean()), 3) for c in ["Class I", "Class II", "Class III"] if (cls == c).any()}}
                                     for thr in (.5, .6, .7)}
    # cumulative by tier: share of events with a candidate >= 0.60 using only T1, T1-T2, T1-T3, T1-T4
    cum = {}
    for k in range(1, 5):
        tiers = TIER_ORDER[:k]
        m = best[best.tier.isin(tiers)].groupby("res_event_number").sim.max().reindex(ev_max.index).fillna(0)
        cum["+".join(tiers)] = round(float((m >= .6).mean()), 3)
    S["events_with_candidate_ge_060_cumulative_by_tier"] = cum
    strong = best[best.sim >= .6]
    S["lead_months_strong_candidates"] = {q: round(float((strong.days_before_recall / 30.44).quantile(q)), 1) for q in (.1, .25, .5, .75, .9)}
    earliest = strong.groupby("res_event_number").days_before_recall.max() / 30.44
    S["earliest_strong_candidate_months_per_event"] = {q: round(float(earliest.quantile(q)), 1) for q in (.25, .5, .75)}
    S["events_with_strong_candidate_ge_12m_before_pct"] = round(100 * float((earliest >= 12).sum() / len(ev_max)), 1)
    S["candidates_ge_060_per_event_quantiles"] = {q: int(strong.groupby("res_event_number").size().reindex(ev_max.index).fillna(0).quantile(q)) for q in (.5, .75, .9)}
    # by year of initiation
    yr = best.groupby("res_event_number").day.first().add(best.groupby("res_event_number").days_before_recall.first()).map(lambda o: pd.Timestamp.fromordinal(int(o)).year)
    S["events_with_candidate_ge_060_by_year"] = {int(y): round(float((ev_max[yr == y] >= .6).mean()), 3) for y in sorted(yr.unique())}
    # judge cross-check where available
    jr = CAND / f"judge_results_{SET}.jsonl"
    js = CAND / f"judge_sample_{SET}.csv.gz"
    if jr.exists() and js.exists():
        j = pd.DataFrame([json.loads(l) for l in open(jr) if l.strip()]).drop_duplicates("pair_id")
        smp = pd.read_csv(js, dtype=str, keep_default_na=False, usecols=["pair_id", "res_event_number", "mdr_report_key"])
        jj = j.merge(smp, on="pair_id").merge(best[["res_event_number", "mdr_report_key", "sim"]], on=["res_event_number", "mdr_report_key"])
        jj["band"] = pd.cut(jj.sim, [-1, .4, .5, .6, .7, 1.01], labels=["<0.40", "0.40-0.50", "0.50-0.60", "0.60-0.70", ">=0.70"])
        S["judged_pairs"] = {"n": int(len(jj)),
                             "same_problem_pct_by_band": {str(b): {"n": int(len(g)), "same": round(100 * float((g.problem_match == "SAME_PROBLEM").mean()), 1),
                                                                   "same_or_related": round(100 * float(g.problem_match.isin(["SAME_PROBLEM", "RELATED_PROBLEM"]).mean()), 1)}
                                                          for b, g in jj.groupby("band", observed=True)},
                             "share_of_same_problem_pairs_below_060": round(100 * float((jj[jj.problem_match == "SAME_PROBLEM"].sim < .6).mean()), 1) if (jj.problem_match == "SAME_PROBLEM").any() else None}
    json.dump(S, open(CAND / f"summary_{SET}.json", "w"), indent=1)
    print(json.dumps(S, indent=1))
    sys.exit(0)

best.to_csv(SEM / "scores.csv.gz", index=False)

summary = {"model": MODEL, "n_events": int(best.res_event_number.nunique()), "n_pairs": int(len(best)), "per_tier": {}}
for t in TIER_ORDER:
    s = best[best.tier == t].sim
    if len(s):
        summary["per_tier"][t] = {"n_pairs": int(len(s)), "events": int(best[best.tier == t].res_event_number.nunique()),
                                  "median": round(float(s.median()), 3), "p75": round(float(s.quantile(.75)), 3),
                                  "p90": round(float(s.quantile(.9)), 3),
                                  "share_ge_050": round(float((s >= .5).mean()), 3), "share_ge_060": round(float((s >= .6).mean()), 3)}
# per-event maximum by tier: does the best candidate get better as identifiers get more specific?
ev_max = best.groupby(["res_event_number", "tier"]).sim.max().unstack()
summary["event_max_sim_median_by_tier"] = {t: round(float(ev_max[t].dropna().median()), 3) for t in TIER_ORDER if t in ev_max}
summary["by_stratum_share_events_with_sim_ge_060_any_tier_T1_T4"] = {
    s: round(float(best[(best.stratum == s) & (best.tier != "T5")].groupby("res_event_number").sim.max().ge(.6).mean()), 3)
    for s in sorted(best.stratum.unique())}

# ------------------------------------------------------------ 2. graded pairs
g = pd.read_csv(GRADED, dtype=str, keep_default_na=False)
narr_by_rn = narr.drop_duplicates("report_number").set_index("report_number")
recall_reason = dict(zip(g.product_res_number, g.reason_for_recall))
grade_col = "grade" if "grade" in g.columns else "manual_grade"
g_rows = []
for r in g.itertuples(index=False):
    rn = r.report_number
    if rn not in narr_by_rn.index:
        continue
    n_text = clean(narr_by_rn.loc[rn, "narrative"])
    v = model.encode([clean(r.reason_for_recall), n_text], normalize_embeddings=True, convert_to_numpy=True)
    sim_new = float(v[0] @ v[1])
    key = narr_by_rn.loc[rn, "mdr_report_key"]
    tier = ""
    ev_match = members[(members.mdr_report_key == key)]
    if len(ev_match):
        tier = TIER_ORDER[int(ev_match.tier_rank.min())]
    g_rows.append({"product_res_number": r.product_res_number, "report_number": rn, "grade": getattr(r, grade_col),
                   "sim_june": r.sim, "sim_now": round(sim_new, 3), "tier_in_pool": tier or "not in sampled pools"})
gp = pd.DataFrame(g_rows)
gp.to_csv(SEM / "graded_pairs_scored.csv", index=False)
if len(gp):
    gp["sim_now_f"] = gp.sim_now.astype(float)
    gp["band"] = pd.cut(gp.sim_now_f, [-1, .4, .5, .6, .7, 1.01], labels=["<0.40", "0.40-0.50", "0.50-0.60", "0.60-0.70", ">=0.70"])
    prec = gp.groupby("band", observed=True).grade.apply(lambda s: round(float((s == "PLAUSIBLE").mean()), 2)).to_dict()
    lenient = gp.groupby("band", observed=True).grade.apply(lambda s: round(float(s.isin(["PLAUSIBLE", "BORDERLINE"]).mean()), 2)).to_dict()
    cnt = gp.band.value_counts().to_dict()
    summary["graded_pairs"] = {"n": int(len(gp)), "strict_precision_by_band": {str(k): v for k, v in prec.items()},
                               "lenient_precision_by_band": {str(k): v for k, v in lenient.items()},
                               "n_by_band": {str(k): int(v) for k, v in cnt.items()},
                               "tier_of_graded_reports": gp.tier_in_pool.value_counts().to_dict(),
                               "corr_june_vs_now": round(float(np.corrcoef(gp.sim_june.astype(float), gp.sim_now_f)[0, 1]), 3)}

# ------------------------------------------------------------ 3. candidates
top = (best.sort_values(["res_event_number", "sim"], ascending=[True, False])
       .groupby("res_event_number").head(10)
       .merge(narr[["mdr_report_key", "date_received", "brand", "mfr", "event_type", "narrative"]], on="mdr_report_key", how="left"))
top["narrative"] = top.narrative.str[:300]
top["recall_firm"] = top.res_event_number.map(lambda e: meta[e]["firm"])
top["recall_reason"] = top.res_event_number.map(lambda e: meta[e]["reason"][:300])
top.to_csv(SEM / "top10_candidates.csv", index=False)

json.dump(summary, open(SEM / "tier_similarity_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
