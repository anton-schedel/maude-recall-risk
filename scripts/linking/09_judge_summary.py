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
"""
import argparse
import glob
import json
import os
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rules import LINK, SEM, SUBTIERS, best_tier, build_event, load_recalls, pair_subtiers  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="")
args = ap.parse_args()

if args.set == "first_recall_all":
    # E3 summary (works on partial results): per tier device/problem precision per model, known-recall attribution,
    # recall_response, model agreement, MiniLM cross-check, T2 vs T3 test. -> candidates/first_recall_all_summary.json
    C = LINK / "candidates"
    s = pd.read_csv(C / "judge_sample_first_recall_all.csv.gz", dtype=str, keep_default_na=False)
    models = {}
    for f in sorted(glob.glob(str(C / "judge_results_first_recall_all__*.jsonl"))):
        tag = pathlib.Path(f).stem.split("__", 1)[1]
        j = pd.DataFrame([json.loads(l) for l in open(f) if l.strip()]).drop_duplicates("pair_id", keep="last")
        for c in ["device_match", "problem_match", "known_recall", "recall_response"]:
            j[c] = j[c].astype(str).str.strip()
        models[tag] = j.set_index("pair_id")
    tags = list(models)
    print("models:", {m: len(j) for m, j in models.items()})
    for t in tags:
        for c in ["device_match", "problem_match", "known_recall", "recall_response"]:
            s[f"{c}_{t}"] = s.pair_id.map(models[t][c]).fillna("")
    sc = pd.read_parquet(C / "scores_first_recall_all.parquet", columns=["res_event_number", "mdr_report_key", "sim"])
    s = s.merge(sc.drop_duplicates(["res_event_number", "mdr_report_key"]), on=["res_event_number", "mdr_report_key"], how="left")
    DEV_OK, FIRM_OK = ["SAME_PRODUCT", "SAME_FAMILY"], ["SAME_PRODUCT", "SAME_FAMILY", "SAME_FIRM_OTHER_PRODUCT"]
    TIERS = ["T1", "T2", "T3", "T4"]

    def blk(d, t):
        dm, pm, kr, rr = d[f"device_match_{t}"], d[f"problem_match_{t}"], d[f"known_recall_{t}"], d[f"recall_response_{t}"]
        has_known = d.known_recalls != ""
        return {"n": int(len(d)), "device_precision_pct": round(100 * float(dm.isin(DEV_OK).mean()), 1), "same_product_pct": round(100 * float((dm == "SAME_PRODUCT").mean()), 1),
                "firm_precision_pct": round(100 * float(dm.isin(FIRM_OK).mean()), 1), "different_firm_pct": round(100 * float((dm == "DIFFERENT_FIRM").mean()), 1),
                "same_problem_pct": round(100 * float((pm == "SAME_PROBLEM").mean()), 1), "same_or_related_pct": round(100 * float(pm.isin(["SAME_PROBLEM", "RELATED_PROBLEM"]).mean()), 1),
                "pairs_with_known_list_pct": round(100 * float(has_known.mean()), 1),
                "attributed_to_known_recall_pct_of_listed": round(100 * float(kr[has_known].str.match(r"\d+").mean()), 1) if has_known.any() else None,
                "attributed_and_same_problem_for_B_pct_of_listed": round(100 * float((kr[has_known].str.match(r"\d+") & (pm[has_known] == "SAME_PROBLEM")).mean()), 1) if has_known.any() else None,
                "recall_response_yes_pct": round(100 * float((rr == "YES").mean()), 1),
                "same_problem_below_sim_060_share_pct": round(100 * float(((pm == "SAME_PROBLEM") & (d.sim < .6)).sum() / max(1, (pm == "SAME_PROBLEM").sum())), 1)}
    out = {"n_pairs_total": int(len(s)), "n_events": int(s.res_event_number.nunique()), "models": tags}
    for t in tags:
        d = s[s[f"device_match_{t}"] != ""]
        ev = d.groupby("res_event_number").agg(cls=("class", "first"), any_same=(f"problem_match_{t}", lambda x: (x == "SAME_PROBLEM").any()), n=("pair_id", "size"))
        out[t] = {"judged_pairs": int(len(d)), "events_touched": int(len(ev)), "all": blk(d, t), "by_tier": {k: blk(d[d.tier == k], t) for k in TIERS if (d.tier == k).any()},
                  "by_subtier": {k: blk(g, t) for k, g in d.groupby("subtier") if len(g) >= 50},
                  "events_with_same_problem_pair_pct": round(100 * float(ev.any_same.mean()), 1),
                  "events_with_same_problem_pair_by_class_pct": {c: round(100 * float(g.any_same.mean()), 1) for c, g in ev.groupby("cls")},
                  "same_problem_pct_by_sim_band": {str(b): {"n": int(len(g)), "same_problem_pct": round(100 * float((g[f"problem_match_{t}"] == "SAME_PROBLEM").mean()), 1)}
                                                   for b, g in d.groupby(pd.cut(d.sim, [-1, .3, .4, .5, .6, .7, 1.01]), observed=True)},
                  "known_recall_values": d[f"known_recall_{t}"].map(lambda v: "ID" if v[:1].isdigit() else v).value_counts().to_dict()}
        # T2 vs T3 test on this model
        t2, t3 = d[d.tier == "T2"], d[d.tier == "T3"]
        if len(t2) >= 100 and len(t3) >= 100:
            out[t]["t2_vs_t3"] = {"T2": {"n": int(len(t2)), "device_precision_pct": blk(t2, t)["device_precision_pct"], "same_product_pct": blk(t2, t)["same_product_pct"], "same_problem_pct": blk(t2, t)["same_problem_pct"]},
                                  "T3": {"n": int(len(t3)), "device_precision_pct": blk(t3, t)["device_precision_pct"], "same_product_pct": blk(t3, t)["same_product_pct"], "same_problem_pct": blk(t3, t)["same_problem_pct"]}}
    if len(tags) >= 2:
        a, b = tags[0], tags[1]
        j = s[(s[f"device_match_{a}"] != "") & (s[f"device_match_{b}"] != "")]
        if len(j):
            sa, sb = j[f"problem_match_{a}"] == "SAME_PROBLEM", j[f"problem_match_{b}"] == "SAME_PROBLEM"
            ka, kb = j[f"known_recall_{a}"], j[f"known_recall_{b}"]
            out["agreement"] = {"pairs_judged_by_both": int(len(j)),
                                "device_exact_pct": round(100 * float((j[f"device_match_{a}"] == j[f"device_match_{b}"]).mean()), 1),
                                "device_ok_binary_pct": round(100 * float((j[f"device_match_{a}"].isin(DEV_OK) == j[f"device_match_{b}"].isin(DEV_OK)).mean()), 1),
                                "problem_exact_pct": round(100 * float((j[f"problem_match_{a}"] == j[f"problem_match_{b}"]).mean()), 1),
                                "same_problem_binary_pct": round(100 * float((sa == sb).mean()), 1), "same_problem_both_pct": round(100 * float((sa & sb).mean()), 2),
                                "same_problem_either_pct": round(100 * float((sa | sb).mean()), 2),
                                "known_recall_exact_pct": round(100 * float((ka == kb).mean()), 1),
                                "known_recall_binary_attributed_pct": round(100 * float((ka.str.match(r"\d+") == kb.str.match(r"\d+")).mean()), 1),
                                "problem_crosstab": pd.crosstab(j[f"problem_match_{a}"], j[f"problem_match_{b}"]).to_dict()}
            evj = j.groupby("res_event_number").agg(cls=("class", "first"), both=("pair_id", lambda ids: bool((sa & sb)[ids.index].any())), either=("pair_id", lambda ids: bool((sa | sb)[ids.index].any())))
            out["events_with_same_problem_pair_pct"] = {"both_models": round(100 * float(evj.both.mean()), 1), "either_model": round(100 * float(evj.either.mean()), 1),
                                                        "both_by_class": {c: round(100 * float(g.both.mean()), 1) for c, g in evj.groupby("cls")}, "events_covered": int(len(evj))}
    # hand-grading export (env EXPORT_DISAGREEMENTS=N): N pairs where the two models disagree on SAME_PROBLEM
    # (both directions), plus N/4 where both say SAME_PROBLEM and N/4 where both say UNRELATED as controls,
    # rendered with the texts the judges saw -> candidates/hand_grade_first_recall_all.csv
    N = int(os.environ.get("EXPORT_DISAGREEMENTS", 0))
    if N and len(tags) >= 2:
        a, b = tags[0], tags[1]
        j = s[(s[f"device_match_{a}"] != "") & (s[f"device_match_{b}"] != "")].copy()
        sa, sb = j[f"problem_match_{a}"] == "SAME_PROBLEM", j[f"problem_match_{b}"] == "SAME_PROBLEM"
        rng = 20260914
        pick = pd.concat([j[sa & ~sb].sample(n=min(N // 2, int((sa & ~sb).sum())), random_state=rng).assign(stratum=f"same_{a}_only"),
                          j[~sa & sb].sample(n=min(N // 2, int((~sa & sb).sum())), random_state=rng).assign(stratum=f"same_{b}_only"),
                          j[sa & sb].sample(n=min(N // 4, int((sa & sb).sum())), random_state=rng).assign(stratum="both_same"),
                          j[(j[f"problem_match_{a}"] == "UNRELATED") & (j[f"problem_match_{b}"] == "UNRELATED")].sample(n=N // 4, random_state=rng).assign(stratum="both_unrelated")])
        by_event, _ = load_recalls()
        cov = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
        fm = dict(zip(cov.res_event_number, cov.firm_matches))
        narr = pd.read_csv(C / "narratives_first_recall_all.csv.gz", dtype=str, keep_default_na=False, usecols=["mdr_report_key", "narrative"]).drop_duplicates("mdr_report_key").set_index("mdr_report_key").narrative
        rows = pd.read_csv(C / "index_rows_first_recall_all.csv.gz", dtype=str, keep_default_na=False, usecols=["mdr_report_key", "mfr", "brand", "model", "catalog", "date_received"]).drop_duplicates("mdr_report_key").set_index("mdr_report_key")
        E = {ev: build_event(by_event[ev], fm.get(ev, "")) for ev in pick.res_event_number.unique()}
        pick["recall_firm"] = pick.res_event_number.map(lambda e: E[e]["firm"])
        pick["recall_product"] = pick.res_event_number.map(lambda e: E[e]["product_description"][:300])
        pick["recall_reason"] = pick.res_event_number.map(lambda e: E[e]["reason"][:800])
        for c in ["mfr", "brand", "model", "catalog", "date_received"]:
            pick[f"report_{c}"] = pick.mdr_report_key.map(rows[c]) if c in rows else ""
        pick["report_narrative"] = pick.mdr_report_key.map(narr).fillna("").str.replace(r"\(B\)\(\d\)", " ", regex=True).str.slice(0, 1200)
        pick["human_problem_match"] = ""   # SAME_PROBLEM | RELATED_PROBLEM | UNRELATED | UNCLEAR
        pick["human_note"] = ""
        cols = ["pair_id", "stratum", "res_event_number", "tier", "subtier", "sim", "recall_firm", "recall_product", "recall_reason",
                "report_date_received", "report_mfr", "report_brand", "report_model", "report_catalog", "report_narrative",
                f"problem_match_{a}", f"problem_match_{b}", f"device_match_{a}", f"device_match_{b}", "human_problem_match", "human_note"]
        pick = pick.sample(frac=1, random_state=rng)[cols]
        pick.to_csv(C / "hand_grade_first_recall_all.csv", index=False)
        out["hand_grade_export"] = {"file": str(C / "hand_grade_first_recall_all.csv"), "n": int(len(pick)), "strata": pick.stratum.value_counts().to_dict()}
    json.dump(out, open(C / "first_recall_all_summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in tags}, indent=1, default=str))
    for t in tags:
        print(f"\n{t}: judged {out[t]['judged_pairs']:,} pairs, {out[t]['events_touched']:,} events")
        print(pd.DataFrame(out[t]["by_tier"]).T[["n", "device_precision_pct", "same_product_pct", "different_firm_pct", "same_problem_pct", "attributed_to_known_recall_pct_of_listed", "recall_response_yes_pct"]].to_string())
        print(" events with >=1 same-problem pair:", out[t]["events_with_same_problem_pair_pct"], out[t]["events_with_same_problem_pair_by_class_pct"])
        print(" same-problem % by sim band:", {k: v["same_problem_pct"] for k, v in out[t]["same_problem_pct_by_sim_band"].items()})
    sys.exit(0)

if args.set == "repeat_recalls":
    C = LINK / "candidates"
    s = pd.read_csv(C / "judge_sample_repeat_recalls.csv.gz", dtype=str, keep_default_na=False)
    s["months_between"] = s.months_between.astype(float)
    models = {}
    for f in sorted(glob.glob(str(C / "judge_results_repeat_recalls__*.jsonl"))):
        tag = pathlib.Path(f).stem.split("__", 1)[1]
        j = pd.DataFrame([json.loads(l) for l in open(f) if l.strip()]).drop_duplicates("pair_id", keep="last")
        models[tag] = j.set_index("pair_id")
    print("models:", {m: len(j) for m, j in models.items()})
    for tag, j in models.items():
        s[f"rel_{tag}"] = s.pair_id.map(j.relation).fillna("")
        s[f"exp_{tag}"] = s.pair_id.map(j.expansion).fillna("")
    # MiniLM reason similarity per pair (the judge never saw it)
    from sentence_transformers import SentenceTransformer
    evs = sorted(set(s.res_event_number) | set(s.prior))
    reason = dict(zip(s.res_event_number, s.B_reason)); reason.update(dict(zip(s.prior, s.A_reason)))
    m = SentenceTransformer("all-MiniLM-L6-v2", device="mps")
    emb = dict(zip(evs, m.encode([reason.get(e, "") for e in evs], batch_size=256, normalize_embeddings=True, show_progress_bar=False)))
    s["sim"] = [float(emb[a] @ emb[b]) for a, b in zip(s.res_event_number, s.prior)]

    tags = list(models)
    judged = s[(s[[f"rel_{t}" for t in tags]] != "").all(axis=1)] if tags else s.iloc[0:0]
    out = {"n_pairs": int(len(s)), "n_events": int(s.res_event_number.nunique()), "models": tags,
           "n_pairs_judged_by_all_models": int(len(judged))}
    REL = ["SAME_PROBLEM", "RELATED_PROBLEM", "DIFFERENT_PROBLEM", "UNCLEAR"]
    for t in tags:
        d = s[s[f"rel_{t}"] != ""]
        ev = d.groupby("res_event_number").agg(cls=("B_class", "first"), any_same=(f"rel_{t}", lambda x: (x == "SAME_PROBLEM").any()),
                                               any_related=(f"rel_{t}", lambda x: x.isin(["SAME_PROBLEM", "RELATED_PROBLEM"]).any()),
                                               any_expansion=(f"exp_{t}", lambda x: (x == "YES").any()), n_priors=("prior", "size"))
        out[t] = {"n_pairs": int(len(d)), "n_events": int(len(ev)),
                  "pair_relation_pct": {k: round(100 * float((d[f"rel_{t}"] == k).mean()), 1) for k in REL},
                  "pair_expansion_yes_pct": round(100 * float((d[f"exp_{t}"] == "YES").mean()), 1),
                  "events_with_same_problem_prior_pct": round(100 * float(ev.any_same.mean()), 1),
                  "events_with_same_or_related_prior_pct": round(100 * float(ev.any_related.mean()), 1),
                  "events_with_expansion_prior_pct": round(100 * float(ev.any_expansion.mean()), 1),
                  "events_with_same_problem_prior_by_class_pct": {c: round(100 * float(g.any_same.mean()), 1) for c, g in ev.groupby("cls")},
                  "same_problem_pct_by_sim_band": {str(b): {"n": int(len(g)), "same_problem_pct": round(100 * float((g[f"rel_{t}"] == "SAME_PROBLEM").mean()), 1)}
                                                   for b, g in d.groupby(pd.cut(d.sim, [-1, .3, .4, .5, .6, .7, 1.01]), observed=True)},
                  "same_problem_pct_by_months_between": {str(b): round(100 * float((g[f"rel_{t}"] == "SAME_PROBLEM").mean()), 1)
                                                         for b, g in d.groupby(pd.cut(d.months_between, [-1, 3, 6, 12, 24, 37]), observed=True)},
                  "same_problem_share_of_pairs_below_sim_060_pct": round(100 * float(((d[f"rel_{t}"] == "SAME_PROBLEM") & (d.sim < .6)).sum() / max(1, (d[f"rel_{t}"] == "SAME_PROBLEM").sum())), 1)}
    if len(tags) >= 2 and len(judged):
        a, b = tags[0], tags[1]
        same_a, same_b = judged[f"rel_{a}"] == "SAME_PROBLEM", judged[f"rel_{b}"] == "SAME_PROBLEM"
        out["agreement"] = {"pairs": int(len(judged)), "relation_exact_pct": round(100 * float((judged[f"rel_{a}"] == judged[f"rel_{b}"]).mean()), 1),
                            "same_problem_binary_pct": round(100 * float((same_a == same_b).mean()), 1),
                            "same_problem_both_pct": round(100 * float((same_a & same_b).mean()), 1),
                            "same_problem_either_pct": round(100 * float((same_a | same_b).mean()), 1),
                            "crosstab": pd.crosstab(judged[f"rel_{a}"], judged[f"rel_{b}"]).to_dict()}
        evj = judged.groupby("res_event_number").agg(cls=("B_class", "first"), both=("pair_id", lambda ids: bool((same_a & same_b)[ids.index].any())),
                                                     either=("pair_id", lambda ids: bool((same_a | same_b)[ids.index].any())))
        out["events_repeat_pct"] = {"both_models_agree": round(100 * float(evj.both.mean()), 1), "either_model": round(100 * float(evj.either.mean()), 1),
                                    "both_by_class": {c: round(100 * float(g.both.mean()), 1) for c, g in evj.groupby("cls")}}
        evj.to_csv(C / "repeat_recalls_events.csv")
    s.to_csv(C / "repeat_recalls_joined.csv.gz", index=False)
    json.dump(out, open(C / "repeat_recalls_summary.json", "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))
    sys.exit(0)

s = pd.read_csv(SEM / "judge_sample.csv", dtype=str, keep_default_na=False)
j = pd.DataFrame([json.loads(l) for l in open(SEM / "judge_results.jsonl") if l.strip()]).drop_duplicates("pair_id", keep="last")
df = s.merge(j, on="pair_id", how="inner")
df = df[df.device_match != "ERROR"]
df["sim"] = df.sim.astype(float)

# re-derive sub-tiers with the current (untruncated) firm names
cov = pd.read_csv(LINK / "identifier_coverage_events.csv", dtype=str, keep_default_na=False)
fm = dict(zip(cov.res_event_number, cov.firm_matches))
by_event, _ = load_recalls()
rows_idx = pd.read_csv(SEM / "pool_index_rows.csv.gz", dtype=str, keep_default_na=False).set_index("mdr_report_key")
E = {ev: build_event(by_event[ev], fm.get(ev, "")) for ev in df.res_event_number.unique()}
subs = [pair_subtiers(E[r.res_event_number], rows_idx.loc[r.mdr_report_key].to_dict()) if r.mdr_report_key in rows_idx.index else set()
        for r in df.itertuples(index=False)]
df["subtiers_now"] = [";".join(sorted(x)) for x in subs]
df["best_tier_now"] = [best_tier(x) for x in subs]
# the sampled sub-tier stays the stratum; the most specific sub-tier the pair satisfies is 'top_sub'
ORDER = {s: i for i, s in enumerate(SUBTIERS)}
df["top_sub"] = [min(x, key=ORDER.get) if x else "none" for x in subs]

DEV_OK = ["SAME_PRODUCT", "SAME_FAMILY"]
FIRM_OK = DEV_OK + ["SAME_FIRM_OTHER_PRODUCT"]


def block(frame):
    return {"n": int(len(frame)),
            "device_precision_pct": round(100 * frame.device_match.isin(DEV_OK).mean(), 1),
            "same_product_pct": round(100 * (frame.device_match == "SAME_PRODUCT").mean(), 1),
            "firm_precision_pct": round(100 * frame.device_match.isin(FIRM_OK).mean(), 1),
            "different_firm_pct": round(100 * (frame.device_match == "DIFFERENT_FIRM").mean(), 1),
            "unclear_device_pct": round(100 * (frame.device_match == "UNCLEAR").mean(), 1),
            "same_problem_pct": round(100 * (frame.problem_match == "SAME_PROBLEM").mean(), 1),
            "same_or_related_problem_pct": round(100 * frame.problem_match.isin(["SAME_PROBLEM", "RELATED_PROBLEM"]).mean(), 1),
            "median_sim": round(float(frame.sim.median()), 3)}


out = {"n_judged": int(len(df)), "model": "claude-haiku-4-5",
       "by_sampled_subtier": {sub: block(df[df.subtier == sub]) for sub in SUBTIERS if (df.subtier == sub).any()},
       "by_most_specific_subtier_now": {sub: block(df[df.top_sub == sub]) for sub in SUBTIERS + ["none"] if (df.top_sub == sub).any()},
       "by_tier_now": {t: block(df[df.best_tier_now == t]) for t in ["T1", "T2", "T3", "T4", "T5", "T0"] if (df.best_tier_now == t).any()}}

# similarity vs judged problem match (the judge never saw sim)
df["band"] = pd.cut(df.sim, [-1, .4, .5, .6, .7, 1.01], labels=["<0.40", "0.40-0.50", "0.50-0.60", "0.60-0.70", ">=0.70"])
out["problem_match_by_sim_band"] = {str(b): {"n": int(len(g)), "same_problem_pct": round(100 * (g.problem_match == "SAME_PROBLEM").mean(), 1),
                                              "same_or_related_pct": round(100 * g.problem_match.isin(["SAME_PROBLEM", "RELATED_PROBLEM"]).mean(), 1)}
                                    for b, g in df.groupby("band", observed=True)}
# tier x band: where do the true problem matches sit?
out["same_problem_pct_by_tier_and_band"] = {t: {str(b): round(100 * (g.problem_match == "SAME_PROBLEM").mean(), 1) for b, g in df[df.best_tier_now == t].groupby("band", observed=True) if len(g) >= 5}
                                            for t in ["T1", "T2", "T3", "T4", "T5"]}
out["relabelled_by_full_firm_names"] = {"sampled_as_code_now_higher": int(((df.subtier == "code") & (df.best_tier_now != "T5")).sum()),
                                        "total_changed_best_tier": int((df.best_tier_now != df.tier).sum())}

# failure examples: DIFFERENT_FIRM judged inside T1-T4, for inspection
bad = df[(df.best_tier_now.isin(["T1", "T2", "T3", "T4"])) & (df.device_match == "DIFFERENT_FIRM")]
out["different_firm_inside_T1_T4_examples"] = bad[["pair_id", "top_sub", "recall_firm", "report_mfr", "report_brand", "rationale"]].head(15).to_dict("records")
df.to_csv(SEM / "judge_results_joined.csv", index=False)
json.dump(out, open(SEM / "judge_summary.json", "w"), indent=1)

pd.set_option("display.width", 200)
print(f"judged pairs: {len(df)}\n")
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
print(bad[["top_sub", "recall_firm", "report_mfr", "report_brand", "rationale"]].to_string(index=False))
