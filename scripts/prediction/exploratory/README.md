# The recall list: features, model, evaluation

This folder builds and evaluates the monthly recall risk list on top of the tested pipeline in `scripts/prediction/`
(report stream, company keys, recall stream, device-month panel). It holds only the code the current design uses;
everything that was tried and did not hold is listed in `EXPERIMENTS.md` (one line each, so nothing is tried twice).

Validation years only: training from 2013-07, lists for 2017 and 2018 (development) and 2019 (sealed, opened by the
rule in `docs/prediction-baselines-2026-10.md` section 43). The final years (list years 2020-2025) are untouched;
2021-2025 are strictly unseen, the recalls of 2020 were outcomes in early validation work. No unit tests here;
the scripts rewritten in the cleanup of 2026-12-03 (`bench.py`, `52_feat_cache.py`) were checked to reproduce the
stored scores and caches exactly before the fixes of the review were applied (log section 50).

Run from the repo root: `.venv/bin/python -W ignore scripts/prediction/exploratory/<script>.py`. LightGBM needs OpenMP;
`bench.py` preloads the one that ships with torch. Inputs and outputs live in `data/prediction/exploratory/` (not in git).

## The design in eight lines

- Model unit: device box = company key x product code (a manufacturing site x product code), one row per month.
- List entry: owner x product code (adopted 2026-12-14, log section 78). Boxes that are the same device of the same
  owner are one entry (`owners.py`: same registration number on the reports, same owner and like names, or same owner in
  FDA's registry of 2013 and today; judged and researched pairs for the rest; nothing joins what is proven apart). A box is skipped when its entry is already
  on the list, and a recall is caught when a box of its entry is listed. The count per box is reported next to it.
- Two side models (a recall public in the last 36 months / none), trained each January on labels known that day.
- Both sides are re-ranked every month. Two lists are built from the same ranking and both are reported:
- the dynamic list (main design): per side, k x the delay-corrected number of devices recalled in the last 12
  months, as the mean of the last 6 list months (`89_size_rule.py`; k history 2.627, k no history 2.877 for the final
  years; log sections 29, 52 to 55 and 84);
- the constant list (comparison): 2,000 slots, split between the sides by the recalls each side model expects
  (`bench.py`, `88_list_report.py`). No dynamic format catches more than a constant list of the same length (log
  section 54); the dynamic length is there so the list can follow a shift of the recall volume.
- Devices outside MAUDE get slots on either list (registered owner x product code pairs without a report, ranked by
  `86_outside_listing.py`; `91_mixed_list.py`; adopted 2026-12-09, log section 63). Every January the riskiest
  outside device replaces the listed device with the lowest probability as long as its own probability is higher:
  about 180 to 270 devices. It adds about +0.7 (constant) / +1.1 (dynamic) points of all recalls; the reason is reach
  beyond MAUDE.
- Model S: LightGBM with 7 leaves, min_child_samples 300, 300 trees, mean of 3 seeds.
- The list is shown in one order, by probability.

## Scripts, in the order they run

| step | script | does | writes |
|---|---|---|---|
| recalls | idboxes.py | completes the recall-to-box table: adds the sites a recall's device identifiers name (same registered owner, a product code the recall names, at least 3 earlier reports matched through the linking tiers T1-T3) to the mapping by FEI and name of `../03_recall_stream.py`. Run after 02, 03 and `owners.py`, before `../05_replay_panel.py D all` and the feature scripts (log sections 81 to 84) | `recall_boxes.parquet`, `bench/identifier_boxes.parquet` |
| features | 24_extra_fields.py | per report: MAUDE fields the counts do not use (outcomes, source, reporter, ...) | `extra_fields/` |
| | 18_text_crossfit.py | precursor text score per report (TF-IDF + logistic regression on judge labels, cutoff 2017-01, cross-fitted by device) | `feat_cache/text.parquet` |
| | 42_mfr_label_sample.py | 40,000 manufacturer narratives 2011-2016 as the label sample | `mfr_label_sample.parquet` |
| | 36_mfr_llm_labels.py | LLM answers five closed questions per narrative (Morpheus) | `mfr_llm_labels.jsonl` |
| | 44_mfr_all.py | every manufacturer narrative 2011-2020 for scoring | `mfr_all.parquet` |
| | 43_mfr_distill.py | (server GPU) MiniLM learns the LLM answers and scores all narratives | `mfr_scores.parquet` |
| | 55_clearances_prep.py | 510(k) and PMA clearances linked to device boxes (`docs/clearance-linking.md`) | `clearances.parquet` |
| | 57_clearance_feats.py | family `clear` | `feat_cache/clear.parquet` |
| | 58_rhist_feats.py | family `rhist`: the device's own recall history | `feat_cache/rhist.parquet` |
| | 52_feat_cache.py | families `extra`, `insp`, `mfr`, `text`, `code`, `company`, `long` | `feat_cache/<family>.parquet` |
| loader | wl_features.py | one table of device-months with all families; the time convention; `known_label` | module |
| list | bench.py | fits the side models, stores monthly scores, compares a variant with a reference (paired bootstrap) | `bench/scores_<name>.parquet` |
| report | 88_list_report.py | the constant list counted per box (site x product code), the second reading; the headline is `94_entry_list.py`; `ceiling` adds the same-year upper bound | `bench/list_report.log` |
| analyses | reglist.py | FDA registration and listing: owner of a site, device types an owner lists | `bench/reglist_*.parquet`, `bench/key_owner.parquet` |
| | 89_size_rule.py | the length of the list from the recall volume; dynamic list against the constant 2,000 | `bench/size_rule.log`, `bench/size_rule_k*.csv` |
| | 90_list_checks.py | simple rules against S, calibration, where the list works (by device class, specialty, site size) | `bench/list_checks.log` |
| | 91_mixed_list.py | the list with devices outside MAUDE in it (number set by the probabilities), constant and dynamic, against the MAUDE-only lists | `bench/mixed_list.log` |
| | 94_entry_list.py | **the report of the adopted design**: the list per entry (owner x product code) with the outside slots, dynamic and constant; reachable share, sides, hit rates by list position, Class I, the rule R1, the count per box next to it, list size curve, where the list works | `bench/entry_list.log` |
| | 95_knowable.py | how many recalls were knowable in advance: the confirmed warnings of the judge run (linking study) next to the adopted list, per recall of 2017 + 2018, by side, root cause and report volume | `bench/knowable.log`, `bench/knowable_events.parquet` |
| | 96_explain.py | the model as explainer (log sections 86 and 89): for every caught recall a language model names the problems in the reports of the listed entry as visible on the list date (texts R up to 40 reports, H with earlier recalls, T device type only, M memory probe, W up to 400 reports in two stages); a second model compares each statement with FDA's recall reason, next to FDA's problem codes, the last recall and a chance text; steps `inputs`, `write`, `judge`, `report`, `sample` (pairs for labelling by hand); Morpheus | `bench/explain.log`, `bench/explain_events.parquet`, `bench/explain_texts__<writer>.jsonl`, `bench/explain_judged__<writer>__by_<judge>.jsonl` |
| | 97_rank_problems.py | ranking the problems that 96 finds, by properties known on the list date (log section 90): learned on 2017, tested on 2018; no better than the choice of the language model |
| | 98_tune_ranker.py | tunes the reranker and the embeddings on the verdicts of the linking judges, recalls before 2017 (log section 91); needs a GPU |
| | 99_test_ranker.py | test of 98 on the recalls of 2018: gain over the language model not above zero (log section 91) |
| | 100_reason_model.py | reasons of earlier recalls as candidates for the reason of the next one, and their labels (log section 92) |
| | 101_test_reason.py | the reason model on 2017 and 2018, cross-validated: share of recalls matched by 1 to 10 reasons against simple rules (log section 92) |
| | 102_screen_reports.py | embeddings screen every report of the 36 months before the list date, the language model reads until a batch names nothing new (log section 92, step 5); needs a GPU; no result yet |
| | 92_owner_entries.py | the adopted list entry (2026-12-14): one entry per owner x product code, second copies of a listed device give their slot to the next device; against the list by boxes, with the rule R1 built the same way | `bench/owner_entries.log` |
| | owners.py | owner of every box (registration number first, name last; listings of 2013 and 2026) and, per list year, which boxes are one list entry (same report registration number; same owner and like names; same owner in 2013 and today, or the site closed since; researched take-overs and sales with their year; a proven separation blocks every other evidence; log section 85) | `bench/box_owner.parquet`, `bench/box_first_report.parquet`, `bench/box_entries_<year>.parquet`, `bench/box_entries_open_<year>.csv` |
| | 93_owner_pairs_llm.py | a model (Claude Opus 5.5) judges pairs under one owner with unlike names: one company on the list date or bought later, with controls; the web research on them is the hand-kept table `bench/owner_pairs_research.csv` (source per row) | `bench/owner_pairs_llm.csv` |
| | 86_outside_listing.py | second list over registered devices outside MAUDE (owner and unit recall record, clearances, owner's MAUDE record) | `bench/outside_listing_<year>.parquet` |
| | 87_slivinskis_replica.py | the case-control design of Slivinskis et al. with plain MAUDE counts | printed |

Feature families (96 features with the counts): `extra` 16, `mfr` 15, `text` 8, `long` 7, `insp` 6, `company` 5,
`code` 11, `clear` 8, `rhist` 7, plus 13 count and history features from the panel. `text` and `mfr` exist only through
the judge run and an LLM; the list does not need them (EXPERIMENTS.md # 51).

## Adding an experiment

```python
from bench import MODEL_S, PARAMS_S, Bench

bench = Bench()
bench.run("my_variant", params=PARAMS_S, extra=my_frame, keys=["firm_key", "product_code", "T"])
print(bench.compare("my_variant", ref=MODEL_S))  # development cohorts only; confirm=True opens 2019
```

Write the bar into `docs/prediction-baselines-2026-10.md` before the run, and add one line to `EXPERIMENTS.md` after it.

## Current numbers (2026-12-17, log section 85)

Per entry (owner x product code, the headline), with the slots for devices outside MAUDE (`94_entry_list.py`):

| | 2017 | 2018 | 2019 |
|---|---|---|---|
| dynamic list (main design): recalls of the year on the list | 58.7% | 56.4% | 51.5% |
| of the reachable recalls (history / no history) | 76.9% (96.8 / 38.7) | 72.7% (94.3 / 28.1) | 65.3% (91.1 / 29.9) |
| first 100 / 250 / 500 entries recalled within 12 months | 74 / 52 / 41% | 76 / 56 / 43% | 72 / 53 / 38% |
| whole January list recalled within 12 months | 19.2% | 21.0% | 18.6% |
| constant list of 2,000: recalls of the year on the list | 57.4% | 56.9% | 52.3% |
| whole January list recalled within 12 months | 20.2% | 19.9% | 18.9% |
| Class I recalls on the list (dynamic) | 70.5% (2017 + 2018) | | 65.5% |

Against the list and count per site (dynamic, 2017 + 2018): +1.3 points are the definition of "caught", +3.5 the freed
slots (interval above 0). S is ahead of the rule R1 with one entry per pair by +2.08 (dynamic) / +2.31 (constant) points
on 2017 + 2018 and +4.75 / +4.44 in 2019, and catches 37.1% of the reachable no-history recalls against 19.9% (2019: 36.5%
against 9.9%).

Explanations (`96_explain.py`, log section 86, 2026-12-22; 1,203 caught recalls of 2017 + 2018, 2019 not opened): a text
written from up to 40 reports of the listed device names the problem of the later recall for 29.9% (FDA's problem codes
23.9%, the device type alone 16.0%, the text of another device 1.2%); 46.3% where the reports held a confirmed warning,
80.5% where the text cites such a report. Reading up to 400 reports in two stages gives the same share (29.8%, log section
89), although a statement of the batch lists names the problem for 52.1%: it is found and not chosen. The judge model is
not validated by hand yet.

Per box (site x product code, the second reading; model S, constant list of 2,000, MAUDE only, `88_list_report.py`):

| | 2017 | 2018 | 2019 |
|---|---|---|---|
| recalls of the year on the list | 51.1% | 51.6% | 46.1% |
| of the reachable recalls | 70.5% | 69.9% | 62.6% |
| first 100 of the list recalled within 12 months | 83% | 84% | 71% |
| first 500 | 45% | 45% | 41% |
| whole list | 22% | 21% | 20% |
| Class I recalls on the list | 67% (2017 + 2018) | | 67% |

Dynamic list per box (`89_size_rule.py`): with k tuned on 2017, 2,000 / 1,735 / 1,729 devices on average and 50.7 / 49.4 /
43.3% of all recalls; with the k of the final years (tuned on 2017-2019), 2,196 / 1,905 / 1,898 devices and 52.6 / 51.0 /
45.2%. A constant list of the same average length catches the same (within 1 point).

## Known limits of the code (from the review of 2026-12-03)

- The precursor training set (07) takes reports that are candidates of recalls public after the cutoff as certain
  negatives. It feeds the family `text` only; the list does not need that family.
- Company keys are built from the reports and recalls of all years, and they are site keys rather than companies.
  Measured on the list of 2017 (log section 59): with keys built from data before 2017, 15.9% of the listed devices
  are grouped differently by more than 10% of their reports (4.0% through later recalls alone); on the unchanged
  boxes the list performs the same (72.2% of reachable recalls against 72.4%, hit rate 19.7% against 20.4%).
- Deaths and injuries are counted by the event type of the latest report version.
- The text model is cross-fitted by device box; a recall can have boxes in both halves.
- The bootstrap treats events and devices as independent; several recalls of one device narrow the intervals a little.
