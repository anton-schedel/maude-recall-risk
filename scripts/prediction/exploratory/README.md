# Exploratory prediction experiments (2026-10-17 .. 10-30)

Not part of the tested pipeline: no unit tests, validation years only (2013-2016 training, 2017 development, 2018 /
2019 confirmation, 2020 only as outcome period; test years 2021-2025 untouched). Results and readings:
`docs/prediction-baselines-2026-10.md` (index at the top); current state: `docs/handoff-2026-11-10.md`. Inputs and
outputs live in `data/prediction/exploratory/`.

Run from the repo root with `.venv/bin/python -W ignore scripts/prediction/exploratory/<script>.py`. LightGBM needs
OpenMP: the scripts preload torch's `libomp.dylib` (no Homebrew needed). Several scripts accept `SMOKE=1`.

## Current pipeline (yearly lists on January 1)

Feature families are cached per device-month in `feat_cache/` and loaded by `wl_features.py` (59-63) or by harness 53:

| family | built by | content |
|---|---|---|
| extra, long, code, company, insp, contag, emerg, text, mfr | 52_feat_cache.py | raw MAUDE fields, long-term trends, product-code base rates, company size, FDA inspections; judge-derived: recall matcher, failure-mode emergence, precursor text, manufacturer reader |
| clear | 55 -> 57 | 510(k) / PMA clearances (openFDA), linking in `docs/clearance-linking.md` |
| rhist | 58 | the device's own recall history (counts, recency, class, breadth) |

Fixed 2026-10-30: the precursor text family `text` now uses `train/precursor_cutoff2017.parquet` built by 07 on the
final judge labels (before: a 10-14 snapshot copy); effect within +-3 pp (baselines section 24).

## Scripts

| script | question | result in short |
|---|---|---|
| 12_company_hist.py | company recall history in other codes (monthly alarms, k = 20) | below random |
| 13_hist_feats.py | detailed recall-history features (monthly alarms) | no lift; yearly lists: see 58 |
| 18_text_crossfit.py | cross-fitted text features per device-month | input of 19 / 20 / 21 and of family `text` |
| 19_complex_models.py | HistGB, LightGBM, LightGBM ranker, +/- text (monthly alarms) | all within 1 point of the history rule |
| 20_seq_model.py | GRU over 24 monthly vectors (EPOCHS=10) | same level |
| 21_design_effect.py | same model under four evaluation designs | AUC 0.855 / 0.832 / 0.836 / 0.774 |
| 22_oracle.py | perfect-foresight ceiling of the alarm metric | k=20: 38.8%; model 24.5% |
| 23_random_baseline.py | random alarm baseline | random_baseline.csv |
| 24_extra_fields.py | unused MAUDE fields per report (outcomes, source, reporter, lot, model, manufacturer evaluation) | 380 MB, extra_fields/ |
| 25_extra_fields_eval.py | 30 extra device-month features vs counts + history | +0.5 pp at k=20, nothing without history (below bar) |
| 26_matcher_trainset.py | judge-labelled report vs recall-reason pairs (train <= 2016, check 2018-2020) | 332k train, 60k check |
| 27_matcher_train.py | (server GPU) MiniLM fine-tuned on judge verdicts vs TF-IDF / off-the-shelf | check AUC 0.966 vs 0.814 / 0.791 |
| 28_matcher_inputs.py | first event descriptions of 7.65 M reports + recall reasons for encoding | matcher_reports / matcher_recalls |
| 29_matcher_encode.py | (server GPU) per report best match vs other-firm recalls of the code (24 m) | matcher_scores.parquet |
| 30_contagion_eval.py | contagion features vs counts + history | no lift (k=20 24.5-24.7%) |
| 31_contagion_diag.py | premise and lift check | recent peer recalls match no better than old ones |
| 32_second_list.py | separate monthly alarm list for no-history devices, own model, +/- contagion | about 5x random from counts; own model and matcher add nothing |
| 33_inspections_ceiling.py | FDA Dashboard inspections: reach of no-history recalls, lift by status | 43% reached; 1.3% -> 3.0% |
| 34_inspections_eval.py | inspections, 483 citations, warning letters as company features | no lift (k=20 24.3% vs 24.5%) |
| 35_capa_sample.py / 36_capa_llm.py / 41_capa_premise.py | premise A: LLM reads manufacturer narratives near / far before no-history recalls 2014-2016 | confirmed defect 17.7% vs 11.2% |
| 37_emergence_prep.py / 38_emergence_scores.py / 39_emergence_premise.py | premise B: new recurring failure modes within a device (matcher) | 3x controls, peaks 2-3 y ahead |
| 40_horizon.py | 12 vs 24 month catch window, baselines | no-history ratio to random unchanged |
| 42_mfr_label_sample.py / 43_mfr_distill.py / 44_mfr_all.py | 40k Qwen labels -> MiniLM manufacturer reader -> all 6.1 M narratives | AUC 0.93-0.975 vs LLM |
| 46_timing_eval.py | full test of A and B, 12 / 24 m, one list and the second list | no lift |
| 47_timing_diag.py / 48_verify_timing.py | device-level gradient; verification (replication 2018-2020, event study, trace) | A does not replicate out of sample |
| 49_delay.py | first confirmed warning -> recall delay | median 14.1 m, p10-p90 0.9-35.3, R^2 -0.07 |
| 50_watchlist.py | 2-3 year watch list for no-history devices | about 4x random, A/B no gain |
| 51_herding_premise.py | peer recalls of the same code as a timing signal (Hawkes idea) | within code RR 0.61, placebo 0.53: none |
| 52_feat_cache.py | nine cached device-month feature families (see above) | feat_cache/ |
| 53_watchlist_harness.py | 24-month list per universe (UNIV=nohist default / hist), cohorts 2017-2019; ablations (SETS, MODELS, TRAIN_ALL, NS, TAG env) | no history: 36% -> 48-51% at N=2,000 with clearances; history: +12-17 pp over "most reports" at N=250 |
| 54_triage_eval.py | report triage inside no-history devices: reader / matcher / severity vs random | fails: reader ~ random; severity first below random |
| 55_clearances_prep.py | openFDA 510(k) + PMA clearances -> device boxes: learned from cited numbers, registration & listing, names as fallback | clearances.parquet; 92.5% correct (510(k) 83.4%, names alone 77.0%) |
| 56_clearance_premise.py | premise: recall risk after a clearance; which (MH by code) and when (MH by box, placebo) | which RR 2.8 / 3.4; when RR 0.87 / 1.10: which only |
| 57_clearance_feats.py | feature family "clear" | feat_cache/clear.parquet |
| 58_rhist_feats.py | feature family "rhist" (no root cause: updated after the fact) | feat_cache/rhist.parquet |
| 59_threshold.py | one model over all devices, 12 m: calibration and a threshold tuned on 2017 vs static list vs rule | yearly total within ~20%; threshold = static list on F1; p >= 0.5: 60-75% precision |
| wl_features.py | shared loader for 59-63 | module |
| 60_combined.py | global model vs side models merged by probability; isotonic recalibration on last year's list | merge by probability loses the no-history side (read with 61 / 62); recalibration worse |
| 61_two_lists_counts.py | A: two side models with a set budget split (24 m); B: predicting the yearly recalled-device count | total flat for 20-40% no-history share; last year's count best (2-6% error) |
| 62_dynamic_split.py | slot split set by each side's expected count, vs fixed shares and global (N = 2,000, 24 m) | fair share 46-51% no history; +8-10 pp no history for -1-2 pp total |
| 63_max_recalls.py | one list, 12 m: binary vs poisson vs tuned vs ensemble | model side saturated (+-2 pp); ensemble never worse |
| 64_miss_analysis.py | which events the N = 1,000 list misses: funnel, outside the universe, missed vs caught vs not recalled | 26% of events unreachable from MAUDE; misses look like ordinary devices; no source qualifies |
| 65_miss_deep.py | why reachable recalls miss the list: quarterly refresh, judge warnings before the list date, company neighbours, concentration | refresh +0-3 pp (fails); 31% of misses had a confirmed warning report before the list date = main lift candidate |
| 66_living_list.py | monthly scores per side: re-ranked lists and a tuned threshold vs the yearly two-list design (12 m) | monthly ranking +0.5-3.6 pp in all cells (below bar); fixed threshold shrinks the list after retraining (calibration drift) |
| 67_adaptive_threshold.py | threshold re-learned each January (isotonic on the newest known year) and size from recent recall volume | volume flat (~750 devices / 12 m); rules swing the list size with model noise; at equal size identical catches |
| 68_volume_rules.py | per-side size from time-correct recall counts, with publication-delay correction | monthly delay-corrected count tracks volume within 11% (one cell -19%); size rules cannot gain in flat years |
| 69_warned_missed.py | warned-but-missed events: do the readers score the warning reports high, and why is the device still ranked low? | readers see them (91st pct); specificity problem: ~3,500 no-history devices look as alarming, 3-5% recalled |
| 70_llm_reader.py | Claude Opus 5.5 reads a no-history device's year of reports (Message Batch, three arms: reports / device type only / + manufacturer) | AUC 0.67 / 0.63 vs side model 0.72 / 0.70; reports add nothing over device type + count; $19.77 |
| 71_lineage_premise.py | premise: 510(k) family tree (open predicate links); recall risk after a parent / child / sibling recall, which (MH by code) and when (MH by box, two placebos), coverage | which RR 1.4-1.5; when RR 0.84-1.00; coverage 27-30%: which only, fails the timing bar |

Removed 2026-10-30 (computed on superseded data or replaced; numbers that remain in the baselines note are marked
there): 00 (copy of 07), 01 (first text spike), 02 / 03 / 04 / 06 / 10 / 11 (old >= 3-report universe `panel_D`), 05
(10-14 judge snapshot), 07 / 08 / 09 / suspects (site-key migration checks), 14 / 15 (first clearance test, superseded by
55-57), 16 / 17 (superseded by 53, 59-62).

Code review 2026-11-09 / 10 (baselines sections 35-36): `wl_features.py` is the single loader (also for 53); families
contag and emerg were removed from it (future information in 28's product-code filter; 26-31, 37-39 remain as the record
of the matcher and contagion experiments, 52 still builds the two caches but nothing loads them); 18 trains on the text
at receipt; 58 counts a recall from its public month; labels via `wl_features.known_label`. Rerun on the corrected setup:
53, 62, 66, 68, 69 (logs in `data/prediction/exploratory/fix_logs/`). Not rerun: 59-61, 63-65, 67, 70.
