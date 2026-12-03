# What was tried on the recall list (register of experiments)

One line per experiment, so that nothing is tried a second time. The scripts of the experiments listed here were
removed in the cleanup of 2026-12-03; the scripts that build and evaluate the current list are in `README.md`. Details,
bars and full tables: `docs/prediction-baselines-2026-10.md` (section numbers in the last column). Removed scripts can
be restored from git history (numbers up to 71) or from the local backup
`data/archive/cleanup_2026-12-03/exploratory_scripts_before_cleanup.tar.gz` (72 and later were never committed).

Reading the numbers: all on validation years only (training from 2013, lists 2017 / 2018 / 2019, final years 2020-2025
untouched). "Coverage" = share of the reachable recall events whose device is on the monthly list of 2,000 in the month
the recall is initiated. From # 1 on (data week), differences are in percentage points on the pooled cohorts 2017 +
2018 with a 90% interval from a paired bootstrap; a variant needed a significant gain there and a positive result in
the sealed cohort 2019. "S" = the adopted model (LightGBM, 7 leaves, min_child 300, 300 trees).

All experiments below ran before the universe fix of 2026-12-03 (log section 50: a device has a row only once it has a
report). They are differences between two models on the same rows and were not rerun; the current numbers of the
adopted list are in `README.md`.

**Adopted:** two side models (recall in the last 36 months / none); the dynamic list as the main design (length from
the recall volume, `89_size_rule.py`) with the constant list of 2,000 alongside (slots split by each side's expected recalls);
monthly re-ranking; clearances as the one external source with a lift; the simpler trees S; the list shown in
probability order. **Everything else below did not hold.**

## 1. Early experiments, monthly alarm lists (old script numbers 12-51)

| script | idea | result | log |
|---|---|---|---|
| 12 | company recall history in other product codes | below random | 7 |
| 13 | detailed recall-history features | no lift (later rebuilt as family `rhist`, kept) | 7 |
| 19 | HistGB, LightGBM, LightGBM ranker, with and without text | all within 1 point of the history rule | 8 |
| 20 | GRU over 24 monthly vectors | same level | 8 |
| 21 | one model under four evaluation designs | AUC 0.855 / 0.832 / 0.836 / 0.774: the design sets the number | 8 |
| 22, 23 | perfect-foresight ceiling and random baseline of the alarm metric | ceiling 38.8% at k = 20, model 24.5% | 8 |
| 25 | 30 features from unused MAUDE fields (outcomes, source, reporter, lot and model concentration) | +0.5 pp, nothing without history (kept as family `extra`) | 10 |
| 26-31 | recall matcher: MiniLM fine-tuned on judge verdicts, best match of a device's reports against other firms' recalls of the code ("contagion") | check AUC 0.966, but no lift; family `contag` later removed for future information in its input filter | 11, 35 |
| 32 | separate alarm list for no-history devices | about 5x random from counts; own model and matcher add nothing | 11 |
| 33, 34 | FDA inspections, 483 citations, warning letters as company features | reach 43% of no-history recalls; no lift (kept as family `insp`) | 12 |
| 35, 41 | premise A: LLM reads manufacturer narratives before no-history recalls | confirmed defect 17.7% vs 11.2% (reader kept as family `mfr`) | 13 |
| 37-39 | premise B: new recurring failure modes within a device ("emergence") | 3x controls, peaks 2-3 years ahead; family `emerg` later removed (same input filter as 26-31) | 13, 35 |
| 40 | 12 vs 24 month catch window | ratio to random unchanged | 13 |
| 46-48 | full test of premises A and B as timing signals; replication 2018-2020, event study | no lift; A does not replicate out of sample | 14 |
| 49 | delay from the first confirmed warning to the recall | median 14.1 months, p10-p90 0.9-35.3; not predictable (R^2 -0.07) | 14 |
| 50 | 2-3 year watch list for no-history devices | about 4x random; A / B no gain | 15 |
| 51 | peer recalls of the same product code as a timing signal (herding) | within code RR 0.61, placebo 0.53: none | 14 |

## 2. Yearly and monthly lists on the old model (old script numbers 53-73)

| script | idea | result | log |
|---|---|---|---|
| 53 | harness: 24-month list per side, feature-family ablations, +2 pp bar | no history 36% -> 48-51% at 2,000 with clearances; replaced by `bench.py` | 15, 17, 36 |
| 54 | report triage: which reports to read first (reader, matcher, severity) | fails: reader about random, severity first below random | 16 |
| 56 | premise: recall risk after a clearance | which RR 2.8 / 3.4, when RR 0.87 / 1.10: tells which, not when (family `clear` kept) | 17 |
| 59 | one model over all devices, tuned probability threshold | threshold = static list; yearly total within about 20% | 19 |
| 60 | global model vs side models merged by probability; isotonic recalibration | merge starved the no-history side on the old model; recalibration worse | 20 |
| 61 | fixed budget split between the sides; predicting the yearly count | total flat for 20-40% no-history share; last year's count best | 21 |
| 62 | slot split by each side's expected count | fair share 46-51% no history (adopted, now inside `bench.py`) | 22 |
| 63 | binary vs Poisson target, tuning, ensemble | model side saturated (+-2 pp) | 23 |
| 64 | miss analysis: funnel of the events the list does not reach | 26% of recalls unreachable from MAUDE; misses look like ordinary devices | 25 |
| 65 | why reachable recalls are missed | quarterly refresh +0-3 pp; 31% of misses had a confirmed warning before the list date | 26 |
| 66 | monthly re-ranked lists vs yearly lists; fixed probability threshold | monthly ranking never worse (adopted, now inside `bench.py`); threshold drifts | 27 |
| 67 | threshold re-learned each January; list size from recent recall volume | recall volume flat; rules follow noise | 28 |
| 68 | list size from delay-corrected recall counts | tracks the volume within 11%; same catches as a constant list of the same size in the flat years 2017-2019. **Chosen by Anton as the main design, the dynamic list (2026-11-02, confirmed 2026-12-03)**, constant 2,000 alongside as the comparison; rebuilt on S and the corrected universe as `89_size_rule.py` (within 1 point of a constant list of the same size) | 29, 52 |
| (scratch) | 16 dynamic list formats against the constant list of the same average length: count windows, thresholds (fixed, relative, January anchor), model expectation, risk mass, monthly split, seasonal, hybrid | none passes (best honest result +0.3, not significant; the fixed threshold wins 2018 only and loses in the reverse direction); hindsight upper bound +2.0 / +3.0. A dynamic length sets the workload, it does not catch more per slot | 54 |
| (89) | calmer length: count set once a year, or mean of the last 3 / 6 list months | yearly fails (one noisy January count, list of 1,434 in 2018); mean 3 does not halve the swing; **mean 6 adopted**: swing 32 / 40 instead of 112 / 94 devices, same volume error, same catches; lengths 2,000 / 1,775 / 1,758 | 53 |
| 69 | warned-but-missed recalls: do the readers see the warnings? | yes (91st percentile); the limit is specificity: about 3,500 devices look as alarming, 3-5% recalled | 30 |
| 70 | Claude Opus 5.5 reads a device's year of reports (three arms) | AUC 0.67 / 0.63 vs side model 0.72 / 0.70; no better than device type + count | 31 |
| 71 | 510(k) family tree (predicate links): recall risk after a relative's recall | which RR 1.4-1.5, when RR 0.84-1.00, coverage 27-30%; as features no lift | 32, 33 |
| (harness) | T4 confirmed warnings as extra positives for the text model; label correction; newer training rows | no lift | 37, 38 |
| (server) | pretrained tabular transformers TabICL v2, TabPFN 3.5 | below LightGBM | 39 |
| (harness) | XGBoost, CatBoost, DART, class weights, random forest, extra trees, stack of five | none passes; boosting libraries interchangeable | 40 |
| 72 | kind of 483 citation (complaint handling, MDR reporting) | ratio 1.13 / 1.05: fails | 41 |
| 73 | inspections once more: wider link, 30 company and site features, citation text, no publication delay | fails, including the no-delay upper bound | 42 |

## 3. Data week and improvement loop on the bench (variants 1-143)

Scripts: 74 (variants 1-62), 75 (list rules), 76 (recall-only devices), 77 (smoothing), 78 (GUDID), 79-81 (echo
reader), 82 + `loop_feats.py` (loop rounds), 83 (device text, stopped), 84 (owner links), 85 (outside MAUDE, route A).

| # | idea | result (difference to the reference, later to S) | log |
|---|---|---|---|
| 1, 36 | Jakob's echo idea: counts without reports that name an earlier recall | +0.06 / +0.24, no effect | 43 |
| 2, 32 | reports before / after the device's last public recall | +0.98 on the old model (confirmed), 0.00 on S | 43 |
| 3-12 | discount or cap further devices of the same company on the list | -0.1 to -7.9, hit rate falls | 43 |
| 13-15, 20-27 | simpler trees (15 / 7 / 4 / 3 / 2 leaves, more regularisation) | all +1.2 to +2.4; **S = 7 leaves, 300 trees adopted** (2019: no-history side +4.7) | 43 |
| 16, 27 | newer training months weigh more | coverage -0.3, hit rate +1.2: mixed, not adopted | 43 |
| 17, 67 | 24-month training label | 0.00 / -0.31 | 43, 45 |
| 18, 34 | cross-fitted recall rate per problem code | +0.55 / +0.06, not significant | 43 |
| 19, 35 | company recall recency and counts, report growth | +0.37 / +0.79; with device bagging +0.67 (# 37), not significant together | 43 |
| 28 | one model for both sides | +0.55, not significant | 43 |
| 29, 37 | each fit sees a random half of the devices | +0.79, does not add up with # 35 | 43 |
| 30 | every third month of each device as training rows | 0.00 | 43 |
| 31 | S for no history, old trees for history | -1.89 | 43 |
| 33 | details of earlier recalls (size, action, reason keywords, open / closed) | +0.24, not significant | 43 |
| 38, 39 | rich inspection features on S; S without inspections | -0.43; +0.12: inspections closed on S too | 43 |
| 40-47 | S without one feature family (text, mfr, clear, code, company, long, extra, rhist) | every removal within 1 pp: no single family is needed | 43 |
| 48 | history side extended by devices with a recall but no MAUDE report | share of all recalls -1.25 | 43 |
| 49 | fixed slot shares instead of the expectation rule | 2017: 64.7-69.6%, 2018: 62.7-67.6%; rule kept | 43, 45 |
| 50, 51 | S on counts and recall history only; S without both judge-derived families | -2.99; -0.43: families together about 3 pp, judge-derived ones not needed | 43 |
| 52-58 | rank by the mean / maximum of the last 2-6 monthly scores | -0.8 to +0.2 | 43 |
| 59 | refit before every monthly list | +0.61, not significant | 43 |
| (A) | GUDID quiet market exit of "false alarms" (premise) | ratios 0.83-1.22, intervals include 1: not supported | 44 |
| 60 | text similarity of reports to the device's earlier recall | -0.06 | 44 |
| 61, 62 | learned echo reader (MiniLM distilled from the judges, check AUC 0.85), counts added / replacing | -0.31 / +0.31 | 44 |
| 63, 64 | learning curve: last 12 / 24 training months only | -0.55 / +0.06: 24 months = all data | 45 |
| 65-70 | 6- and 3-month labels with fresher rows; rank averages of horizons | -1.5 to -0.1 | 45 |
| 71, 73 | rows weighted by number of recall events; positives weighted 5x | +0.12 / -0.18 | 45 |
| 72, 74-78 | position within the product code (peer-relative counts); stack with label horizons | +0.49; stack +0.73 on development, no-history side 0.00 in 2019: not adopted | 45 |
| 79-86 | seven count-derived families: series shape, severity timing, problem-code structure, sites, neighbours, trajectories, ratios | -0.3 to +0.3 | 45 |
| 87-95 | training target: confirmed-warning recalls only / weighted, without Class III, without label and packaging recalls, cleaned negatives | -2.0 to +0.3 | 45 |
| 96-98 | product code and company as categorical identities | -3.1 to -5.1 | 45 |
| 99-126 | parameter search per side | no-history side: nothing; history side +1.2 with stronger regularisation on development | 45 |
| 113, 114, 127-131 | kind of clearance (510(k) type, PMA supplement reason), company clearance activity, 510(k) review details | +0.2 to +0.6, not significant | 45 |
| 132, 133 | new device versions in the UDI database | -1.22 (phase-in drift) | 45 |
| 134-139 | history side without one feature family | no gain | 45 |
| 140, 141 | stack: regularised history side + clearance kind | +1.10 on development, -0.68 in 2019: fails | 45 |
| 142 | recalls credited to every site of the registered owner | -9.4 (duplicates of one company device fill the list) | 46 |
| 143 | recalls also credited to boxes with >= 3 judge-confirmed warning reports | -0.24 | 46 |
| (ceiling) | model trained on the list year itself, cross-fitted by device | +0.12 (fixed universe: -0.77): S is at the information ceiling of the features | 46, 50 |
| (stopped) | word model trained directly on the device label | stopped before a result (text was tested in four forms before) | 45 |
| (route A) | second list for devices outside MAUDE from earlier recalls and clearances | 500 devices: 12 / 15 unreachable recalls, hit rate 2-3%; ceiling 16-24% of them | 48 |

Looks at the sealed cohort 2019: five (after-recall features, S, two stacks, the description of the probability order).

## 4. Not model experiments, results that stand

| what | result | log |
|---|---|---|
| list in probability order (same 2,000 devices) | first 100: 79 / 87 / 70% recalled within 12 months instead of 59 / 61 / 52% | 47, 50 |
| one list by probability instead of two sides | on the fixed universe no gain (-0.7 / +0.8 / -0.4 of reachable recalls), no-history recalls 39 / 30 / 32% -> 29 / 23 / 24%; not chosen | 45, 50 |
| list size (2018) | 52 / 69 / 77 / 80% of reachable recalls at 1,000 / 2,000 / 3,000 / 4,000 | 45, 50 |
| is 2,000 the right length? curve from 250 to 4,000 | no step between 1,000 and 3,000; slots from 1,000 to 2,000 still pay 4 to 8 times the rate outside the list, slots beyond pay less; the level of about 2,000 holds (the length itself follows the size rule of script 68) | 51 |
| devices outside MAUDE, registered listing as the universe (`86_outside_listing.py`, kept) | far above random; on the fixed universe a second list of 500 adds 2.4 / 3.0 of 100 recalls at 3.6 / 5.6% hit rate, about what 500 more slots on the main list add; an open design option | 48, 50 |
| replica of the Slivinskis design (`87_slivinskis_replica.py`, kept) | "device has any MAUDE report": sensitivity 82-85%, specificity 98% | 49 |
| serious recalls | 64 / 64% of all Class I recalls on the list of 2,000 at initiation | 49, 50 |
| site keys | the "company keys" are site keys (9,864 keys, 10,060 sites); open item for the test round | 46 |
