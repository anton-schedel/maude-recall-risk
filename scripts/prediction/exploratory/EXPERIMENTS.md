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

**Adopted:** one list entry per owner x product code (2026-12-14, log section 78); two side models (recall in the last 36 months / none); the dynamic list as the main design (length from
the recall volume, `89_size_rule.py`) with the constant list of 2,000 alongside (slots split by each side's expected recalls); slots of either list for the riskiest devices outside MAUDE, their number set every January by the probabilities (`91_mixed_list.py`, adopted 2026-12-09, log section 63);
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
| 68 | list size from delay-corrected recall counts | tracks the volume within 11%; same catches as a constant list of the same size in the flat years 2017-2019. **Chosen by the author as the main design, the dynamic list (2026-11-02, confirmed 2026-12-03)**, constant 2,000 alongside as the comparison; rebuilt on S and the corrected universe as `89_size_rule.py` (within 1 point of a constant list of the same size) | 29, 52 |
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
reader), 82 (loop rounds), 83 (device text, stopped), 84 (owner links), 85 (outside MAUDE, route A).

| # | idea | result (difference to the reference, later to S) | log |
|---|---|---|---|
| 1, 36 | the supervisor's echo idea: counts without reports that name an earlier recall | +0.06 / +0.24, no effect | 43 |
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
| 144 | recalls and reports of sister sites of the same owner as features (not as labels) | premise weak (2.4 vs 2.0%, 2.7 vs 1.7% recalled; 6% of the recalled no-history devices have one); -0.26, no-history side -0.53, not significant | 57 |
| 145 | remedial action field of the reports (Recall, Repair, Replace, Notification), seven features | alone 3x the base rate, as features -0.26, no-history side 0.00, first 100 +0.5 (not significant) | 60 |
| 146 | second list outside MAUDE with the clearances of the unit and owner and the owner's MAUDE record (`86_outside_listing.py`) | **passes**: at 2,000 units +2.33 points of the unreachable recalls (+0.83 .. +3.85), 2019 positive; list of 500 adds 2.7 / 3.1 / 3.9 of 100 recalls at 4.0 / 5.6 / 6.6% hit rate, as much as 500 more main-list slots; adoption bar of section 48 met in 2018 and 2019, just missed in 2017; decision open with author and supervisor | 61 |
| 147 | second list outside MAUDE: all clearances linked by applicant name, owner inspections through the FEI, listing structure | fails: 0.00 at 2,000 units (-1.21 .. +1.21), -0.67 at 500; inspections do not help outside MAUDE either | 62 |
| (mix) | the riskiest units outside MAUDE inside the list of 2,000, or on top of it | inside: 100 units give +0.3 / +0.3 / +0.4 points of all recalls and +0.5 to +0.7 of hit rate, a handful of recalls; on top: 2,000 + 500 outside = 55.1 / 53.8 / 51.0% of all recalls, slightly better than a main list of 2,500 (54.5 / 53.4 / 49.2%) on coverage and hit rate | 62 |
| (premise) | FAERS (drug adverse events) as a firm-level feature: firms that file device-related FAERS reports; and FDA Early Alerts (leads of an expert interview) | FAERS, checked on two full years with three links (firm exact, firm scored match, drug name against device brand name): the product link does not exist (0.2 to 1.1% of devices), device-related drug reports carry nothing (x1.1 to x1.4), and "owner files any drug report" (x1.6 to x1.95, 12 to 17% of the recalled no-history devices) gains 0.0 / -1.0 points when added to S. Last round: drug name anywhere in the brand name (2 to 5% of recalled devices), active ingredient (matches material words like SILICONE, TITANIUM; +0.0 / +0.3 on S), lot numbers (loose matches are coincidences, same firm in 4%; strict: about 60 shared device boxes; recalled lots of unreachable recalls: 3 of 309, 0 of 292): closed for good. Early Alerts start 2024-11: not testable on the validation years | 64 |
| 148, 149 | last survey of FDA sources on the level of site or owner x product code: import refusals (FEI, product code, date; files from 2002) as features for S and for the outside model; Alternative Summary Reports looked at and not built (141 manufacturer x product code pairs, published only in 2019) | premise on the line (owner with a refusal: 38% of the recalled no-history devices, ratio 1.54 / 1.41); 148: -0.26 (-0.82 .. +0.31); 149: -0.33 (-0.87 .. +0.17): fails, closed | 65 |
| 150 | outside model on a wider universe: 2026 listing plus the archived registration and listing files of February 2013 (firms and devices that left since); and on the 2013 listing alone as a check of the snapshot limit | premise passes (53 / 56 more unreachable recalls on a unit); at 2,000 units +0.50 (-1.57 .. +2.43): fails; first 250 units +1.16 (+0.15 .. +2.28), not the bar; 2013 listing alone catches as many in the first 250 and 500 as the 2026 snapshot: the result does not rest on the snapshot | 66 |
| 151 | the wider universe of 150 inside the list (outside slots by probability, `91_mixed_list.py` rule) against the adopted outside slots | dynamic list +0.18 (-0.23 .. +0.61), hit rate slightly lower: fails | 67 |
| 152 | one entry per owner x product code: duplicate slots (a further site of an owner already listed with the same product code, about 135 of 2,000) go to further devices; same scores, measure per owner x product code (`92_owner_entries.py`) | **passes**: dynamic +0.60 (+0.33 .. +0.88), constant +0.92; 2019 +0.83 (+0.40 .. +1.32); the rule R1 gains as much; adopted as the list entry and the headline on 2026-12-14 with the entries of the rows below (log section 78) | 68, 78 |
| (152, refined) | which boxes are one list entry (`owners.py`): same registration number on the reports before the list year, or same owner (listing of 2013 or 2026) and like names before the list year; the owner alone never merges (it projects later take-overs back: Wright and Stryker 2020, Smiths and ICU 2022) | audit of 485 merges on the January lists 2017 + 2018: 466 with direct evidence, 19 through a third box, none found wrong, 1 arguable; 233 / 252 of 2,000 slots are second copies; one entry per pair +1.39 (+0.98 .. +1.82) dynamic, +1.71 constant; 2019 not opened for this version | 73-75 |
| (152, judged pairs) | Claude Opus 5.5 judges the 334 open pairs (one owner, unlike names) that can meet on a list: same company, or taken over and from which year (`93_owner_pairs_llm.py`, `bench/owner_pairs_llm.csv`); only high-confidence answers join | controls: 53 of 60 different-owner pairs called different, none related with high confidence; 28 take-over years read, 1 wrong; joins 73 / 95 listed boxes; one entry per pair +1.57 (+1.15 .. +2.02) dynamic, +1.94 constant on 2017 + 2018; 2019 not opened | 76 |
| (152, researched pairs) | web research by six agents on the 193 pairs the model was unsure about and on all 90 high-confidence take-over years (`bench/owner_pairs_research.csv`, source link per pair) | 160 verified, 106 likely, 17 unknown; model years wrong: 3% at high, 29% at medium, 88% at low confidence; 14 / 13 listed pairs stay undecided (under 1% of the entries); one entry per pair +1.52 (+1.11 .. +1.97) dynamic, +1.89 constant on 2017 + 2018; 2019 not opened | 77 |
| (152, the adopted list) | description, no bar: the full adopted list per entry with the slots for devices outside MAUDE, dynamic and constant, with the count per box next to it and the rule R1 built the same way (`94_entry_list.py`); an outside unit that is in MAUDE under the owner per box is dropped | reproduces sections 63 and 77; recalls on the list 57.2 / 54.5 / 50.4% (dynamic), 56.1 / 55.0 / 51.5% (constant); counting effect +1.9, freed slots +1.85 (+1.39 .. +2.34) on 2017 + 2018 and +2.38 (+1.50 .. +3.25) in 2019 (tenth look); S ahead of R1 +1.66 / +4.24; first 100 per entry 69 / 79 / 72% (boxes 79 / 87 / 70%: second copies) | 78, 79 |
| (count) | the recalled device by identifiers (`idboxes.py`): a recall also belongs to boxes with >= 3 reports matched through the linking tiers T1-T3 (UDI, catalog family, premarket number; no judge) under the same registered owner or a key the pipeline already ties it to, also under another product code; same lists, another count | counting effect +1.85 (dynamic) / +1.94 (constant) points of all recalls on 2017 + 2018 (40 / 42 recalls; 25 leave "not reachable"); S ahead of R1 +2.31 / +2.63 under it; without the guard 42% of the boxes belong to another owner; the link is a device line (judges: same product or family for 58% of the boxes); **the part with the same owner and the same product code is adopted as a mapping fix (2026-12-16): 11 of the 40 recalls, +0.51; 2019 +0.93**; the links to other product codes are left out, they break the unit | 81-83 |
| 159 | S refitted with own recall history, sides and training labels under all identifier boxes of the row above, other product codes included (code removed 2026-12-16) | **fails**: dynamic -0.55 (-1.32 .. +0.27), both cohorts negative; constant -0.32; the history side holds more boxes with the same slots (reach 95.2 -> 92.6%), first 100 and 250 denser, no more recalls; R1 the same (-0.51); no look at 2019 | 82 |
| 160 | the mapping fix in the pipeline, one recall-to-box table for features, labels, size factors, outside ranking and count; S refitted with the same settings | guard met: dynamic +0.51 (-0.13 .. +1.13), constant +0.60 on 2017 + 2018; 2019 -2 / -8 recalls (twelfth look): no measurable change, **adopted for consistency**; dynamic 57.8 / 55.9 / 51.1%, constant 56.8 / 56.5 / 51.7% | 84 |
| 161 | no undecided firm pairs: `owners.entries` also uses the first report of a box that starts in the list year, the same owner in FDA's registry of 2013 and today, closed sites, sales with their year, and blocks joins of firms proven apart; 75 researched rows | undecided pairs on the lists 17 / 12 / 10 -> 0 (January), also on all monthly lists; dynamic +0.69 (+0.42 .. +0.99) on 2017 + 2018, 2019 +0.41 (thirteenth look), no recall lost; about half of it is the count; **adopted**: dynamic 58.7 / 56.4 / 51.5%, constant 57.4 / 56.9 / 52.3% | 85 |
| (tested) | contact office, manufacturer address and manufacturing site on the reports as evidence for one firm | no false match, but contact fields filled on 1.7% of the reports and hardly any address shared: not used | 85 |
| 153, 154 | the clearance itself as the unit outside MAUDE: recalls name their 510(k) numbers (exact link); ranking of the 510(k)s of the last 10 years; as half of the outside list (153) and competing for list slots by probability (154) | premise passes (14% of the unreachable recalls name a recent clearance outside the universe); ranking four to five times random; 153: -1.16 (-2.70 .. +0.34); 154: -0.42 (-0.82 .. +0.00): fails | 69 |
| 155 | clearance units that no MAUDE report cites (`pma_pmn` of the report index), competing for list slots by probability | -0.18 (-0.56 .. +0.18): fails; an even exchange with the last listed devices; clearance unit closed in every form | 69 |
| 156 | the adopted clearance feature of 146 with more site keys tied to owners through the 2013 listing (40.0 -> 50.8% of the keys), universe unchanged | 0.00 at 2,000 units (-1.14 .. +1.09): fails | 70 |
| 157, 158 | a model of its own for the silent no-history devices (at most 2 reports in 12 months; 53% of the recalled no-history devices, 13% of them on the list): split alone, and with the feature set of the outside model (owner's recall record, clearances, owner's other devices) | 157: -0.32 (-0.81 .. +0.20), no-history side -1.40; 158: +0.13 (-0.51 .. +0.80): fails; same number of recalled silent devices on the list | 72 |
| 162-164 | which other products the company recalled: its recalls in other codes weighted by how related the codes are (162 all; 163 recalled together by the same company, or made by the same companies; 164 same regulation number or specialty); no-history model only, slot split of S | premise holds (highest third of relatedness 5 to 8% recalled, lowest 2 to 3%, 2014 to 2016), but nothing on top of S: no-history side -0.91 (-2.41 .. +0.54) / -1.82 (-3.41 .. -0.36) / -0.55 (-1.77 .. +0.57): fails; 2019 not opened | 87 |
| (premise) | how widely a device is in use: CMS Open Payments (payments to physicians by company and device name, files as first published), linked by company and brand name | stopped at the reach check, January 2017: 18.2% of the recalled no-history devices linked, but 9 of 50 links wrong (limit 10%); 6.4% after cleaning, 4.6% of the silent ones; linked devices recalled as often as S expects (1.09, 0.89 .. 1.31); not on the bench | 88 |
| (ceiling) | model trained on the list year itself, cross-fitted by device | +0.12 (fixed universe: -0.77): S is at the information ceiling of the features | 46, 50 |
| (stopped) | word model trained directly on the device label | stopped before a result (text was tested in four forms before) | 45 |
| (route A) | second list for devices outside MAUDE from earlier recalls and clearances | 500 devices: 12 / 15 unreachable recalls, hit rate 2-3%; ceiling 16-24% of them | 48 |

Looks at the sealed cohort 2019: thirteen up to 2026-12-17 (log section 85); the first five were the after-recall features, S,
two stacks and the description of the probability order.

## 4. Not model experiments, results that stand

| what | result | log |
|---|---|---|
| simple rules against S (2017 / 2018) | "most own recalls in 36 months": first 100 recalled at 78 / 80% (S 79 / 87%), same catches as S up to 1,000 slots, but 0 to 9% of the no-history recalls (S 38.5 / 29.6%); at 2,000 S +6.3 / +2.2 points; S against the same slots filled by rules +6.8 / +8.9. Report volume alone: 52 / 47% at 2,000 | 56 |
| calibration of S | expected recalls per side within 14% of the observed; probability bands follow the observed rates; no recalibration | 56 |
| list in probability order (same 2,000 devices) | first 100: 79 / 87 / 70% recalled within 12 months instead of 59 / 61 / 52% | 47, 50 |
| one list by probability instead of two sides | on the fixed universe no gain (-0.7 / +0.8 / -0.4 of reachable recalls), no-history recalls 39 / 30 / 32% -> 29 / 23 / 24%; not chosen | 45, 50 |
| list size (2018) | 52 / 69 / 77 / 80% of reachable recalls at 1,000 / 2,000 / 3,000 / 4,000 | 45, 50 |
| is 2,000 the right length? curve from 250 to 4,000 | no step between 1,000 and 3,000; slots from 1,000 to 2,000 still pay 4 to 8 times the rate outside the list, slots beyond pay less; the level of about 2,000 holds (the length itself follows the size rule of script 68) | 51 |
| devices outside MAUDE, registered listing as the universe (`86_outside_listing.py`, kept) | far above random; a second list of 500 adds 2.7 / 3.1 / 3.9 of 100 recalls at 4.0 / 5.6 / 6.6% hit rate (with the clearance features of section 61), as much as 500 more slots on the main list; an open design option | 48, 50, 61 |
| replica of the Slivinskis design (`87_slivinskis_replica.py`, kept) | "device has any MAUDE report": sensitivity 82-85%, specificity 98% | 49 |
| serious recalls | 64 / 64% of all Class I recalls on the list of 2,000 at initiation | 49, 50 |
| site keys | the "company keys" are site keys (9,864 keys, 10,060 sites); kept as the unit, stated as a limitation (author, 2026-12-03) | 46 |
| where the list works (2017 + 2018) | on the list: 73.8% of recalls of life-sustaining devices, 64.1% of Class I recalls, 63.4% implants, 71 to 75% cardiovascular and radiology; 31.6% device class I, about 40% surgery and anesthesiology, 30.6% for sites with at most 10 reports a year; listed devices recalled at 15 to 30% in every group | 58 |
| how many recalls were knowable in advance: the judge run next to the adopted list, recalls of 2017 + 2018 (`95_knowable.py`) | of the 537 reachable no-history recalls 40.0% had a confirmed warning (both judges) visible on the list date and 49.9% a confirmed or possible one, three quarters at least 6 months earlier; the list holds 44.2% of the warned and 27.3% of the not warned; 120 warned and missed recalls = 5.5% of all recalls, the most any better reading of reports could add; design faults are warned most (50.6%) and caught about as often as production faults (32.5 against 32.9%); with no report in 12 months 1.7% are on the list; history side 48.4% warned, not reachable 6.3% | 80, 85 |
| the model as explainer: a text written from up to 40 reports of a listed device, visible on the list date, against FDA's reason of the later recall; 1,203 caught recalls of 2017 + 2018 (`96_explain.py`; writer Gemma 4 31B, judge Qwen3.8 Flash Next; bar fixed before the run) | bar passed: the text names the problem of the recall for 29.9% (FDA problem codes 23.9%, +6.1 (+3.7 .. +8.3); device type alone 16.0%; memory probe 19.0%; chance 1.2%); same or related problem 67.2%, but the device type alone gives 62.3%; earlier recalls add nothing (+0.4); with a confirmed warning in the reports 46.3%, and 80.5% when the text cites a warning report, which was among the 40 shown for only 48.8%: the selection of the reports is the limit; judge not yet validated by hand, 2019 not opened | 86 |
| the explainer reads more: up to 400 reports in batches of 40, a list of problems per batch, then three named from all lists (`96_explain.py`, text W; bar fixed before the run) | fails: 29.8% against 29.9% for 40 reports, -0.1 (-1.6 .. +1.4); but a statement of the batch lists names the problem of the recall for 52.1% (lists of another device 6.5%), 81.0% of the recalls with a confirmed warning: found and not chosen (found minus chosen +22.3); orders by size or recency of the statements do no better than the writer; the 40-report text stays | 89 |
| ranking the problems found in the batch lists by properties known on the list date (reports, time, severity, earlier recalls, wording, the writer's choice), learned on 2017, tested on 2018 (`97_rank_problems.py`; bar fixed before the run) | fails: three statements match 29.7% of the 586 recalls against 30.7% for the writer's text from 40 reports, -1.0 (-3.5 .. +1.5); random three 21.5%, found 53.2%; weak separation (area inside a device 0.67) that still grows with the training data | 90 |
| a reranker (three seeds) and embeddings tuned on the verdicts of the linking judges for recalls public before 2017 choose the problem (`98_tune_ranker.py`, `99_test_ranker.py`; base model bge-base-en-v1.5; bar fixed before the training) | fails: 32.3% of the 586 recalls of 2018 against 30.7% for the writer's text, +1.5 (-1.3 .. +4.4); on held-out device types the reranker reaches an area of only 0.59 to 0.63; choice of the problem closed | 91 |
| the reason model: problems found in the reports plus the reasons of earlier recalls (own, same product code) as candidates, ranked by small trees on wording, earlier recalls, counts, timing, tuned embeddings (`100_reason_model.py`, `101_test_reason.py`) | development years, cross-validated: three reasons match 37.7% of the 1,203 recalls; the rule last recall + two statements of the text 35.0%, +2.7 (+0.5 .. +4.7); the text alone 29.9%; one reason 24.1% against 17.2%; no gain without recall history; test on 2019 open | 92 |
| the reason model with 1,928 more training recalls of 2014 to 2016 (`101_test_reason.py training 2016 2015 2014`) | not kept: three reasons 36.8% against 37.7%, -0.8 (-2.1 .. +0.4) | 92 |
| the reason model learned on 2017 + 2018 and applied to the 1,928 recalls of 2014 to 2016, firms tested left out (check added after the row above) | the gain is found again: three reasons 36.7% against 34.1% for last recall + text, +2.6 (+1.1 .. +4.3); one reason +6.0; against the own earlier recalls +13.5 | 92 |
| keys built from all years, measured on the list of 2017 | with keys as of 2017, 15.9% of the listed devices are grouped differently by more than 10% of their reports (4.0% through later recalls alone); the list performs the same on unchanged boxes (72.2% vs 72.4% of reachable, hit rate 19.7 vs 20.4%); open with author how to treat it in the final years | 59 |
