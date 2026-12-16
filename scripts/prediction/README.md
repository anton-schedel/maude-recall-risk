# Prediction study: scripts (design: docs/prediction-design-2026-10-14.md)

Results: `docs/prediction-baselines-2026-10.md` (index at the top); current state: `docs/handoff-2026-12-03.md`.
The recall list built on this pipeline (features, model, evaluation): `exploratory/README.md`; everything that was tried: `exploratory/EXPERIMENTS.md`. Current universe = all device boxes (`panel_D_all`, 05 `D all`);
the rule variants A / B and the old >= 3-report universe (`panel_D`) were dropped and their outputs deleted (2026-10-30).

| script | output (data/prediction/) | what |
|---|---|---|
| pred_rules.py | | paths, day/month helpers, rule D (`version_texts`, `report_days`), `firm_key_table`, `attach_name_keys`, `public_day`, `box_rows`, `precursor_labels`, test-year guard |
| 01_report_stream.py | reports/, texts/, reports_log.json | one row per report + dated text entries (rule D) |
| 02_firm_keys.py | firm_keys.parquet, box_names.parquet, site_company.parquet | names anchored on majority registration number (site key), unanchored names attached to the best anchored key within the product code (calibrated `rules.IdfFirmMatcher`), sites grouped into companies (`company_keys`, 2026-10-18) |
| 03_recall_stream.py | recalls.parquet, recall_boxes_names.parquet | events 2008+, public day, mapped onto boxes (FEI or calibrated name match) |
| exploratory/idboxes.py | recall_boxes.parquet | the table every later script reads: the mapping of 03 plus the sites a recall's device identifiers name (after `exploratory/owners.py`, before 05) |
| 04_box_months.py | box_dev_D, box_prob_D | monthly counts per box under rule D (the bounds A / B can still be built; not used) |
| replay.py, 05_replay_panel.py | panel_{mode}.parquet | features visible at month T, next initiation after T (2013-07 .. 2020-12) |
| pred_eval.py, 06_baselines.py | eval/baselines_*.csv | k alarms per month (plain / 12-month cooldown / one per device box), precision, coverage, lead-weighted score |
| 07_precursor_trainset.py | train/precursor_cutoff<YYYY>.parquet | training set of the precursor model |

Tests: `.venv/bin/python -m pytest tests/prediction -v`. Test years (>= 2021-01) only with `TEST_REPLAY=1`. (The final round of the list covers the list years 2020-2025, see `exploratory/README.md`.)

Run totals (2026-10-17, after the final-review fix pass):
- 01: 268 files, 22,713,840 records, 0 without receipt date, 263 flagged "Followup" without parseable follow-up dates
  (treated as no follow-ups); texts 4.9 GB (zstd). `problems` and `remedial` carry no visibility date of their own:
  consumers apply rule D through `n_suppl` / `day_last` (visible at the last follow-up when n_suppl > 0).
- 02: 22,498 manufacturer names -> 19,757 keys after registration-number anchoring -> 10,060 after attaching 9,697
  names without manufacturer reports of their own (matcher mode "min", cutoff 0.30); 40,025 firm + code boxes.
- 03: 18,975 recall events initiated 2008+ (public date from the enforcement report_date for 14,897; event_date_posted
  for 4,041, almost all before 2013; initiation + 51 days for 37); 84.1% of 2013+ events mapped (median one box;
  15,396 FEI links, 9,279 name links).
- 04: 22,601,100 reports in boxes, 367,774 problem boxes (codes counted once per report).
- 05: panel D (old >= 3-report universe, superseded) 1,846,010 box-months 2013-07 .. 2020-12.
- 07: precursor_cutoff2017.parquet 746,317 reports, 34,215 positives.

Amendment 2026-10-18 (company keys, `pred_rules.company_keys`; checks in docs/prediction-baselines-2026-10.md
section 5; the site-level outputs and their check scripts were deleted 2026-10-30):
- 02: 10,060 site keys -> 9,864 company keys; 37,897 boxes; site_company.parquet maps every site key incl. recall FEIs.
- 03: 83.3% of events 2008+ mapped (84.3% of 2013+), via FEI 17,739 / name 5,465 box links.
- 05: panel D (old universe, superseded) 1,783,946 box-months.
- 05 `all` (2026-10-18): panel_D_all 6,231,920 box-months (all device boxes; see section 6 of the baselines note); 06 with `D 2013 all`.
