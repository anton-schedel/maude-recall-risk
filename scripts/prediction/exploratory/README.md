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
  owner are one entry (`owners.py`: same registration number on the reports, or same owner and like names, both
  from before the list year; judged and researched pairs for the rest). A box is skipped when its entry is already
  on the list, and a recall is caught when a box of its entry is listed. The count per box is reported next to it.
- Two side models (a recall public in the last 36 months / none), trained each January on labels known that day.
- Both sides are re-ranked every month. Two lists are built from the same ranking and both are reported:
- the dynamic list (main design): per side, k x the delay-corrected number of devices recalled in the last 12
  months, as the mean of the last 6 list months (`89_size_rule.py`; k history 2.958, k no history 3.255 for the final
  years; log sections 29 and 52 to 55);
- the constant list (comparison): 2,000 slots, split between the sides by the recalls each side model expects
  (`bench.py`, `88_list_report.py`). No dynamic format catches more than a constant list of the same length (log
  section 54); the dynamic length is there so the list can follow a shift of the recall volume.
- Devices outside MAUDE get slots on either list (registered owner x product code pairs without a report, ranked by
  `86_outside_listing.py`; `91_mixed_list.py`; adopted 2026-12-09, log section 63). Every January the riskiest
  outside device replaces the listed device with the lowest probability as long as its own probability is higher:
  about 220 to 320 devices. It adds +0.61 (constant) / +0.86 (dynamic) points of all recalls; the reason is reach
  beyond MAUDE.
- Model S: LightGBM with 7 leaves, min_child_samples 300, 300 trees, mean of 3 seeds.
- The list is shown in one order, by probability.

## Scripts, in the order they run

| step | script | does | writes |
|---|---|---|---|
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
| report | 88_list_report.py | every reported number of the adopted list; `ceiling` adds the same-year upper bound | `bench/list_report.log` |
| analyses | reglist.py | FDA registration and listing: owner of a site, device types an owner lists | `bench/reglist_*.parquet`, `bench/key_owner.parquet` |
| | 89_size_rule.py | the length of the list from the recall volume; dynamic list against the constant 2,000 | `bench/size_rule.log`, `bench/size_rule_k*.csv` |
| | 90_list_checks.py | simple rules against S, calibration, where the list works (by device class, specialty, site size) | `bench/list_checks.log` |
| | 91_mixed_list.py | the list with devices outside MAUDE in it (number set by the probabilities), constant and dynamic, against the MAUDE-only lists | `bench/mixed_list.log` |
| | 94_entry_list.py | **the report of the adopted design**: the list per entry (owner x product code) with the outside slots, dynamic and constant; reachable share, sides, hit rates by list position, Class I, the rule R1, the count per box next to it, list size curve, where the list works | `bench/entry_list.log` |
| | 92_owner_entries.py | the adopted list entry (2026-12-14): one entry per owner x product code, second copies of a listed device give their slot to the next device; against the list by boxes, with the rule R1 built the same way | `bench/owner_entries.log` |
| | owners.py | owner of every box (registration number first, name last; listings of 2013 and 2026) and, per list year, which boxes are one list entry (same report registration number, or same owner and like names, both from before the list year) | `bench/box_owner.parquet`, `bench/box_entries_<year>.parquet`, `bench/box_entries_open_<year>.csv` |
| | 93_owner_pairs_llm.py | a model (Claude Opus 5.5) judges pairs under one owner with unlike names: one company on the list date or bought later, with controls | `bench/owner_pairs_llm.csv` |
| | 86_outside_listing.py | second list over registered devices outside MAUDE (owner and unit recall record, clearances, owner's MAUDE record) | `bench/outside_listing_<year>.parquet` |
| | 87_slivinskis_replica.py | the case-control design of Slivinskis et al. with plain MAUDE counts | printed |

Feature families (96 features with the counts): `extra` 16, `mfr` 15, `text` 8, `long` 7, `insp` 6, `company` 5,
`code` 11, `clear` 8, `rhist` 7, plus 13 count and history features from the panel. `text` and `mfr` exist only through
the judge run and an LLM; the list does not need them (EXPERIMENTS.md # 51).

## Adding an experiment

```python
from bench import Bench, PARAMS_S, S
B = Bench()
B.run("my_variant", params=PARAMS_S, extra=my_frame, keys=["firm_key", "product_code", "T"])
print(B.compare("my_variant", ref=S))          # development cohorts only; confirm=True opens 2019
```

Write the bar into `docs/prediction-baselines-2026-10.md` before the run, and add one line to `EXPERIMENTS.md` after it.

## Current numbers

Per entry (owner x product code, the headline), with the slots for devices outside MAUDE (`94_entry_list.py`):

| | 2017 | 2018 | 2019 |
|---|---|---|---|
| dynamic list (main design): recalls of the year on the list | 57.2% | 54.5% | 50.4% |
| of the reachable recalls (history / no history) | 76.0% (96.5 / 37.6) | 71.5% (93.6 / 25.7) | 64.2% (91.0 / 27.9) |
| first 100 / 250 / 500 entries recalled within 12 months | 69 / 52 / 41% | 79 / 55 / 40% | 72 / 50 / 37% |
| whole January list recalled within 12 months | 19.3% | 20.0% | 17.6% |
| constant list of 2,000: recalls of the year on the list | 56.1% | 55.0% | 51.5% |
| whole January list recalled within 12 months | 20.3% | 19.2% | 18.3% |
| Class I recalls on the list (dynamic) | 66.7% (2017 + 2018) | | 63.8% |

About half of the rise over the count per box is the definition of "caught" (+1.9 points), the other half the freed
slots (+1.85 on 2017 + 2018, +2.38 in 2019, intervals above 0). S is ahead of the rule R1 with one entry per pair by
+1.66 (dynamic) / +2.17 (constant) points on 2017 + 2018 and +4.24 / +3.31 in 2019, and catches 36.5% of the reachable
no-history recalls against 20.0% (2019: 33.9% against 9.0%). The first 100 are lower per entry than per box because
the list by boxes held second copies of the same device at its top.

Per box (site x product code, the second reading; model S, constant list of 2,000, MAUDE only, `88_list_report.py`):

| | 2017 | 2018 | 2019 |
|---|---|---|---|
| recalls of the year on the list | 51.9% | 50.5% | 45.9% |
| of the reachable recalls | 72.4% | 69.3% | 63.2% |
| first 100 of the list recalled within 12 months | 79% | 87% | 70% |
| first 500 | 44% | 43% | 39% |
| whole list | 20% | 20% | 17% |
| Class I recalls on the list | 64% (2017 + 2018) | | 64% |

Dynamic list per box (`89_size_rule.py`): with k tuned on 2017, 2,000 / 1,775 / 1,758 devices on average and 51.6 / 48.4 /
44.0% of all recalls; with the k of the final years (tuned on 2017-2019), 2,169 / 1,925 / 1,906 devices and 53.0 /
49.7 / 45.1%. A constant list of the same average length catches the same (within 1 point).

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
