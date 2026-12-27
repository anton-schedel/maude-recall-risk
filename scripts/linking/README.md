# Linking: deterministic report ↔ recall matching (identifier-first)

Decided with the supervisor (2026-09-02): before any semantic matching, measure how much of
the labeled recall universe is reachable through **deterministic device
identifiers**. Then add free-text similarity (report narrative vs
`reason_for_recall`) inside the identifier-defined candidate pools.

Scope: **all device types**, recall events initiated **2013+** (labels complete),
candidate reports received within **24 and 36 months** before initiation,
knowledge clock = `date_received`. Unit = recall EVENT (`res_event_number`).

## Identifier hierarchy (v6, 2026-09-14; version history below the table)

Ordered by specificity of identifiers that exist on BOTH sides in usable form.
Globally unique identifiers (GTIN, premarket number) stand alone; free-text TOKENS
(lot/serial/part, catalog/model, brand) are only accepted when the SAME REPORT also
matches the recalling firm (FEI or fuzzy name) — the "firm guard" — so a token
collision with another manufacturer's product inside the same category cannot count.

| Tier | What it identifies | Recall side | Report side | Rule |
|---|---|---|---|---|
| **T1 unit / product** | the exact product (or batch) | 14-digit GTINs parsed from `code_info`+`product_description`; lot/serial/part tokens from `code_info` | `udi` (GTIN-14 normalized), `lot` | exact GTIN-14 (T1_udi, no guard needed); OR token == report lot AND same code AND same firm (T1_token, firm-guarded) |
| **T2 product family** (v6; was T3) | same firm's product family | catalog/model tokens; brand words | `catalog`, `model`, `brand` | same code AND same firm AND (common prefix ≥5 chars covering ≥60% of the longer string [T2_catmodel]; OR non-generic brand in description [T2_brand]) |
| **T3 device line** (v6; was T2) | one firm's cleared device line | `k_numbers`, `pma_numbers` (recall's OWN fields; PMA supplement suffix stripped) | `pma_pmn_number` (suffix stripped) | exact; no code restriction (a clearance can span codes - audit: 18% of K-matched reports sit in a sibling code) |
| **T4 firm + category** | same firm, same category | `firm_fei_number` (100%); GS1 company prefix (first 9 GTIN digits); `recalling_firm` | `reg_no` = first segment of `report_number`; `udi[:9]`; `manufacturer_d_name` | same code AND (reg_no == FEI [T4_fei]; OR same GS1 prefix [T4_gs1]; OR firm-name score ≥ calibrated cutoff [T4_name]) |
| **T5 category** | industry segment | `product_code` | `device_report_product_code` | exact (audit: only 12% of category-only pairs share the manufacturer - T5 is a haystack, not an identity) |
| **T0 none** | — | — | — | no identifier shared in the window (structural noise floor) |

**v6 (2026-09-14): T2 and T3 swapped.** On ~98k judged pairs (two Morpheus models,
`docs/echo-attribution-2026-09-13.md` §12) the firm-guarded catalog/model + brand match identifies
the device better than the premarket number: device precision 98.7 vs 86.6%, same product 71 vs
50%, cross-firm 0 vs 3.1%, same problem 26 vs 16%. A K/PMA number clears a device *line* that
spans many catalog numbers and drifts over the device's life. Labels only (`rules.SUB2TIER`,
column names `T2_catmodel`/`T2_brand`/`T3_premarket`, `tier` columns of all tables remapped from
`subtier` by a one-off migration); no pool was recomputed. v6 coverage by best tier (36 m):
T1 22.7%, T2 28.0%, T3 11.3%, T4 13.7%, T5 18.6%, T0 5.6% (T1-T2 50.7%, T1-T4 75.8% unchanged).
Documents dated before 2026-09-14 use the old labels (T2 = premarket, T3 = catalog/model + brand).

**v5 (2026-09-06, after the LLM-judge evaluation, `docs/deterministic-eval-2026-09-06.md`):**
`gs1` moved from T3 to T4 (judge: 0% exact product - the GS1 prefix identifies the firm, not the
family). Firm-name matching (`rules.IdfFirmMatcher`) replaced `token_set_ratio ≥ 85`, which let
generic words carry a match (BAXTER HEALTHCARE ~ GE HEALTHCARE = 87). No stop-word list: every
token is weighted by its inverse document frequency over the 22k manufacturer names of the index,
tokens pair fuzzily (ratio ≥ 80, typo-tolerant), and the score is the shared idf mass relative to
the names' idf mass. Aggregation mode and cutoff are chosen from data (`CALIBRATE=1` on script 02:
FEI-anchored positive names + LLM-judged cross-firm pairs → `data/linking/name_cutoff_calibration.json`).

Unguarded token counts are kept as `*_raw` columns for transparency.

### Pair-level sanity audit (`03_tier_sanity_audit.py`, removed, see below; 2026-09-02, 30 events per sub-tier; v3 labels: T2 = premarket, T3 = catalog/model/brand/gs1, T1_lot = T1_token)
Manufacturer agreement of actually matched report↔recall pairs (fuzzy name ≥70 or exact FEI):
T4_fei 100%, T4_name 100% (by construction), T3_gs1 87%, T3_catmodel 87%, T3_brand 74%,
T1_udi 71%, T1_lot 73%, T2 73%, **T5_code 12%**. Inspection shows the "disagreements" in
T1/T2 are overwhelmingly *corporate-family* name variants (Covidien vs Nellcor Puritan
Bennett, Stryker vs Howmedica vs Mako, Olympus America vs Olympus Winter & Ibe, Philips
entities) rather than wrong products — the strict metric is a lower bound. T2 pairs sit in
a different product code 18% of the time (a clearance spans codes) — expected. The audit
motivated the v4 firm guard on token tiers and showed lot fields sometimes hold catalog
numbers (hence "T1_token", not "T1_lot").

### Why do 4,142 events with their own K-number have no K-matched report?
Recalls cite the ORIGINAL clearance (Baxter Novum IQ: 1970s/80s predicates), reports cite
the device's CURRENT clearance. K-numbers drift over a device's life; UDI does not. A
further 3,413 events carry no premarket number at all (mostly exempt devices; recall
`other_submission_description` is empty for them, so it does not explain the gap).

Each event gets its best tier + pool size per tier/sub-tier. All counts stored →
tier order can be revised post hoc; per-tier precision to be validated on anchors.

## Quirks that would silently break linking (found by anchor sanity checks)

1. **`recall.openfda.k_number` and `recall.openfda.fei_number` are CATEGORY-level
   enrichments** (every clearance / every facility in the product code: 849 K-numbers,
   149 FEIs on an FRN recall). Using them turns a line/firm match into a category match
   (first run showed 81% at T1-T2; corrected: 49%). Only the recall's own fields count.
2. **Catalog numbers match by common prefix, not exactly**: recall "35700ABB" vs report
   "35700BAX", "21-2111-0402-09" vs "21-2111-0402-51". Neither is a prefix of the other;
   they share a family prefix → common-prefix rule with a length ratio.
3. **Report `udi_di` is not always 14 digits** (Medtronic: 17-digit zero-padded strings;
   GTIN-12/13 elsewhere) → GTIN-14 normalization (right-align, zero-pad; `(01)` AI from
   `udi_public` preferred).
4. **PMA numbers carry supplement suffixes on reports** ("P120005S023", 1% of reports)
   but not on recalls → strip `S###`.
5. **`report_number` prefix = reporter's registration number** and equals the recall's
   `firm_fei_number` for most single-site firms (3/4 anchors, 40/40 reports each) — an
   exact firm key. Multi-site firms (Baxter: recall FEI 1417572, reports 1314492) need the
   fuzzy-name fallback, hence T4 has both.
6. Free-text tokenizer must split on "/" and drop tokens containing a 14-digit run,
   otherwise model+GTIN glue into one token ("MMT171000643169568419").
7. Multi-device reports are 0.2% → indexing `device[0]` only is acceptable.

## Scripts

Renumbered to a contiguous sequence on 2026-09-14 (all notes and this README use the new numbers;
the archived scripts keep their old numbers):

| old | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| new | 01 | 02 | archive | 03 | 04 | 05 | 06 | 07 | archive | 08 | 09 | archive | 10 | 11 | 12 |

- `01_build_report_index.py` — streaming pass over the frozen corpus → per-partition
  shards with the matching fields (udi, pma_pmn, reg_no, mfr, brand, model, catalog,
  lot), no narratives.
- `02_identifier_coverage.py` — assigns each 2013+ recall event its best tier and pool
  sizes (24/36m) → `data/linking/identifier_coverage_events.csv` + summary JSON (`SMOKE=N` first
  N shards; `WINDOWS=... OUT_SUFFIX=...` other windows; `CALIBRATE=1` firm-name cutoff sweep).
  Note: the CSV was migrated to v6 labels on 2026-09-14; `identifier_coverage_summary.json` on
  disk is still the v5 run (same counts, T2/T3 labels swapped) until 02 is re-run.
- `03_pool_members.py` — report-level pools as plain merges on the keys 02 resolves
  (`event_keys.json.gz`). `EVENTS=sample` (default): anchors + 60 per best tier incl. T5
  background → `semantic/pool_members.csv.gz` for 04-05. `EVENTS=all CAP=5000`: every event,
  T1-T4 → `data/linking/candidates/candidate_table.parquet` (19.6M rows, 10,550 events,
  5.5M distinct reports; ~15 min). Lot tokens are probed as a sorted series (22.7M serials)
  because a (code, lot, event) table would exceed 100M rows.
- `04_fetch_pool_narratives.py` — narratives for pooled reports + June graded pairs; `KEYS=<parquet/csv
  with mdr_report_key> OUT=<path>` for any other report set (used for the first-recall sets).
- `05_semantic_similarity.py` — MiniLM narrative-vs-reason similarity inside pools; tier-vs-similarity
  table, graded-pair precision curve, top-10 candidates (`docs/archive/semantic-in-pools-2026-09-03.md`).
  `SET=first_recall_all` scores a candidate-table set → `candidates/scores_<SET>.parquet`
  + `summary_<SET>.json`.
- `rules.py` — the shared definitions (tier map, normalisers, recall loader, `pair_subtiers()`,
  `IdfFirmMatcher`, `prior_recalls()`, `parse_recall_ids()`, `load_env()`). Imported by 03, 05, 06-12.
- `06_fetch_pool_index_rows.py` — identifier columns for pooled + graded reports; `KEYS=... OUT=...`
  for other sets.
- `07_filter_recall_on_graded.py` — RECALL of the filter: tier of the 94 June hand-graded
  pairs (24/24 true precursors in T1-T4, 10 of them only at T4).
- `08_llm_judge.py` / `09_judge_summary.py` — the LLM judge and its summaries. Stratified set
  (511 pairs, 60 per sub-tier) was judged by Claude Haiku via the `claude -p` CLI in 2026-09-06
  (`docs/deterministic-eval-2026-09-06.md`); all later sets run on TUM Morpheus (see below).
  (A `first_recall_t1` set, T1 pairs only, was abandoned at 576 Haiku pairs in 2026-09-08 and its
  files were deleted on 2026-09-14; `first_recall_all` supersedes it.)
- `13_gold_g1_sample.py` — gold standard G1 (methodology D5): 100 core_t1t3 pairs judged by both
  models, stratified by the two models' verdicts (old-recall attribution / both SAME / split SAME /
  Qwen RELATED vs Gemma UNRELATED / rest) x tier, random within cells, twin-expanded frame, weights
  N/n per cell. Writes the annotator booklet, answer workbook, codebook and the private key to
  `data/gold/g1/` (seed 20261014; drawn 2026-10-14 from 3.05 M of 4.75 M pairs). `--set g2`: 50 readable pairs.
  Since 2026-11-06 (supervisor) annotators answer in the booklet itself: one drop-down per question with only the judges'
  labels (Q3: the listed earlier recalls + NONE / UNCLEAR), a note field, and "Save", which downloads the booklet with
  the answers built in; that file is sent back. `--rebuild-booklet` redoes the draw, asserts it equals the key and
  rewrites only booklet, codebook and zip (G2 rebuilt this way; G1 keeps its first package with the Excel sheet).
- `15_gold_collect_answers.py` — reads the returned booklets (`--set g2 file1.html file2.html ...`), checks every answer
  against its drop-down options, writes `data/gold/<set>/<set>_human_answers.csv` (PRIVATE with the key).
- Removed on 2026-12-20: the folder `archive/` with four superseded one-off scripts. They belonged to earlier
  versions of the data and could no longer run. They stay in the git history as they ran
  (`git show 4e5a456:scripts/linking/archive/<name>`), their outputs stay in `data/linking/archive/`:
  `03_tier_sanity_audit.py` (v3 pair audit, `tier_sanity_audit.json` carries v3 labels),
  `09_ambiguity_and_window.py` (competitor recalls / lead time / window study of 2026-09-06,
  `ambiguity_window_summary.json`), `12_post_recall_reporting.py` (echo profile ±24 m,
  `post_recall_reporting.json`, superseded by 03 `DIRECTION=post`'s `echo_12m_after_vs_before`),
  `run_judge_loop.sh` (pause/resume loop for the `claude` CLI usage window, written for the judge script under
  its earlier name).
- Not produced by a numbered script (ad hoc, documented in the notes): `data/linking/echo/`,
  `data/linking/morpheus/`, `candidates/keys_first_recall_all.parquet`.
- Housekeeping 2026-09-14: smoke outputs, superseded subsets and run logs deleted; the
  feasibility-phase record (`FINDINGS.md`, May-Aug 2026) and the two first notes of September
  (identifier coverage v1, semantic-in-pools first pass) moved to `docs/archive/`. The June
  hand-graded pairs (`data/audit_labels/`) stay: 03/05/07 still read them.

## Evaluation results (2026-09-06) → v5 (labels of that date: T2 = premarket, T3 = catalog/model + brand)

Device precision per sub-tier (LLM judge, 511 pairs): udi 95%, token 94%, catmodel 94%, brand
97%, premarket 85%, gs1 63% (0% exact product → moved to T4), fei 73%, name 61% with a 10%
cross-firm leak under v4 (token_set_ratio on generic words) → 0% under v5, code 4%.
v5 coverage (36m): T1 22.7%, T1-T2 52.1%, T1-T4 75.8%, T0 5.6%; T4_name fires on 72% of events
(v4 69%), median name pool 69. Judge re-tiered under v5: T3 95% same device, T4 97% same firm,
1.9% cross-firm (v4 6.8%). 24/24 hand-verified precursors in T1-T4. Full write-up:
`docs/deterministic-eval-2026-09-06.md`.

**Bug fixed 2026-09-06:** `firm_matches` in the coverage CSV was capped at 200 characters
(2,604 events affected). Coverage counts were right, but 03/07/08 rebuild the report-level
firm guard from that column and silently lost name variants. Cap removed, chain re-run.

## Echo, report integrity and the LLM judge on Morpheus (2026-09-08 → 2026-09-14)

- Post-recall reporting echo (`12_post_recall_reporting.py`, removed, see above; 2026-09-08): device-level reports per month from -24 to
  +24 around initiation vs the category baseline (3,919 events): median 12 m after/before ratio 1.24
  (baseline 1.10); 31% of events more than double, 16% more than 5×; the median profile peaks in the
  initiation month. Output `data/linking/archive/post_recall_reporting.json`; same ratio now in
  `exposure_table_summary.json`.
- `10_report_integrity_index.py` / `11_report_integrity_analysis.py` — can pre-recall reports be
  used reliably? Per-report follow-up count, `date_changed`, remedial "Recall" flag,
  `removal_correction_number`, recall language in description vs manufacturer narrative; joined
  to the candidate table and to exact-key matched reports ±24m around initiation, plus echo
  attribution (earlier same-firm+code recalls). Results and adopted rules:
  `docs/report-integrity-2026-09-08.md`. Key: `date_changed` unusable (bulk re-touch), event
  description clean (overwrite ≤0.3%), flag = diagnostic not filter, echo attribution needs
  time AND reason match.
- **Echo attribution design (2026-09-13):** `docs/echo-attribution-2026-09-13.md`.
  Validation results in `data/linking/echo/` (hard attribution via correction numbers, MiniLM
  sample, LLM attribution on Morpheus) and Morpheus judge benchmarks in `data/linking/morpheus/`.
  Implementation as extensions of existing scripts:
  - **10** `--provider morpheus --model <id>` (TUM Morpheus, OpenAI-compatible, `MORPHEUS_API_KEY`
    in .env, thinking off; result files carry a model tag so two models run side by side) and
    `--set repeat_recalls` = E2: every (follow-up recall B, prior recall A) pair, judge decides
    SAME_PROBLEM / RELATED / DIFFERENT + expansion. Run 2026-09-13 with Qwen3.8 Flash Next and
    Gemma 4 31B (48,178 pairs, 7,500 events).
    Repaired 2026-12-20, no stored result affected: the mode had stopped on an assertion since the four-question
    prompt of the later sets was added, and a fresh draw followed the later 60-month default. The draw now uses the
    36 months of the run and a fixed order (newest earlier recall first, same day by event number); it gives the
    48,178 pairs of the stored sample again, with other pair ids only among earlier recalls of the same day.
  - **11** `--set repeat_recalls`: per-event repeat share by class and model, model agreement,
    MiniLM reason-sim cross-check -> `candidates/repeat_recalls_summary.json`.
  - `rules.prior_recalls()` (shared prior-recall table), `rules.load_env()`.
  - **03 `EVENTS=all DIRECTION=post`** = E0 exposure table (built 2026-09-13,
    `candidates/exposure_table.parquet` + `exposure_table_summary.json`): the identifier-matched
    reports received FROM initiation until max(termination, +36 m), same rules/cap as the
    candidate table; columns `days_after_recall`, `before_termination`. 24.6 M rows, 6.5 M
    reports, 11,056 events; 73% of candidate pairs have a report with ≥1 known earlier recall.
  - **10 v2 + 11 section F (`ONLY=links`)** = E1 (built 2026-09-13): `rules.parse_recall_ids`
    parses Z numbers (incl. joined/2-digit-year forms), `RES n` event numbers and firm 806
    numbers (`registration-date-seq-C/R`, five date formats); 10 adds `text_recall_ids` (ids in
    any text block) and keeps 120 chars of the correction number; 11 resolves them to recall
    events (806 via registration = recall FEI and initiation within ±45 days, tolerance from
    data) -> `data/linking/report_recall_links.parquet`: 1.90 M links, 1.87 M reports, 2,128
    events; relation `echo` (recall initiated on/before receipt) vs `precursor_label` (after
    receipt = the firm's own retrospective attribution, 85 k reports / 754 events, evaluation
    label only). Crossed with the candidate table: 11,864 pairs labelled for their own recall
    (637 events), 589 k pairs (4.5%) hard-attributed to an earlier recall.
  - **08 `--set first_recall_all`** = E3 (built and started 2026-09-13): all 1,284,965 T1-T4 pairs
    of the 3,701 first-recall events (most specific tier per pair), each rendered at run time with
    the report's identifiers, narrative and the list of recalls of its device already initiated at
    receipt (exposure table + id links; 29% of pairs have one). Judge answers device_match,
    problem_match, known_recall (id / NONE / UNCLEAR) and recall_response (YES / NO / UNCLEAR).
    Both models, 12 workers × 8 pairs per call, ~8k pairs/h each → ~7 days; per-event round-robin
    order so partial results cover every event. `--limit N` = smoke test. Results
    `candidates/judge_results_first_recall_all__<model>.jsonl`, log `judge_first_recall_all_multi.log`.
    06 with KEYS=keys_first_recall_all.parquet produced `index_rows_first_recall_all.csv.gz`.
    `--model a,b` runs several Morpheus models in ONE process (texts loaded once, lazy batches,
    per-model result files); long runs are launched detached (`nohup ... &`) because Claude Code's
    low-memory policy kills its own background tasks. **Overnight 2026-09-13/14: ~98k pairs per
    model (26 per event), stopped as planned; results in `docs/echo-attribution-2026-09-13.md` §12.**
    09 `--set first_recall_all` (+ `EXPORT_DISAGREEMENTS=100`) -> `first_recall_all_summary.json`
    and the hand-grading file `hand_grade_first_recall_all.csv` (150 pairs).

- **03 `EVENTS=all DIRECTION=report`** (2026-09-14): REPORT-side coverage, echo-aware. For every one
  of the 22.7 M reports: exposure (a recall of the device initiated in the 36 months BEFORE receipt,
  graded by the tier of that match; `hard_echo` if the report names it), the most specific tier to
  any recall initiated 0-36 months AFTER receipt (uncapped), number of such recalls, shortest lead,
  category-only flag, censoring flag, and the class exposed_hard_echo / exposed_product /
  exposed_firm / clean_linked / category_only / none -> `candidates/report_coverage.parquet` +
  `report_coverage_summary.json` (~20 min; `SUMMARY_ONLY=1` recomputes classes + summary from the parquet).
  Exposure numbers (complete follow-up, 14.7 M reports): exposed 68% (hard echo 10, product/family/line
  prior 34, firm-only prior 24), clean linked T1-T4 13.5%, category only 11.5%, none 6.8%; naive
  any-link 67%. Exposed is NOT echo: it is a device fact; the text decides per report (next entries).
- **03 `EVENTS=all DIRECTION=report PAIRS_SAMPLE=50000`** (2026-09-14): the individual (report, recall)
  identifier matches in both directions (recalls of the device initiated 36 m before receipt = known
  recalls; 36 m after = links the pipeline looks for) for a stratified sample of 50k reports per receipt
  year (stable hash of the key) plus the hard-labelled validation reports (30k reports that name an
  earlier recall, all manufacturer precursor labels outside the dominant Medtronic event + 6k of it)
  -> `candidates/report_pairs_sample.parquet` (7.6 M pairs) + `report_sample_keys.parquet` (748k
  reports; `in_pop`, `val`). ~20 min. Then 04 `KEYS=... OUT=candidates/narratives_report_sample.csv.gz`.
- **05 `SET=report_sample`** — text attribution, echo or recall ahead (function `report_attribution`):
  MiniLM cosine of the narrative to every matched recall's reason on both sides; rule = similarity
  floor + margin between the sides, chosen on the labelled reports (grid in the summary; `RULE=f,m`
  overrides); exposed reports the rule cannot decide stay `undecided`. Classes per report: echo /
  T1..T4 (forward tier) / undecided / none. -> `candidates/report_pairs_sample_scored.parquet`,
  `report_attribution_sample.parquet`, `report_attribution_sample_summary.json` (rule, validation,
  per-year class shares). Result 2026-09-14 (complete follow-up): echo 25.5% (named 10 + text 15.5),
  T1-T4 recall ahead 30.7% (T1 2.6 / T2 7.2 / T3 7.7 / T4 13.2), cannot tell yet 25.8%, none 18.0%;
  rule floor 0.25 / margin 0.05 decides 81% of the labelled both-sided reports at 80% accuracy per
  side, right recall only 37% (echo side). Exposed reports without a recall ahead need the earlier
  recall to beat the background top decile (0.575), so 90% of them stay undecided. `CLASSIFY_ONLY=1`
  re-runs the rule on the scored pairs without re-embedding. The same sample is the input for the LLM
  version of the decision (08, planned: ~5k exposed reports per year, one night on both backends).
  v7 rerun 2026-09-21 (9.4 M pairs): the grid now picks floor 0.35 / margin 0 (decides 97% of the
  labelled both-sided reports, balanced accuracy 0.80, right recall 18% on the echo side), i.e. the
  rule degenerates to "decide everything"; confirms that MiniLM attribution is a baseline, not a
  decision. Narrative embeddings are cached (`report_sample_emb.npy` + `_keys.parquet`, 1.1 GB,
  reused only when the key list matches); pair dot products run in 1 M chunks (the one-shot gather
  needed 2 x 14 GB and was killed on the 16 GB laptop).
- `12_report_coverage_plot.py` — the two-panel figure `docs/figures/report_coverage_by_year.png`,
  IDENTIFIER-ONLY (2026-09-16): from `report_attribution_sample.parquet` (identifier columns only)
  one class per report: echo named (removed) / recall ahead clean T1..T4 (no earlier recall) /
  contested (recall ahead + earlier recall, reader must rule out echo) / no recall ahead; censored
  years hatched; clean T1..T1-T4, contested and echo shares below. Complete follow-up, v7
  (2026-09-21, 60-month look-back): echo named 10.5, clean T1-T4 10.0 (1.3 / 2.7 / 2.8 / 3.2),
  contested 47.4, no recall ahead 32.2% (v6, 36-month look-back: 10.5 / 13.4 / 43.6 / 32.5). The
  MiniLM classes of 05 are no longer drawn (documented in the note §5). Write-up:
  `docs/report-coverage-2026-09-14.md`.

## The run: `--set core_t1t3` on the chair server (started 2026-09-23, supervisor: "start with tier 1-3")

Methodology for the full run (unit, index recall, ensemble/adjudication, labels, calibration,
phases, prerequisites): `docs/methodology-fullrun-2026-09-21.md`. Read it before starting the run.
All sources of the thesis, grouped by topic with our notes and a verification status per entry:
`docs/references/references.bib` (conventions in `docs/references/README.md`; keep it the single bibliography).

**Set `core_t1t3`** = all T1-T3 pairs of all recall events in the (capped) candidate table, most specific
tier per pair, the four E3 questions. Frozen v1.0 rules (2026-09-23): reports that NAME an earlier
recall are excluded (decided by the manufacturer; they become the reader's echo test set); known-recall
list = every earlier recall of the device within the 60-month look-back, newest first, uncapped (entries
beyond 15 shortened to id/date/product); narrative in full (safety limit 6,000 chars); recall reason up
to 2,500 chars; identical prompts (same recall, narrative text, brand/model/catalog/code, known list)
judged once (`judge_dups_core_t1t3.parquet` maps twins to their representative; 09 expands them);
compact answer format (positional arrays, 33 instead of 104 completion tokens per pair, verdict
agreement with the verbose format at the level of the two models' mutual agreement, measured 2026-09-23);
24 workers x 4 pairs (best setting of the 48-h bench). The prompt hash (instruction + rendering rules) is
printed at start and stored in the state file; any change to it starts a new prompt version.
T4 (incl. the v7 cross-code sub-tier `xcatmodel`) is its own set `core_t4` (below).

**Set `core_t4`** (built 2026-10-22; author: full run, cut to a sample if T4 shows no signal) = every pair whose most
specific tier is T4 (subtiers name 4.87 M / fei 2.08 M / gs1 1.12 M / xcatmodel 0.17 M before exclusions), so no pair of
`core_t1t3` again (2.57 M T4 pairs are also reached by T1-T3 and stay there). Same prompt v1.0 and rules (named-echo
reports excluded: 372,998 pairs; twin dedup), pair ids `b...`: **7,871,688 pairs over 9,458 events, 3,722,701 reports**
(75.8% with >= 1 known recall). The run order (shuffle + round-robin over events) makes any stopping point a per-event
random sample, so an early stop is analysed with PPI. Build as above with `--set core_t4` (dry run ~6 min, 04 ~11 min,
06 ~9 min on the laptop). Server: ONE process for both models (halves the RAM; Gemma sets the pace anyway):
`SET=core_t4 MEM=40G bash scripts/linking/run_core_server.sh` in tmux `judge_t4`, log `judge_core_t4_server.log`.

Build (laptop, ~15 min, peak RSS measured with `/usr/bin/time -l`):
```bash
.venv/bin/python scripts/linking/08_llm_judge.py --set core_t1t3 --provider morpheus --dry-run   # sample + keys_core_t1t3.parquet
KEYS=data/linking/candidates/keys_core_t1t3.parquet OUT=data/linking/candidates/narratives_core_t1t3.csv.gz .venv/bin/python scripts/linking/04_fetch_pool_narratives.py
KEYS=data/linking/candidates/keys_core_t1t3.parquet OUT=data/linking/candidates/index_rows_core_t1t3.csv.gz .venv/bin/python scripts/linking/06_fetch_pool_index_rows.py
```
Server (the chair server, reached by ssh over the university VPN; everything under `~/thesis`,
no sudo, reservation "CPU only"): copy the bundle below (set name `core_t1t3`), then
`scripts/linking/run_core_server.sh` = nice 19 + systemd user-scope memory cap + auto-resume loop
(08 exits 75 on a Morpheus pause, the wrapper waits 10 min and restarts from the result files).
`SMOKE=400 bash scripts/linking/run_core_server.sh` judges 400 pairs and prints the peak RSS before the
real start (`tmux new -s judge` then `bash scripts/linking/run_core_server.sh`). Smoke 2026-09-23: texts
loaded in ~6 min (2,606,352 narratives; 47,928 pairs skipped, narrative < 20 chars), twin map 4,747,604 ->
4,340,019 distinct prompts (8.6%), 400 pairs judged by both models, exit 0, peak RSS 16.7 GB (the key
hashing of the twin map; cached afterwards) -> the run uses `MEM=24G`. Prompt hash v1.0 = `77bec19babb6`.
Started 2026-09-23 19:16 CEST in tmux session `judge`. **Split 2026-10-10 12:19 CEST into one process per model** (tmux `judge_qwen`, `judge_gemma`; logs `judge_core_t1t3_server_qwen.log` / `_gemma.log`; `LOGTAG` env in the wrapper): from 2026-10-01 the Gemma backend on Morpheus answered in 20-44 s per call (Qwen 0.25 s) and, in the lockstep run, held Qwen to Gemma's pace while its timeouts caused 118 pauses in 5 days (6-10 h downtime per day). Each process resumes from its own result file (Qwen at 2,512,592 / Gemma at 2,505,814 verdicts), same prompt hash; the strict rule needs both verdicts per pair, not at the same time. Run log 2026-09-27: attempt 1
ran at 7,218 pairs/h/model until a Morpheus outage on 2026-09-25 20:38 UTC (34 consecutive failures -> pause,
wrapper resumed after 10 min); attempt 2 then ran at only 3,233/h: a client bug, not Morpheus. The per-batch
filter `b.pair_id.isin(done[m])` converted the 370k-entry done set on every batch (48 batches per chunk), ~60 s
of single-threaded CPU between chunks during which no call was in flight (measured: in-flight 24 -> 0 -> 24,
one thread at 100%). Fixed by one boolean mask per model computed once (`TODO_MASK`); prompt hash unchanged;
run restarted 2026-09-27 12:13 UTC from 497,854 / 498,054 verdicts. First-look analysis of the 187k-pair
snapshot of 2026-09-24 in `docs/methodology-fullrun-2026-09-21.md` D11. Copy the result files
back regularly: `rsync -av <user>@<chair-server>:thesis/data/linking/candidates/judge_results_core_t1t3__* data/linking/candidates/`.

### Final results core_t1t3 (2026-10-22)

**Done** 2026-10-22 07:26 UTC (Gemma 4,339,855 / 4,340,019 prompts; Qwen 4,339,941). Coverage summary (17, twin expansion, 4,747,328 pairs judged by both):
recalls warned strict 48.6% of 8,600 (Class I 75.2%, II 46.6%, III 16.6%), lenient 56.8%; conservative variant (last
report version before initiation) 42.7%; confirmed pairs 5.4% (T1 / T2 / T3 8.7 / 6.2 / 3.8%); lead median 9.5 months
(p75 18.7); earliest warning per recall median 14.1 months, >= 6 m 67.8%, >= 12 m 54.5%; reports with a confirmed
warning 229,948 of 2,606,261 (8.8%); recalls warned by both 4,177, Qwen only 472, Gemma only 272, neither 3,552.
These are raw LLM-label numbers: the gold sets G1 / G2 (13_gold_g1_sample.py; Sonnet reference in
`docs/g1-sonnet-reference.md`) measure the judges' errors and correct them (stratified PPI).

### Claude Opus 5.5 as a third reader on core_t1t3 (2026-11-22, `16_opus_adjudicate.py`)

Supervisor: run a stronger model where the two judges are not sure. Same instruction (prompt hash 77bec19babb6) and pair text
(rendering reproduces the 100 G1 booklet pairs exactly), one pair per request, effort high, Message Batches API.
Only the problem question counts ("same" = SAME_PROBLEM); pairs where a judge names an earlier recall are left out.
Results in `data/linking/opus/`; cost $1.66 (G1, standard price) + $49.37 + $12.56 (batches). Opus is a third LLM
reading, not ground truth: the human gold labels decide which reader is right.

- **G1 (100 pairs, `data/gold/g1/g1_opus55.jsonl`):** both judges same 29 -> Opus same 18 (Sonnet 5.5: 18); one judge
  same 19 -> 0 (Sonnet 1); neither 52 -> 1 (Sonnet 0). Opus and Sonnet agree on same / not in 96%.
- **Random pairs (set C):** both judges same: Opus same 56.6% +- 3.1 of 1,000 (T1 67%, T2 54%, T3 50%; the rest almost all
  RELATED_PROBLEM); exactly one judge same: 7.9% +- 1.7 of 1,000 (Qwen alone 6.0%, Gemma alone 13.1%); neither: 0 of 500.
- **Tie-break (set A):** all 2,102 one-judge-same pairs of the 707 recalls without a confirmed warning: Opus same 80
  pairs; 60 recalls gain a first warning (Class I 7 of 50, Class II 53 of 639). Strict 48.6% -> 49.3% of 8,600 recalls.
- **Confirmation (sets B, B2):** 1,000 random recalls with a confirmed warning, up to 3 confirmed pairs each, then up to
  20 further pairs for those without an Opus-confirmed one: 835 keep at least one warning (83.5%), 151 keep none with
  all their pairs read, 14 undecided (more than 23 pairs). Class I 108 of 139 after the first three pairs.
- **Reading:** disagreement between the judges almost never hides a warning (tie-break +0.7 pp), but the stronger reader
  is stricter than the judges where they agree. With Opus as the arbiter, recalls with a warning are about 41-42% of
  8,600 instead of 48.6% (0.835-0.849 x 4,177 + 60; sampling error about +- 1 pp). Nearly all rejected pairs are
  RELATED_PROBLEM, i.e. the open Q2 definition (same symptom vs same cause), not a different device or topic.
- **Rule (author, 2026-11-22):** the two judges stay the basis; Opus decides only where exactly one judge says same.
  Confirmed warning = both judges same, or one judge same and Opus same (no earlier recall named). Under this rule the
  recall share is complete for T1-T3: 4,237 of 8,600 = 49.3%. The confirmation sets (B, B2, and B3 = 925 one-judge-same
  pairs of the set-B recalls without an Opus-confirmed pair: Opus same 5, $6.71) are a robustness check, not the headline.
- Still unread under this rule: 97,829 one-judge-same prompts on 2,367 recalls that already have a warning (about $715
  at $0.0073 per pair). They cannot change the recall share; 3,944 of them (1,047 recalls, 556 pairs on Class I) are dated
  before the recall's earliest confirmed warning and can move the lead times.
- **Queue of all remaining one-judge-same pairs** (`queue`, `next_batch`, `cli`; priority 1 = dated before the recall's
  earliest confirmed warning, 2 = Class I recalls, 3 = rest). Batch q1 (8,900 pairs, $62.31): all 3,944 priority-1 pairs,
  Opus same 147 (3.7%); 4,956 Class I pairs, Opus same 474 (9.6%). The rest runs through the `claude` CLI on the author's
  subscription from the end of the queue (`opus_t1t3_cli.jsonl`, started 2026-11-22; about 39 pairs a minute).
  Batch q2 (2026-12-26, 7,000 pairs from the front of the queue, all priority 2 = Class I, $49.97): Opus same 666
  (9.5%), one answer unparsed. State 2026-12-27: CLI 70,453 answers (4,336 Opus same), 11,476 of the 97,829 queued
  pairs left (all Class I); paused, restarted only when the subscription allowance allows. One block: `.venv/bin/python scripts/linking/16_opus_adjudicate.py cli 5000 4` (5,000
  pairs, 4 workers, resumable; the last output line reports asked / failures). Stop: end the `16_opus_adjudicate.py cli`
  process and check that no `claude -p` process is left.
- **Recall-level numbers with the tie-break, all lead-time pairs read** (13,262 of 101,830 one-judge-same prompts read,
  811 Opus same): recalls with a warning 4,177 -> 4,237 (49.3%); earliest warning per recall, median 14.1 -> 14.3 months
  (117 recalls move earlier, median 1.5 months); >= 6 months 67.8 -> 67.9%, >= 12 months 54.5 -> 54.6%. These no longer
  change with the remaining pairs; only pair and report counts do (258,183 -> 259,026 pairs so far).
- Not run yet: Opus on core_t4. Decided (author, 2026-12-27): start it after the T1-T3 queue is finished. Counted on
  2026-12-27 with the same rule (exactly one judge same, no earlier recall named): 102,451 prompts (120,410 pairs with
  twins); 3,581 of them sit on at least one of 1,164 recalls without a confirmed T4 pair and go first (about $26 at
  the T1-T3 batch price), the other 98,870 only move lead times and counts (about $730, or about 30 hours on the
  subscription). Needs a set option in `16_opus_adjudicate.py`, which reads only the T1-T3 files. API spent so far
  $182.58.

**core_t4** started 2026-10-22 19:58 UTC (tmux `judge_t4`), paused 2026-10-25 for GPU work and restarted the same day
15:52 UTC; about 7,900 pairs/h, ETA early December.
  Status 2026-12-03: 81.7% of 7,207,821 pairs judged by both models (about 6,860 pairs/h per model after the Morpheus
  outage of November 24-26), ETA about December 11.
  Status 2026-12-09 11:00 UTC: 94.0% (6,774,367 pairs judged by both models), 6,866 pairs/h per model, 269 failed calls,
  ETA about 63 hours (night of December 11 to 12).
  **Done** 2026-12-12 21:10 UTC (Qwen 7,207,746 / Gemma 7,207,369 of 7,207,821 prompts, 131 failed calls). Summary
  (`17_core_coverage_summary.py core_t4`, twin expansion, 7,820,220 pairs judged by both): confirmed pairs 2.0% (T1-T3
  5.4%; by sub-tier xcatmodel 4.8, gs1 2.5, fei 2.0, name 1.8%); both judges same product on 8.1% of pairs; recalls
  warned strict 36.0% of 9,453 (Class I 62.6%, II 34.3%, III 8.8%), lenient 48.4%; earliest warning per recall median
  23.2 months. On the confirmed pairs the more cautious judge calls the device same product 26%, same family 64%, other 10%.
  T1-T3 and T4 together (`17_core_coverage_summary.py combine`): 10,588 recalls in either set, warned 5,313 (50.2%;
  T1-T3 alone 4,177); 1,136 recalls get their first warning only through T4 (Class I 61), of these the best confirmed
  pair is same product for 459, same family for 590, other for 87; 1,988 recalls have T4 pairs only. Class I warned
  69.6 -> 77.0% of 823. Earliest warning, median 14.1 -> 19.7 months (1,240 recalls move earlier). Raw LLM labels, no
  Opus tie-break on T4 yet.

- `18_gold_agreement.py` (2026-12-14): the human annotators, Opus 5.5 and the two judges compared reader by reader on a
  gold set, at three levels of strictness (same label; same side of a cut; at most one step apart on an ordered scale),
  with kappa, and the problem question by judge verdict -> `data/gold/<set>/<set>_agreement.txt`, `.csv`, `.png`.
  Opus on G2: `SET=g2 MODEL=claude-opus-5-5 PROVIDER=api` on 14.
- `17_core_coverage_summary.py` (2026-10-21; argument `core_t1t3` | `core_t4` | `combine` since 2026-12-14): coverage summary of a core run with twin expansion (pair shares,
  recalls with >= 1 confirmed warning by class, lead times, report-level split) -> `data/linking/candidates/core_t1t3_coverage_summary.json`.
