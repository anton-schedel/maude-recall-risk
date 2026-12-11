#!/usr/bin/env python3
"""Report-side view of the identifier layer, per year of receipt: what can potentially be linked?

IDENTIFIER-ONLY, one class per report, no text model involved (the MiniLM attribution of 05 SET=report_sample stays
documented in docs/report-coverage-2026-09-14.md §5 as a stage-1 experiment; the LLM reader turns the contested bar
into verdicts later, on the same sample):
  echo_named      the report names an earlier recall of its device (correction number or text): recall-driven
                  reporting, removed from the early-warning population
  clean_T1..T4    shares an identifier with a recall of the device initiated 0-36 months AFTER receipt and has NO
                  recall of the device in the 60 months before (v7): the early-warning candidates, by most specific tier
  contested       a recall ahead (T1-T4) AND an earlier recall of the device (not named): potentially linkable, but
                  the reader has to rule out echo first
  no_forward      no firm-level identifier link to any recall in the next 36 months (earlier recall only, category
                  only, or nothing): nothing to link to, whatever the past
Shares come from the stratified report sample (50k per receipt year, 03 PAIRS_SAMPLE) scaled to the year totals of
the full coverage run (03 DIRECTION=report). Two panels, one x-axis (years):
  top     reports per year (millions), stacked by class; censored years (36-month follow-up incomplete at the
          2026-08-31 freeze) hatched
  bottom  share of the year's reports: clean T1, T1-T2, T1-T3, T1-T4 (blue), contested (steel), echo named (orange)

Output: docs/figures/report_coverage_by_year.png (+ .svg); the numbers as a table in the console.

Second figure (2026-09-23, author: "only earlier, earlier and forward, only forward, nothing"): the recall context of
every report: named echo taken out first (decided by the correction number), then four classes from the two windows, no tiers:
  echo, named              the report carries the correction number of an earlier recall (or names it): removed
  only earlier recall      a recall of the device in the 60 months before receipt, none in the 36 months after
  earlier and ahead        both: the reader has to rule out echo before the report can count as a warning
  only recall ahead        a recall in the 36 months after and none before: clean early-warning candidates
  nothing                  no recall of the device in either window
Output: docs/figures/report_recall_context_by_year.png (+ .svg), 100%-stacked columns per year plus a weighted
"2013 to Aug 2023" pooled column (every report with complete follow-up); years with >50% censored reports hatched.

Third figure (2026-09-30): the same context RESOLVED by the reader (08 --set core_t1t3): the two candidate classes are
split into confirmed warning / repeat problem / echo by text / unrelated from the strict verdicts of both models, per
year and class, using the reports whose pairs are all judged; T4-only candidates shown separately (judged later).
Re-run at the end of the run for the final version. Output: docs/figures/report_recall_context_resolved_by_year.png.
Run: .venv/bin/python scripts/linking/12_report_coverage_plot.py
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rules import LINK, ROOT  # noqa: E402

CAND = LINK / "candidates"
R = pd.read_parquet(CAND / "report_attribution_sample.parquet", columns=["mdr_report_key", "year", "in_pop", "censored", "exposed", "fwd_any", "tier_forward", "hard_echo", "n_prior", "n_forward"])
R = R[R.in_pop].copy()
tot = {int(y): b["reports"] for y, b in json.load(open(CAND / "report_coverage_summary.json"))["by_year"].items()}
hard = R.hard_echo.fillna(False).to_numpy()
fwd_tier = ("clean_" + R.tier_forward.fillna("none")).to_numpy()
R["cls"] = np.select([hard, ~R.exposed.to_numpy() & R.fwd_any.to_numpy(), R.exposed.to_numpy() & R.fwd_any.to_numpy()],
                     ["echo_named", fwd_tier, "contested"], default="no_forward")
segs = ["echo_named", "clean_T1", "clean_T2", "clean_T3", "clean_T4", "contested", "no_forward"]
Y = pd.DataFrame({int(y): {"reports": tot.get(int(y)), "censored_pct": 100 * g.censored.fillna(True).mean(),
                           **{c: 100 * (g.cls == c).mean() for c in segs}} for y, g in R.groupby("year")}).T.sort_index()
Y = Y[(Y.index >= 2013) & (Y.index <= 2026)].astype(float)
years = Y.index.to_numpy()
labels = {"echo_named": "echo: the report names an earlier recall of its device (removed)",
          "clean_T1": "recall ahead, T1 exact product, no earlier recall", "clean_T2": "recall ahead, T2 product family, no earlier recall",
          "clean_T3": "recall ahead, T3 device line, no earlier recall", "clean_T4": "recall ahead, T4 firm + category, no earlier recall",
          "contested": "recall ahead (T1-T4) but also an earlier recall of the device: reader must rule out echo",
          "no_forward": "no recall of the device in the next 36 months"}
# orange = removed; blue ordinal ramp = clean candidates by tier (validated ramp); steel = contested candidates; gray = nothing ahead
col = {"echo_named": "#9a3412", "clean_T1": "#104281", "clean_T2": "#256abf", "clean_T3": "#5598e7", "clean_T4": "#86b6ef",
       "contested": "#a9b4c2", "no_forward": "#e1e0d9"}
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
censored = Y.censored_pct.to_numpy() > 0
first_c = years[censored].min() if censored.any() else None

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 9), sharex=True, gridspec_kw={"height_ratios": [1.4, 1], "hspace": 0.12}, facecolor=SURF)
for ax in (ax1, ax2):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

# ---- top: stacked columns, absolute counts (sample shares x year totals)
bottom = np.zeros(len(years))
for t in segs:
    v = (Y[t] / 100 * Y.reports).to_numpy() / 1e6
    bars = ax1.bar(years, v, bottom=bottom, width=0.72, color=col[t], edgecolor=SURF, linewidth=1.2, label=labels[t])
    for b, c in zip(bars, censored):
        if c:
            b.set_hatch("///")
            b.set_edgecolor("#ffffff")
    bottom += v
for x, t in zip(years, bottom):
    ax1.text(x, t + 0.04, f"{t:.1f}M", ha="center", va="bottom", fontsize=8.5, color=INK2)
ax1.set_ylabel("reports received (millions)")
fig.suptitle("MAUDE reports per year: which ones can the identifier layer link to a recall in the next 36 months, and which are recall echo",
             x=0.02, ha="left", fontsize=11.5, color=INK, y=0.995)
ax1.legend(ncol=2, frameon=False, fontsize=8.3, loc="lower left", bbox_to_anchor=(0, 1.01), handlelength=1.2, columnspacing=1.4)
ax1.set_ylim(0, bottom.max() * 1.08)

# ---- bottom: share lines
cum = {"T1": Y.clean_T1, "T1-T2": Y.clean_T1 + Y.clean_T2, "T1-T3": Y.clean_T1 + Y.clean_T2 + Y.clean_T3,
       "T1-T4": Y.clean_T1 + Y.clean_T2 + Y.clean_T3 + Y.clean_T4}
lcol = {"T1": col["clean_T1"], "T1-T2": col["clean_T2"], "T1-T3": col["clean_T3"], "T1-T4": "#2a78d6"}
LABELS = []
x_anchor = (first_c - 1) if first_c is not None else years[-1]


def draw(v, color, name, lw=2, marker="o"):
    if first_c is not None:
        full = years <= first_c
        ax2.plot(years[full], v[full], color=color, linewidth=lw, marker=marker, markersize=4.5, markerfacecolor=SURF, markeredgewidth=1.6)
        ax2.plot(years[years >= first_c], v[years >= first_c], color=color, linewidth=lw, linestyle=(0, (3, 2)), marker=marker, markersize=4.5, markerfacecolor=SURF, markeredgewidth=1.6)
    else:
        ax2.plot(years, v, color=color, linewidth=lw, marker=marker, markersize=4.5, markerfacecolor=SURF, markeredgewidth=1.6)
    LABELS.append((float(v[years == x_anchor][0]), f"{name}  {float(v[years == x_anchor][0]):.0f}%", color))


def place_labels(min_gap=5.0):
    """direct labels at the last complete year, pushed apart vertically so they never overlap"""
    L = sorted(LABELS, key=lambda t: t[0])
    ys = [t[0] for t in L]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    over = ys[-1] - 100
    if over > 0:
        ys = [y - over for y in ys]
    for (y0, txt, c), y in zip(L, ys):
        ax2.annotate(txt, xy=(x_anchor, y0), xytext=(years[-1] + 0.6, y), fontsize=8.8, color=INK2, va="center",
                     arrowprops=dict(arrowstyle="-", color=c, lw=0.8, alpha=0.6, shrinkA=0, shrinkB=2))


draw(Y.echo_named.to_numpy(), col["echo_named"], "echo, named", lw=1.6)
draw(Y.contested.to_numpy(), "#6f7d8f", "contested (recall ahead + earlier recall)", lw=1.4, marker="")
for name, series in cum.items():
    draw(series.to_numpy(), lcol[name], f"clean {name}")
ax2.set_ylabel("share of the year's reports (%)")
ax2.set_ylim(0, 100)
ax2.set_xticks(years)
place_labels()
ax2.set_xlim(years[0] - 0.9, years[-1] + 4.6)
if first_c is not None:
    for ax in (ax1, ax2):
        ax.axvspan(first_c - 0.5, years[-1] + 0.5, color=GRID, alpha=0.35, lw=0)
    ax2.text(first_c - 0.4, 96, "36-month follow-up incomplete\nat the 2026-08-31 freeze", fontsize=8.5, color=INK2, va="top")
fig.text(0.01, 0.005, f"Unit: MAUDE report, year of FDA receipt; n = {sum(tot.values()):,} reports 2013-2026; class shares from a stratified sample of {len(R):,} reports "
         f"(50,000 per year) scaled to the year totals. Identifiers only, no text model. Recall ahead = shares an identifier with a recall of the device initiated 0-36 months after receipt "
         f"(T1 GTIN/lot, T2 catalog/model/brand, T3 K/PMA, T4 FEI/GS1/firm name; T2/T4 matches are firm-guarded). Earlier recall = a recall of the device initiated in the 60 months before "
         f"receipt. Echo named = the report carries that recall's correction number or names it in the text. Whether a clean or contested candidate describes the recall's problem is the "
         f"reader's verdict (judged pairs: same problem at T1 44%, T2 26%, T3 16%, T4 8%). Recall of the identifier layer on manufacturer-labelled precursor pairs: 91% (v7; 68% v6), see deterministic-eval note.",
         fontsize=7.5, color=MUTED, wrap=True)
out = ROOT / "docs" / "figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "report_coverage_by_year.png", dpi=180, bbox_inches="tight", facecolor=SURF)
fig.savefig(out / "report_coverage_by_year.svg", bbox_inches="tight", facecolor=SURF)
print(Y[["reports", "censored_pct"] + segs].round(1).to_string())
full = R[R.censored == False]  # noqa: E712
npop = R.year.value_counts()
w = full.year.map(lambda y: tot[int(y)] / npop[y])
print("complete follow-up, weighted:", {c: round(100 * float(w[full.cls == c].sum() / w.sum()), 1) for c in segs})
print("->", out / "report_coverage_by_year.png")

# ---- second figure: recall context of every report (named echo first, then two windows, four classes)
# Named echo (the report carries the earlier recall's correction number or names it) is already decided without any
# model, so it is taken out first (author 2026-09-23: "if we already know which to map, we should do this"); the other
# four classes follow from the two windows alone.
def context(exposed, fwd, hard):
    return np.select([hard, exposed & ~fwd, exposed & fwd, ~exposed & fwd], ["echo_named", "only_earlier", "both", "only_ahead"], default="nothing")


R["ctx"] = context(R.exposed.to_numpy(), R.fwd_any.to_numpy(), R.hard_echo.fillna(False).to_numpy())
CTX = ["only_ahead", "both", "only_earlier", "echo_named", "nothing"]
ctx_lab = {"only_ahead": "only a recall ahead (36 months after receipt): clean early-warning candidates",
           "both": "earlier recall and recall ahead, not named: the reader must rule out echo first",
           "only_earlier": "only an earlier recall of the device (60 months before), not named: echo or noise",
           "echo_named": "echo, named: the report carries the earlier recall's correction number (decided, removed)",
           "nothing": "no recall of the device in either window"}
# blue = clean candidates, steel = both, warm brown = history only, dark orange = named echo (as in figure 1), light gray = nothing
ctx_col = {"only_ahead": "#256abf", "both": "#a9b4c2", "only_earlier": "#c9835a", "echo_named": "#9a3412", "nothing": "#e1e0d9"}
# shares from the FULL population (03 DIRECTION=report, all 22.7 M reports); the stratified sample reproduces them
# within 0.4 points in every class and year (checked 2026-09-23), the medians below still come from the sample's pairs
FULL = pd.read_parquet(CAND / "report_coverage.parquet", columns=["year", "exposed", "best_tier", "censored", "hard_echo"])
ffw = FULL.best_tier.isin(["T1", "T2", "T3", "T4"]).to_numpy()
FULL["ctx"] = context(FULL.exposed.to_numpy(), ffw, FULL.hard_echo.fillna(False).to_numpy())
X = (FULL.groupby("year").ctx.value_counts(normalize=True).unstack().reindex(columns=CTX).fillna(0) * 100)
X = X[(X.index >= 2013) & (X.index <= 2026)].astype(float)
X.index = X.index.astype(int)
wsum_full = (FULL[~FULL.censored].ctx.value_counts(normalize=True) * 100).round(1).to_dict()
del FULL
full = R[R.censored == False]  # noqa: E712  (re-slice: full was taken before ctx existed)
wsum = {c: wsum_full.get(c, 0.0) for c in CTX}
# the pooled column is built per REPORT (every report with 36 months of follow-up at the freeze), so it runs to Aug 2023.
# Hatching marks years where MORE THAN HALF of the reports are censored (2024+); 2023 is 32% censored and drawn plain,
# with a note (author 2026-09-23: the shift only starts in 2024).
xs = list(X.index) + ["pooled\n2013-8/2023"]
vals = {c: X[c].tolist() + [wsum[c]] for c in CTX}
pos = np.arange(len(xs), dtype=float)
pos[-1] += 0.6   # gap before the summary column
cens2 = Y.censored_pct.to_numpy() > 50
first_c2 = years[cens2].min() if cens2.any() else None
partial = [(int(y), int(p)) for y, p in zip(years, Y.censored_pct.to_numpy()) if 0 < p <= 50]

fig2, ax = plt.subplots(figsize=(11.5, 6.2), facecolor=SURF)
fig2.subplots_adjust(top=0.78)
ax.set_facecolor(SURF)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
base = np.zeros(len(xs))
for c in CTX:
    v = np.array(vals[c])
    bars = ax.bar(pos, v, bottom=base, width=0.72, color=ctx_col[c], edgecolor=SURF, linewidth=1.2, label=ctx_lab[c])
    for i, b in enumerate(bars):
        if i < len(years) and cens2[i]:
            b.set_hatch("///")
            b.set_edgecolor("#ffffff")
        elif i < len(years) and years[i] <= 2014:   # look-back truncated: recall events start in 2013, so no earlier recall can be found
            b.set_hatch("\\\\\\")
            b.set_edgecolor("#ffffff")
        if v[i] >= 6:   # direct labels where they fit; text in ink, not in the series colour
            ax.text(b.get_x() + b.get_width() / 2, base[i] + v[i] / 2, f"{v[i]:.0f}", ha="center", va="center", fontsize=8,
                    color=INK if c in ("nothing", "both") else "#ffffff")
        elif c == "echo_named" and v[i] >= 3:   # the 2020-2021 echo band is thin but worth its number
            ax.text(b.get_x() + b.get_width() / 2, base[i] + v[i] / 2, f"{v[i]:.0f}", ha="center", va="center", fontsize=7, color="#ffffff")
    base += v
ax.set_xticks(pos)
ax.set_xticklabels([str(x) for x in xs], fontsize=9)
ax.set_ylim(0, 100)
ax.set_ylabel("share of the year's reports (%)")

# median number of candidate recalls per report, per class and year (author 2026-09-23): how many recalls a report
# in each group can be matched to. only_ahead -> recalls ahead; both -> ahead / earlier; only_earlier -> earlier recalls.
# Distinct recalls per report from the UNCAPPED report pair sample (03 PAIRS_SAMPLE), not from the candidate table,
# whose 5,000-reports-per-recall cap undercounts pairs of chronic device lines (n_forward/n_prior of 05 count rows).
PP = pd.read_parquet(CAND / "report_pairs_sample.parquet", columns=["mdr_report_key", "res_event_number", "direction"])
PP = PP.drop_duplicates().groupby(["mdr_report_key", "direction"]).size().unstack(fill_value=0)
R["n_forward"] = R.mdr_report_key.map(PP.get("forward")).fillna(0)
R["n_prior"] = R.mdr_report_key.map(PP.get("prior")).fillna(0)
full = R[R.censored == False]  # noqa: E712
del PP


def med(g, c):
    v = g[c][g[c] > 0]
    return f"{v.median():.0f}" if len(v) else "-"


rows = {"only_ahead": ("median recalls ahead", lambda g: med(g, "n_forward")),
        "both": ("median ahead / earlier", lambda g: f"{med(g, 'n_forward')} / {med(g, 'n_prior')}"),
        "only_earlier": ("median earlier recalls", lambda g: med(g, "n_prior")),
        "echo_named": ("median ahead / earlier", lambda g: f"{med(g, 'n_forward')} / {med(g, 'n_prior')}")}
cells = {c: [f(R[(R.year == y) & (R.ctx == c)]) for y in X.index] + [f(full[full.ctx == c])] for c, (_, f) in rows.items()}
for k, (c, (name, _)) in enumerate(rows.items()):
    yy = -0.11 - 0.05 * k
    ax.text(pos[0] - 0.9, yy, name, transform=ax.get_xaxis_transform(), ha="right", va="center", fontsize=8, color=INK2)
    ax.plot([pos[0] - 0.85, pos[0] - 0.55], [yy, yy], transform=ax.get_xaxis_transform(), color=ctx_col[c], lw=5, solid_capstyle="butt", clip_on=False)
    for x, txt in zip(pos, cells[c]):
        ax.text(x, yy, txt, transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=8, color=INK2)
ax.tick_params(axis="x", pad=2)
if first_c2 is not None:
    i0 = list(X.index).index(first_c2)
    ax.axvspan(pos[i0] - 0.5, pos[len(years) - 1] + 0.5, color=GRID, alpha=0.35, lw=0)
    note = "36-month follow-up incomplete at the 2026-08-31 freeze"
    if partial:
        note += "\n(" + ", ".join(f"{y}: {p}% of reports censored, drawn plain" for y, p in partial) + ")"
    ax.text(pos[i0] - 0.4, 103, note, fontsize=8.5, color=INK2, va="bottom")
ax.axvspan(pos[0] - 0.5, pos[1] + 0.5, color=GRID, alpha=0.35, lw=0)
ax.text(pos[0] - 0.4, 103, "2013-2014: look-back empty, recall events start 2013\n(\"only ahead\" and \"nothing\" overstated; 2015-2017 look-back < 60 months)",
        fontsize=8.5, color=INK2, va="bottom")
fig2.suptitle("MAUDE reports per year: is there a recall of the device behind them, ahead of them, both, or neither?",
              x=0.02, ha="left", fontsize=11.5, color=INK, y=0.985)
leg = ax.legend(ncol=2, frameon=False, fontsize=8.3, loc="lower left", bbox_to_anchor=(0, 1.07), handlelength=1.2, columnspacing=1.4)
for h in leg.legend_handles:   # swatches must show the plain colour, not the hatch of the first (2013) bar
    h.set_hatch(None)
fig2.text(0.01, -0.16, f"Unit: MAUDE report, year of FDA receipt; shares over ALL n = {sum(tot.values()):,} reports 2013-2026 (full coverage table, no sampling). "
          f"Identifiers only (T1-T4, firm-guarded), no text model. Echo named = the report carries the earlier recall's correction number or names it in the text. Recall ahead = a recall of the device initiated 0-36 months after receipt; earlier recall = one initiated "
          f"in the 60 months before. The right column pools every report with complete 36-month follow-up at the freeze (received 2013 to Aug 2023). Hatched: years with more than half of the reports censored. Rows below the axis: median number of distinct recalls a report of that group is "
          f"matched to (ahead = candidates the reader judges; earlier = the known-recall list shown to the reader), from the uncapped pairs of a stratified sample of {len(R):,} reports.",
          fontsize=7.5, color=MUTED, wrap=True)
fig2.savefig(out / "report_recall_context_by_year.png", dpi=180, bbox_inches="tight", facecolor=SURF)
fig2.savefig(out / "report_recall_context_by_year.svg", bbox_inches="tight", facecolor=SURF)
print(X.round(0).astype(int).to_string())
print("2013-2022 weighted:", wsum)
print("->", out / "report_recall_context_by_year.png")

# ---- third figure: the same recall context, RESOLVED by the reader (08 --set core_t1t3) -------------------------------
# Author 2026-09-30: "a version of the picture showing how the shares change" once the text verdicts are in. The two
# candidate classes of figure 2 (only a recall ahead; earlier recall and recall ahead) are split by what both models say:
#   confirmed warning      same problem as the recall ahead, not attributed to an earlier recall (strict: both models)
#   repeat problem         same problem, but the report also describes an earlier recall of the device (both models same)
#   echo, by text          attributed to an earlier recall, different problem from the recall ahead
#   unrelated              neither
#   T4 only                the report's only candidates are T4 (firm + category): not in this run, judged later
# Verdict shares per year x class come from the reports whose pairs are ALL judged; mid-run this over-represents reports
# with few candidates (row under the axis shows the judged coverage), at the end of the run it is the population.
JR = {m: CAND / f"judge_results_core_t1t3__{m}__compact.jsonl" for m in ("qwen3_8_flash_next_awq_int4", "gemma_4_31b_it")}
if all(p.exists() for p in JR.values()):
    def load_verdicts(p):
        d = pd.DataFrame([json.loads(l) for l in open(p) if l.strip()]).drop_duplicates("pair_id", keep="last").set_index("pair_id")
        return d.problem_match.astype(str).str.upper(), d.known_recall.astype(str).str.upper()
    (pq, kq), (pg, kg) = (load_verdicts(p) for p in JR.values())
    both_ix = pq.index.intersection(pg.index)
    SJ = pd.read_csv(CAND / "judge_sample_core_t1t3.csv.gz", dtype=str, keep_default_na=False, usecols=["pair_id", "mdr_report_key", "day", "known_recalls"]).set_index("pair_id")
    SJ["year"] = ((SJ.day.astype(int) - 719163) // 365.25 + 1970).astype(int)
    n_tot = SJ.groupby("mdr_report_key").size()
    J = SJ.loc[both_ix]
    n_done = J.groupby("mdr_report_key").size()
    complete = set(n_done[n_done == n_tot.loc[n_done.index]].index)
    J = J[J.mdr_report_key.isin(complete)]
    sp = ((pq.loc[J.index] == "SAME_PROBLEM") & (pg.loc[J.index] == "SAME_PROBLEM")).to_numpy()
    at = ((~kq.loc[J.index].isin(["NONE", "UNCLEAR"])) | (~kg.loc[J.index].isin(["NONE", "UNCLEAR"]))).to_numpy()
    V = pd.DataFrame({"key": J.mdr_report_key.to_numpy(), "year": J.year.to_numpy(), "h": (J.known_recalls.str.len() > 0).to_numpy(),
                      "new": sp & ~at, "rep": sp & at, "echo": at & ~sp}).groupby("key").agg(year=("year", "first"), h=("h", "any"), new=("new", "any"), rep=("rep", "any"), echo=("echo", "any"))
    V["v"] = np.select([V.new.to_numpy(), V.rep.to_numpy(), V.echo.to_numpy()], ["warning", "repeat", "echo_text"], default="unrelated")
    n_reports_run = SJ.groupby("mdr_report_key").year.first()
    cover = (V.groupby("year").size() / n_reports_run.value_counts()).fillna(0)   # judged coverage of the run population per year
    VD = V.groupby(["year", "h"]).v.value_counts(normalize=True).unstack().fillna(0)   # verdict distribution per year x history

    # population shares per year: figure-2 classes, with the two candidate classes split into T1-T3 (in the run) and T4-only
    FULL = pd.read_parquet(CAND / "report_coverage.parquet", columns=["year", "exposed", "best_tier", "censored", "hard_echo"])
    ex_, fw_ = FULL.exposed.to_numpy(), FULL.best_tier.isin(["T1", "T2", "T3", "T4"]).to_numpy()
    t4only = (FULL.best_tier == "T4").to_numpy()
    FULL["c"] = np.select([FULL.hard_echo.fillna(False).to_numpy(), ex_ & ~fw_, fw_ & t4only, ex_ & fw_, ~ex_ & fw_],
                          ["echo_named", "only_earlier", "t4_only", "both", "only_ahead"], default="nothing")
    XP = (FULL.groupby("year").c.value_counts(normalize=True).unstack().fillna(0) * 100)
    XP = XP[(XP.index >= 2013) & (XP.index <= 2026)]
    XP.index = XP.index.astype(int)
    pooled_mask = ~FULL.censored
    XPp = (FULL[pooled_mask].c.value_counts(normalize=True) * 100)
    Vp = V[V.year <= 2023]
    VDp = Vp.groupby("h").v.value_counts(normalize=True).unstack().fillna(0)
    del FULL

    RES = ["warning", "repeat", "echo_text", "unrelated"]
    res_col = {"warning": "#104281", "repeat": "#5598e7", "echo_text": "#eb6834", "unrelated": "#a9b4c2"}
    res_lab = {"warning": "confirmed warning: same problem as the recall ahead, not an earlier recall's (both models)",
               "repeat": "same problem, but a repeat of an earlier recall of the device",
               "echo_text": "echo by text: the report describes an earlier recall, not the recall ahead",
               "unrelated": "candidate, but the text is about neither recall"}
    other_col = {"t4_only": "#c9d1db", "only_earlier": "#c9835a", "echo_named": "#9a3412", "nothing": "#e1e0d9"}
    other_lab = {"t4_only": "candidates are T4 (firm + category) only: judged later", "only_earlier": "only an earlier recall of the device, not named: echo or noise",
                 "echo_named": "echo, named: the report carries the earlier recall's correction number", "nothing": "no recall of the device in either window"}

    def resolved(row, vd_row_fn):
        out = {}
        for c, hflag in (("only_ahead", False), ("both", True)):
            share = row.get(c, 0.0)
            vd = vd_row_fn(hflag)
            for r in RES:
                out[r] = out.get(r, 0.0) + share * float(vd.get(r, 0.0))
        for c in other_col:
            out[c] = row.get(c, 0.0)
        return out

    cols3 = RES + list(other_col)
    rows3 = []
    for y in XP.index:
        vdf = lambda h, y=y: VD.loc[(y, h)] if (y, h) in VD.index else pd.Series(dtype=float)
        rows3.append(resolved(XP.loc[y], vdf))
    rows3.append(resolved(XPp, lambda h: VDp.loc[h] if h in VDp.index else pd.Series(dtype=float)))
    Z = pd.DataFrame(rows3, index=list(XP.index) + ["pooled"])[cols3]
    unres = 100 - Z.sum(axis=1)   # candidate share not resolvable (no fully judged reports in that year x class yet)
    Z["pending"] = unres.clip(lower=0)

    fig3, ax3 = plt.subplots(figsize=(11.5, 6.6), facecolor=SURF)
    fig3.subplots_adjust(top=0.76)
    ax3.set_facecolor(SURF)
    for s in ("top", "right"):
        ax3.spines[s].set_visible(False)
    ax3.grid(axis="y", color=GRID, linewidth=0.8)
    ax3.set_axisbelow(True)
    xs3 = list(XP.index) + ["pooled\n2013-8/2023"]
    pos3 = np.arange(len(xs3), dtype=float)
    pos3[-1] += 0.6
    base3 = np.zeros(len(xs3))
    draw_order = RES + ["pending"] + list(other_col)
    lab3 = {**res_lab, **other_lab, "pending": "candidate, verdict pending (run in progress)"}
    col3 = {**res_col, **other_col, "pending": "#f1efe9"}
    for c in draw_order:
        v = Z[c].to_numpy()
        if c == "pending" and v.max() < 0.05:
            continue
        bars = ax3.bar(pos3, v, bottom=base3, width=0.72, color=col3[c], edgecolor=SURF, linewidth=1.2, label=lab3[c])
        for i, bb in enumerate(bars):
            if i < len(years) and cens2[i]:
                bb.set_hatch("///")
                bb.set_edgecolor("#ffffff")
            elif i < len(years) and years[i] <= 2014:
                bb.set_hatch("\\\\\\")
                bb.set_edgecolor("#ffffff")
            if v[i] >= 5:
                ax3.text(bb.get_x() + bb.get_width() / 2, base3[i] + v[i] / 2, f"{v[i]:.0f}", ha="center", va="center", fontsize=8,
                         color=INK if c in ("nothing", "unrelated", "t4_only", "pending") else "#ffffff")
        base3 += v
    ax3.set_xticks(pos3)
    ax3.set_xticklabels([str(x) for x in xs3], fontsize=9)
    ax3.set_ylim(0, 100)
    ax3.set_ylabel("share of the year's reports (%)")
    covs = [f"{100 * cover.get(y, 0):.0f}%" for y in XP.index] + [f"{100 * len(Vp) / (n_reports_run <= 2023).sum():.0f}%"]
    yy = -0.11
    ax3.text(pos3[0] - 0.9, yy, "reports of the run fully judged", transform=ax3.get_xaxis_transform(), ha="right", va="center", fontsize=8, color=INK2)
    for x, txt in zip(pos3, covs):
        ax3.text(x, yy, txt, transform=ax3.get_xaxis_transform(), ha="center", va="center", fontsize=8, color=INK2)
    if first_c2 is not None:
        i0 = list(XP.index).index(first_c2)
        ax3.axvspan(pos3[i0] - 0.5, pos3[len(years) - 1] + 0.5, color=GRID, alpha=0.35, lw=0)
        ax3.text(pos3[i0] - 0.4, 103, "36-month follow-up incomplete at the 2026-08-31 freeze", fontsize=8.5, color=INK2, va="bottom")
    ax3.axvspan(pos3[0] - 0.5, pos3[1] + 0.5, color=GRID, alpha=0.35, lw=0)
    ax3.text(pos3[0] - 0.4, 103, "2013-2014: look-back empty (recall events start 2013)", fontsize=8.5, color=INK2, va="bottom")
    fig3.suptitle("MAUDE reports per year, resolved by the reader: which candidates describe the recall's problem, which are echo, which are neither?",
                  x=0.02, ha="left", fontsize=11.5, color=INK, y=0.985)
    leg3 = ax3.legend(ncol=2, frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.07), handlelength=1.2, columnspacing=1.4)
    for h in leg3.legend_handles:
        h.set_hatch(None)
    fig3.text(0.01, -0.12, f"Unit: MAUDE report, year of FDA receipt; class shares over ALL n = {sum(tot.values()):,} reports (full coverage table). The two candidate classes of the recall-context figure "
              f"(only a recall ahead; earlier recall and recall ahead) are split by the reader's verdicts (08 --set core_t1t3, T1-T3 pairs, both models, prompt v1.0): a report counts as a "
              f"confirmed warning if at least one of its recalls ahead is judged the same problem by both models and the report is not attributed to an earlier recall; as a repeat if it is; "
              f"as echo by text if it is attributed to an earlier recall only. Verdict split per year and class from the {len(V):,} reports whose pairs are all judged (row under the axis: "
              f"share of the run's reports that is); 'pending' = candidate share not yet resolvable. Windows: 36 months ahead, 60 months back.",
              fontsize=7.5, color=MUTED, wrap=True)
    fig3.savefig(out / "report_recall_context_resolved_by_year.png", dpi=180, bbox_inches="tight", facecolor=SURF)
    fig3.savefig(out / "report_recall_context_resolved_by_year.svg", bbox_inches="tight", facecolor=SURF)
    print("\nresolved classes (% of the year's reports):")
    print(Z.round(1).to_string())
    print("->", out / "report_recall_context_resolved_by_year.png")
else:
    print("third figure skipped: judge results for core_t1t3 not found")
