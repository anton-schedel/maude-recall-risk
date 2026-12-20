"""How many recalls were knowable in advance? The judge run of the linking study next to the adopted list (baselines
section 80). Description on the recalls of 2017 and 2018; nothing is trained and 2019 is not read.

For every recall of the two years: the trace it left before the list date (first day of the month of initiation),
from the two judge runs (core_t1t3 and core_t4, raw labels of both judges, twin expansion):
  level 3  confirmed warning: a report received before the list date that both judges call the same problem and
           neither attributes to an earlier recall
  level 2  possible warning: one judge calls a report the same problem
  level 1  reports without a warning: the device has a report in the 12 months before, or the judges read a report
  level 0  silent
and whether the recall is on the adopted list (`94_entry_list.py`, dynamic list, measure per entry) and on the list
of the rule R1. Groups: reachable with history, reachable without history, not reachable. For the no-history group
also by root cause (FDA's categories, set after the recall: description only) and by the reports of 12 months.

Reads `bench/entry_list_events.parquet` (94) and the judge files in data/linking/candidates/. The table of recalls
is cached as `bench/knowable_events.parquet`; the argument "rebuild" reads the judge files again (a few minutes).

Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/95_knowable.py [rebuild]
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BOX, DEV, MODEL_S, Bench  # noqa: E402
from pred_rules import BENCH_DIR, CAND, PRED, Day, day_to_mi, mi_to_day  # noqa: E402

type Verdict = tuple[str | None, str | None]  # (problem_match, known_recall) of one judge on one prompt

JUDGE_RUNS = ("core_t1t3", "core_t4")
JUDGES = ("qwen3_8_flash_next_awq_int4", "gemma_4_31b_it")
JUDGE_TAGS = ("q", "g")  # column suffix of each judge
CACHE = BENCH_DIR / "knowable_events.parquet"
LEVEL = {3: "3 confirmed warning", 2: "2 possible warning (one judge)", 1: "1 reports, no warning", 0: "0 silent"}
GROUPS = ("reachable, no history", "reachable, history", "not reachable")
# FDA's root cause categories (a closed list of the recall database), grouped by where the fault arises: group name,
# and the text parts that put a category into the group
CAUSE = [
    ("not determined", ("Under Investigation", "Unknown/Undetermined", "Other")),
    ("design", ("design", "Design", "Software in the Use Environment")),
    ("labeling", ("abeling", "expiration date")),
    (
        "production and supply",
        (
            "Process control",
            "Nonconforming",
            "Employee error",
            "Mixed-up",
            "Contamination",
            "maintenance",
            "change control",
            "Change Control",
            "Packaging",
            "Software Manufacturing",
            "Environmental control",
            "Release of Material",
            "Storage",
            "material removal",
            "Reprocessing",
        ),
    ),
]
OTHER_CAUSE = "other (regulatory, use error, none given)"
WARNING_COUNT_BANDS = ([0, 1, 4, 1e9], ["1 report", "2 to 4", "5 or more"])
REPORT_VOLUME_BANDS = ([-1, 0, 2, 10, 100, 1e9], ["0", "1-2", "3-10", "11-100", "over 100"])
EARLY_WARNING_DAYS = 183  # six months


def percent(share: float) -> str:
    """A share as text with one decimal, such as 12.3%."""
    return f"{100 * share:.1f}%"


def cause_group(root_cause: object) -> str:
    """The group of one of FDA's root cause categories."""
    for name, parts in CAUSE:
        if any(part in str(root_cause) for part in parts):
            return name
    return OTHER_CAUSE


def judge_verdicts(run: str, judge: str, prompts: set[str]) -> dict[str, Verdict]:
    """The verdict of one judge on each of the given prompts of a run; broken lines are skipped."""
    verdicts: dict[str, Verdict] = {}
    with open(CAND / f"judge_results_{run}__{judge}__compact.jsonl") as lines:
        for line in lines:
            try:
                result = json.loads(line)
            except json.JSONDecodeError:
                continue
            if result.get("pair_id") in prompts:
                verdicts[result["pair_id"]] = (result.get("problem_match"), result.get("known_recall"))
    return verdicts


def names_a_recall(known_recall: pd.Series) -> pd.Series:
    """True where a judge attributes the report to an earlier recall (the answer starts with a digit)."""
    return known_recall.fillna("").astype(str).str.match(r"\d")


def judge_pairs(events: set[str], list_day: dict[str, Day]) -> pd.DataFrame:
    """One row per judged pair of the events.

    Returns:
        res_event_number, set (the judge run), mdr_report_key, day (received), strict (both judges: same problem, no
        earlier recall), lenient (one judge), before (received before the list date of the recall).
    """
    runs = []
    for run in JUDGE_RUNS:
        chunks = pd.read_csv(
            CAND / f"judge_sample_{run}.csv.gz",
            dtype=str,
            keep_default_na=False,
            chunksize=500_000,
            usecols=["pair_id", "res_event_number", "mdr_report_key", "day"],
        )
        pairs = pd.concat([chunk[chunk.res_event_number.isin(events)] for chunk in chunks])
        # twins share one prompt (rep_id)
        pairs = pairs.merge(pd.read_parquet(CAND / f"judge_dups_{run}.parquet")[["pair_id", "rep_id"]], on="pair_id")
        prompts = set(pairs.rep_id)
        for tag, judge in zip(JUDGE_TAGS, JUDGES):
            verdicts = judge_verdicts(run, judge, prompts)
            pairs[f"pm_{tag}"] = pairs.rep_id.map(lambda prompt, v=verdicts: v.get(prompt, (None, None))[0])
            pairs[f"kr_{tag}"] = pairs.rep_id.map(lambda prompt, v=verdicts: v.get(prompt, (None, None))[1])
            print(f"  {run} {tag}: {len(verdicts):,} verdicts for {len(prompts):,} prompts", flush=True)
        pairs = pairs[pairs.pm_q.notna() & pairs.pm_g.notna()].copy()  # judged by both
        same_q, same_g = pairs.pm_q == "SAME_PROBLEM", pairs.pm_g == "SAME_PROBLEM"
        echo = names_a_recall(pairs.kr_q) | names_a_recall(pairs.kr_g)
        pairs["strict"] = same_q & same_g & ~echo
        pairs["lenient"] = (same_q | same_g) & ~echo
        pairs["set"] = run
        pairs["day"] = pd.to_numeric(pairs.day)
        pairs["before"] = pairs.day < pairs.res_event_number.map(list_day)
        runs.append(pairs[["res_event_number", "set", "mdr_report_key", "day", "strict", "lenient", "before"]])
    return pd.concat(runs)


def with_entry(frame: pd.DataFrame, entry_of_box: pd.DataFrame) -> pd.DataFrame:
    """Add the list entry of each box; a box without one is its own entry."""
    frame = frame.merge(entry_of_box, on=BOX, how="left")
    frame["entry"] = frame.entry.fillna(frame.product_code + ":" + frame.firm_key)
    return frame


def report_volume(bench: Bench, recalls: pd.DataFrame) -> pd.Series:
    """Per recall: reports of the last 12 months on the boxes of its entries, on the row of the list month."""
    scores = bench.scores(MODEL_S)
    per_year = []
    for year in DEV:
        entry_of_box = pd.read_parquet(BENCH_DIR / f"box_entries_{year}.parquet")[[*BOX, "entry"]]
        monthly = with_entry(scores[scores.cohort == year], entry_of_box)
        monthly["list_mi"] = monthly["T"] + 1
        year_events = set(recalls.res_event_number[recalls.cohort == year])
        recall_boxes = with_entry(
            bench.recall_boxes[bench.recall_boxes.res_event_number.isin(year_events)], entry_of_box
        )
        recall_boxes["init_mi"] = recall_boxes.day_init.map(day_to_mi)
        listed = (
            recall_boxes[["res_event_number", "entry", "init_mi"]]
            .drop_duplicates()
            .merge(
                monthly[["entry", "list_mi", *BOX, "vol12"]],
                left_on=["entry", "init_mi"],
                right_on=["entry", "list_mi"],
            )
        )
        per_year.append(listed.drop_duplicates(["res_event_number", *BOX]).groupby("res_event_number").vol12.sum())
    return pd.concat(per_year)


def build() -> pd.DataFrame:
    """One row per recall of the development years with its trace and its place on the lists; cached."""
    bench = Bench(feats=False)
    recalls = pd.read_parquet(PRED / "recalls.parquet")
    recalls = recalls[
        (recalls.day_init >= mi_to_day(DEV[0] * 12)) & (recalls.day_init < mi_to_day((DEV[-1] + 1) * 12))
    ].copy()
    recalls["init_mi"] = recalls.day_init.map(day_to_mi)
    recalls["list_day"] = recalls.init_mi.map(mi_to_day)
    on_lists = pd.read_parquet(BENCH_DIR / "entry_list_events.parquet")
    on_lists = on_lists[(on_lists.kind == "dynamic") & on_lists.cohort.isin(DEV)].drop(columns="kind")
    table = recalls[["res_event_number", "cls", "root_cause", "init_mi", "list_day", "day_init"]].merge(
        on_lists, on="res_event_number"
    )
    table["vol12"] = table.res_event_number.map(report_volume(bench, table)).fillna(0)

    pairs = judge_pairs(set(table.res_event_number), dict(zip(table.res_event_number, table.list_day)))
    pairs = pairs.merge(table[["res_event_number", "list_day"]], on="res_event_number")
    before = pairs[pairs.before]

    def reports(mask: pd.Series) -> pd.Series:
        """Per recall: distinct reports among the pairs of `mask`."""
        return before[mask].groupby("res_event_number").mdr_report_key.nunique()

    def per_recall(counts: pd.Series) -> pd.Series:
        return table.res_event_number.map(counts).fillna(0).astype(int)

    table["read"] = per_recall(before.groupby("res_event_number").size())  # pairs read, received before the list date
    table["n_strict"] = per_recall(reports(before.strict))
    table["n_lenient"] = per_recall(reports(before.lenient))
    table["n_strict_t13"] = per_recall(reports(before.strict & (before.set == "core_t1t3")))
    earliest_lead = (
        before[before.strict]
        .assign(lead=lambda frame: frame.list_day - frame.day)
        .groupby("res_event_number")
        .lead.max()
    )
    table["lead_days"] = table.res_event_number.map(earliest_lead)
    table["in_judge_run"] = table.res_event_number.isin(set(pairs.res_event_number))
    table["level"] = np.select(
        [table.n_strict > 0, table.n_lenient > 0, (table.vol12 > 0) | (table["read"] > 0)], [3, 2, 1], 0
    )
    table["cause"] = table.root_cause.map(cause_group)
    table["group"] = np.select(
        [table.reach & table.history, table.reach], ["reachable, history", "reachable, no history"], "not reachable"
    )
    table.to_parquet(CACHE, index=False)
    return table


def breakdown(recalls: pd.DataFrame, by: str, label: str, order: list[str] | None = None) -> str:
    """Text table of the recalls by one column: their share, their place on the lists and the confirmed warnings."""
    rows = []
    for value, group in recalls.groupby(by, observed=True):
        rows.append(
            {
                label: value,
                "recalls": len(group),
                "share": percent(len(group) / len(recalls)),
                "on the adopted list": percent(group.on_adopted.mean()),
                "entries, MAUDE only": percent(group.on_entries_maude.mean()),
                "on R1": percent(group.on_r1.mean()),
                "confirmed warning": percent((group.level == 3).mean()),
            }
        )
    result = pd.DataFrame(rows)
    if order is not None:
        present = set(result[label])
        result = result.set_index(label).reindex([value for value in order if value in present]).reset_index()
    return result.to_string(index=False)


def print_confirmed_warnings(confirmed: pd.DataFrame) -> None:
    """One line on the confirmed warnings of a group: the tiers, the number of reports, and how early."""
    bins, labels = WARNING_COUNT_BANDS
    band = pd.cut(confirmed.n_strict, bins, labels=labels)
    by_band = ", ".join(
        f"{name}: {count} ({percent(confirmed.on_adopted[band == name].mean())} on the list)"
        for name, count in band.value_counts(sort=False).items()
    )
    print(
        f"   confirmed warnings: through T1-T3 {percent((confirmed.n_strict_t13 > 0).mean())}, "
        f"only through T4 {percent((confirmed.n_strict_t13 == 0).mean())}; "
        + by_band
        + "; earliest at least 6 months before the list date "
        + percent((confirmed.lead_days >= EARLY_WARNING_DAYS).mean())
    )


def print_no_history(no_history: pd.DataFrame) -> None:
    """The reachable recalls without history: by root cause, by report volume, and what the lists hold of them."""
    traces = list(LEVEL.values())
    print(
        "\n== reachable, no history: by root cause of the recall (set after the fact)\n"
        + breakdown(no_history, "cause", "root cause")
    )
    bins, labels = REPORT_VOLUME_BANDS
    no_history["reports of 12 months"] = pd.cut(no_history.vol12, bins, labels=labels)
    print(
        "\n== reachable, no history: by reports of the device in the 12 months before\n"
        + breakdown(no_history, "reports of 12 months", "reports of 12 months")
    )
    print(
        "\n== reachable, no history: trace by root cause (recalls)\n"
        + pd.crosstab(no_history.cause, no_history.trace).reindex(columns=traces, fill_value=0).to_string()
    )
    confirmed = no_history[no_history.level == 3]
    unconfirmed = no_history.level < 3
    print(
        f"\nno-history recalls with a confirmed warning: {len(confirmed)} of {len(no_history)} "
        f"({percent(len(confirmed) / len(no_history))}); "
        f"the adopted list holds {int(confirmed.on_adopted.sum())} of them ({percent(confirmed.on_adopted.mean())}), "
        f"R1 {int(confirmed.on_r1.sum())} ({percent(confirmed.on_r1.mean())}); "
        f"without a confirmed warning: list {percent(no_history.on_adopted[unconfirmed].mean())}, "
        f"R1 {percent(no_history.on_r1[unconfirmed].mean())}"
    )
    level_on_list = no_history.level[no_history.on_adopted]
    print(
        f"of the {int(no_history.on_adopted.sum())} no-history recalls on the adopted list, "
        f"{percent(level_on_list.eq(3).mean())} had a confirmed warning, "
        f"{percent(level_on_list.le(1).mean())} no warning of any kind"
    )


def main() -> None:
    """Print the report from the cached table of recalls; build the table first if asked or missing."""
    pd.set_option("display.width", 250)
    table = build() if "rebuild" in sys.argv[1:] or not CACHE.exists() else pd.read_parquet(CACHE)
    table["trace"] = table.level.map(LEVEL)
    print(
        f"recalls of {' + '.join(map(str, DEV))}: {len(table):,}; "
        f"in a judge run (identifier-matched reports in the 36 months before) {percent(table.in_judge_run.mean())}; "
        f"confirmed warning before the list date {percent((table.level == 3).mean())}, "
        f"confirmed or possible {percent((table.level >= 2).mean())}"
    )
    print("\n== all recalls by group\n" + breakdown(table, "group", "group"))
    for group_name in GROUPS:
        group = table[table.group == group_name]
        print(
            f"\n== {group_name}: {len(group)} recalls, by trace before the list date\n"
            + breakdown(group, "trace", "trace", list(LEVEL.values()))
        )
        confirmed = group[group.level == 3]
        if len(confirmed):
            print_confirmed_warnings(confirmed)
    print_no_history(table[table.group == "reachable, no history"].copy())


if __name__ == "__main__":
    main()
