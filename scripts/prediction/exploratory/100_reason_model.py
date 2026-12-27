"""Predict the reason of the recall of a listed device (baselines section 92). Development years 2017 and 2018.

Candidates are the problems the language model found in the reports (96_explain.py) and the reasons of recalls that were
public before the list date: up to five of the entry itself, and the newest five of the same product code at any firm.

Steps (first argument):
  candidates   the recall reasons per unit             -> bench/reason_recalls.parquet
  judge        label them against the later recall     -> bench/reason_judged.jsonl (Morpheus, resumable)

Other years: EXPLAIN_YEARS=2016, with files of their own (reason_2016_...), after the texts of 96_explain.py.

Usage: python -W ignore scripts/prediction/exploratory/100_reason_model.py <step> [workers]
"""

import importlib.util
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import ModuleType

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pred_rules import BENCH_DIR, PRED, mi_to_day  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------------

EXPLAIN_SCRIPT = Path(__file__).resolve().parent / "96_explain.py"
YEARS = "".join(f"_{year}" for year in os.environ.get("EXPLAIN_YEARS", "").split())  # as in 96_explain.py
RECALL_CANDIDATES = BENCH_DIR / f"reason{YEARS}_recalls.parquet"
JUDGED = BENCH_DIR / f"reason{YEARS}_judged.jsonl"
TEXT_SOURCES = ("B", "R", "W", "H")
SCREEN_TEXTS = BENCH_DIR / f"screen{YEARS}_texts.jsonl"  # the problems of 102_screen_reports.py, if they are written
OWN, SAME_CODE = "own recall", "recall of the product code"  # the two kinds of recall candidates
MAX_SAME_CODE = 5
DEFAULT_WORKERS = 12


# ---------------------------------------------------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------------------------------------------------


def load_explain() -> ModuleType:
    """The script 96_explain.py as a module (its name cannot be imported directly)."""
    spec = importlib.util.spec_from_file_location("explain", EXPLAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["explain"] = module
    spec.loader.exec_module(module)
    return module


def build_recall_candidates(explain: ModuleType) -> None:
    """Write the recall reasons that are candidates of every unit.

    Table: unit_id, kind (OWN or SAME_CODE), rank (1 is the newest), earlier_event, day_public, statement (the reason,
    firm name masked). A reason with the same words as a newer one of the unit is left out.
    """
    recalls = pd.read_parquet(PRED / "recalls.parquet")[["res_event_number", "day_public", "firm", "reason"]]
    recalls["statement"] = [
        " ".join(explain.mask(str(reason), str(firm)).split()) for reason, firm in zip(recalls.reason, recalls.firm)
    ]
    of_event = recalls.set_index("res_event_number")
    codes = pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", "product_code"]].drop_duplicates()
    by_code = recalls.merge(codes, on="res_event_number").sort_values(
        ["day_public", "res_event_number"], ascending=False
    )
    events_of_code = {code: rows for code, rows in by_code.groupby("product_code")}
    units = pd.read_parquet(explain.UNITS)
    predicted = units.groupby("unit_id").res_event_number.agg(set).to_dict()
    rows = []
    for unit in explain.unit_rows(pd.read_parquet(explain.INPUTS)):
        unit_id, own = unit["unit_id"], json.loads(unit["recall_events"])
        chosen = [(OWN, event) for event in own]
        same_code = events_of_code.get(unit["product_code"])
        if same_code is not None:
            public = same_code[same_code.day_public < mi_to_day(int(unit["list_mi"]))].res_event_number
            chosen += [(SAME_CODE, event) for event in public[~public.isin(own)].head(3 * MAX_SAME_CODE)]
        seen: set[str] = set()
        ranks = {OWN: 0, SAME_CODE: 0}
        for kind, event in chosen:
            statement = of_event.statement[event]
            if event in predicted[unit_id] or statement in seen or ranks[kind] == MAX_SAME_CODE:
                continue
            seen.add(statement)
            ranks[kind] += 1
            rows.append((unit_id, kind, ranks[kind], event, int(of_event.day_public[event]), statement))
    candidates = pd.DataFrame(rows, columns=["unit_id", "kind", "rank", "earlier_event", "day_public", "statement"])
    candidates.to_parquet(RECALL_CANDIDATES, index=False)
    kinds = candidates.kind.value_counts().to_dict()
    print(f"candidates {len(candidates):,} of {candidates.unit_id.nunique():,} units: {kinds}")


def text_statements(explain: ModuleType) -> pd.DataFrame:
    """The statements of the texts B, R, W, H and of the screened reports: unit_id, statement."""
    unit_of = {
        (row["variant"], row["key"]): row["key"].partition("#")[0]
        for row in explain.read_jsonl(explain.texts_path())
        if row["variant"] in TEXT_SOURCES
    }
    texts = explain.load_texts()
    rows = [(unit_id, problem["problem"]) for key, unit_id in unit_of.items() for problem in texts[key]]
    rows += [
        (row["unit_id"], problem["problem"])
        for row in explain.read_jsonl(SCREEN_TEXTS)
        for block in row["blocks"]
        for batch in block["batches"]
        for problem in batch["problems"]
    ]
    return pd.DataFrame(rows, columns=["unit_id", "statement"]).drop_duplicates()


def candidate_pairs(explain: ModuleType) -> pd.DataFrame:
    """One row per later recall and candidate of its units (statements of the texts and recall reasons).

    Returns:
        res_event_number and reason (of the later recall), unit_id, statement, device_name, pair_id.
    """
    device_of = pd.read_parquet(explain.INPUTS)[["unit_id", "device_name"]]
    reasons = pd.read_parquet(PRED / "recalls.parquet")[["res_event_number", "reason"]]
    pairs = pd.read_parquet(explain.UNITS)[["res_event_number", "unit_id"]].merge(reasons, on="res_event_number")
    candidates = pd.concat([pd.read_parquet(RECALL_CANDIDATES)[["unit_id", "statement"]], text_statements(explain)])
    pairs = pairs.merge(candidates, on="unit_id").merge(device_of, on="unit_id")
    pairs["pair_id"] = [
        explain.pair_id(event, device, statement)
        for event, device, statement in zip(pairs.res_event_number, pairs.device_name, pairs.statement)
    ]
    return pairs


def judge_candidates(explain: ModuleType, workers: int) -> None:
    """Label every pair of recall and candidate that has no label yet."""
    pairs = candidate_pairs(explain).drop_duplicates("pair_id")[["pair_id", "device_name", "reason", "statement"]]
    done = {row[0] for path in (explain.judged_path(), JUDGED) for row in explain.read_jsonl(path)}
    todo = pairs[~pairs.pair_id.isin(done)].sample(frac=1, random_state=0)
    size = explain.JUDGE_BATCH_SIZE
    batches = [todo.iloc[start : start + size] for start in range(0, len(todo), size)]
    print(f"pairs {len(pairs):,}, to judge {len(todo):,}, calls {len(batches):,}", flush=True)
    key = explain.load_key()
    n_ok = n_failed = 0
    with open(JUDGED, "a") as out, ThreadPoolExecutor(workers) as executor:
        for finished in as_completed([executor.submit(explain.judge_batch, batch, key) for batch in batches]):
            labels = finished.result()
            out.writelines(json.dumps(label) + "\n" for label in labels)
            out.flush()
            n_ok, n_failed = n_ok + bool(labels), n_failed + (not labels)
            if (n_ok + n_failed) % explain.PROGRESS_EVERY == 0:
                print(f"calls ok {n_ok} failed {n_failed}", flush=True)
    print(f"DONE calls ok {n_ok} failed {n_failed}", flush=True)


def main() -> None:
    """Run the step named by the first argument."""
    explain = load_explain()
    match sys.argv[1:]:
        case ["candidates"]:
            build_recall_candidates(explain)
        case ["judge", *workers]:
            judge_candidates(explain, int(workers[0]) if workers else DEFAULT_WORKERS)
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    main()
