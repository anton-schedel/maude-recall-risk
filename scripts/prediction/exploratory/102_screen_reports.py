"""Screen every report of a listed device; the language model reads until nothing new comes (baselines section 92).

The tuned embeddings (98_tune_ranker.py) read every report of the 36 months before the list date. The language model
reads batches of reports that stand for the most reports no listed problem covers yet, and stops when a batch names no
new problem. So the device decides how much is read. Reports are taken in blocks of 12 months, the newest first.

Steps (first argument), needs a GPU:
  limits   from which likeness a report is covered, and two reports are alike -> bench/screen_limits.json
  embed    text and vector of every report           -> screened/reports.parquet, narratives.parquet, vectors.npy
  read     the problems, batch by batch (Morpheus, resumable by unit) -> bench/screen_texts.jsonl

Usage: python -W ignore scripts/prediction/exploratory/102_screen_reports.py <step> [workers]
"""

import importlib.util
import json
import os
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pred_rules import BENCH_DIR, PRED, day_to_mi, mi_to_day  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
EXPLORATORY = PRED / "exploratory"
YEARS = "".join(f"_{year}" for year in os.environ.get("EXPLAIN_YEARS", "").split())  # as in 96_explain.py
SCREENED = EXPLORATORY / f"screened{YEARS}"
REPORTS, NARRATIVES, VECTORS = SCREENED / "reports.parquet", SCREENED / "narratives.parquet", SCREENED / "vectors.npy"
LIMITS = BENCH_DIR / "screen_limits.json"
TEXTS = BENCH_DIR / f"screen{YEARS}_texts.jsonl"
CALIBRATION_YEARS = (2014, 2015, 2016)
BLOCKS = ((0, 365), (365, 730), (730, 1095))  # days before the list date, newest block first
BATCH_SIZE = 40
MAX_BATCHES = 25  # safety limit per block
MAX_STANDINS = 4000  # reports of a block among which the examples are picked (drawn at random when there are more)
NEW_LIMIT = 0.7  # a problem this like a listed one is not new (picked in section 91)
PAIRS_PER_BATCH = 200  # pairs of reports drawn per batch for the limit of two reports
EMBED_CHUNK = 100_000
DEFAULT_WORKERS = 16
PROGRESS_EVERY = 25


# ---------------------------------------------------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------------------------------------------------


class Reports(NamedTuple):
    """The reports of all units: the table, their narratives and their vectors in the order of the table."""

    table: pd.DataFrame  # mdr_report_key, day_received, event_type, text
    narratives: dict[str, list[tuple[int, str]]]  # mdr_report_key -> (day visible, narrative), oldest first
    vectors: np.ndarray


class Screen:
    """The embeddings on the GPU, used by one thread at a time."""

    def __init__(self, tune: ModuleType, limits: dict[str, float]) -> None:
        """Load the tuned embeddings."""
        self.tune, self.limits, self.lock = tune, limits, threading.Lock()
        self.model = tune.Encoder(str(EXPLORATORY / "tuned" / "embedder")).cuda().eval()

    def vectors_of(self, texts: list[str]) -> np.ndarray:
        """Unit-length vectors of problems."""
        with self.lock:
            return self.tune.normal_vectors(self.model, texts)

    def covered(self, reports: np.ndarray, problems: np.ndarray) -> np.ndarray:
        """Whether a listed problem covers each report."""
        if not len(problems) or not len(reports):
            return np.zeros(len(reports), dtype=bool)
        with self.lock, torch.no_grad():
            likeness = on_gpu(reports) @ on_gpu(problems).T
            return (likeness.max(1).values >= self.limits["covered"]).cpu().numpy()

    def examples(self, reports: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Positions of at most BATCH_SIZE reports that stand for the most reports, the largest group first.

        When every report is stood for, the picking starts again, so large groups get further examples.
        """
        if len(reports) <= BATCH_SIZE:
            return np.arange(len(reports))
        pool = np.arange(len(reports))
        if len(pool) > MAX_STANDINS:
            pool = np.sort(rng.choice(pool, MAX_STANDINS, replace=False))
        with self.lock, torch.no_grad():
            alike = (on_gpu(reports[pool]) @ on_gpu(reports).T) >= self.limits["alike"]
            alike[torch.arange(len(pool)), torch.tensor(pool)] = True
            free = torch.ones(len(reports), dtype=torch.bool, device="cuda")
            unused = torch.ones(len(pool), dtype=torch.bool, device="cuda")
            chosen: list[int] = []
            while len(chosen) < BATCH_SIZE:
                stands_for = (alike & free).sum(1) * unused
                best = int(stands_for.argmax())
                if stands_for[best] == 0:
                    free[:] = True
                    stands_for = alike.sum(1) * unused
                    best = int(stands_for.argmax())
                chosen.append(best)
                unused[best] = False
                free &= ~alike[best]
        return np.sort(pool[chosen])


# ---------------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------------


def load_script(name: str, file: str) -> ModuleType:
    """A numbered script as a module (its name cannot be imported directly)."""
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def on_gpu(vectors: np.ndarray) -> torch.Tensor:
    """The vectors on the GPU in half precision."""
    return torch.from_numpy(np.asarray(vectors, dtype=np.float16)).cuda()


# ---------------------------------------------------------------------------------------------------------------------
# Step limits
# ---------------------------------------------------------------------------------------------------------------------


def best_limit(likeness: list[np.ndarray], together: list[np.ndarray]) -> tuple[float, float, float]:
    """The cosine with the highest sum of sensitivity and specificity, and these two."""
    false_rate, true_rate, limits = roc_curve(np.concatenate(together), np.concatenate(likeness))
    best = int(np.argmax(true_rate - false_rate))
    return float(limits[best]), float(true_rate[best]), float(1 - false_rate[best])


def find_limits() -> None:
    """Read both limits off the batch lists of the training years."""
    found: dict[str, list[float]] = {"covered": [], "alike": []}
    for year in CALIBRATION_YEARS:
        os.environ["EXPLAIN_YEARS"] = str(year)
        explain = load_script(f"explain_{year}", "96_explain.py")
        inputs = pd.read_parquet(explain.INPUTS).set_index("unit_id")
        scored = EXPLORATORY / f"scored_{year}"
        with np.load(scored / "report_vectors.npz") as stored:
            row_of = {key: row for row, key in enumerate(zip(stored["unit_id"], stored["label"]))}
            report_vectors = stored["vectors"].astype(np.float32)
        texts = pd.read_parquet(scored / "candidate_texts.parquet", columns=["device", "statement"])
        text_row = {key: row for row, key in enumerate(zip(texts.device, texts.statement))}
        text_vectors = np.load(scored / "candidate_texts.npy")
        lists = explain.load_texts()
        rng = np.random.default_rng(year)
        values: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {"covered": ([], []), "alike": ([], [])}
        batches = pd.read_parquet(explain.BATCHES, columns=["unit_id", "batch", "report_keys"])
        for unit_id, batch, keys in zip(batches.unit_id, batches.batch, batches.report_keys):
            problems = lists[("B", explain.batch_key(unit_id, batch))]
            labels = [label for label in json.loads(keys) if (unit_id, label) in row_of]
            if not problems or len(labels) < 2:
                continue
            device = inputs.device_name[unit_id]
            reports = report_vectors[[row_of[(unit_id, label)] for label in labels]]
            statements = text_vectors[[text_row[(device, problem["problem"])] for problem in problems]]
            cited = np.array([[label in problem["reports"] for label in labels] for problem in problems])
            values["covered"][0].append((statements @ reports.T).ravel())
            values["covered"][1].append(cited.ravel())
            some = np.flatnonzero(cited.any(0))
            if len(some) > 1:
                a, b = rng.choice(some, (2, PAIRS_PER_BATCH))
                a, b = a[a != b], b[a != b]
                values["alike"][0].append((reports[a] * reports[b]).sum(1))
                values["alike"][1].append((cited[:, a] & cited[:, b]).any(0))
        for name, (likeness, together) in values.items():
            limit, sensitivity, specificity = best_limit(likeness, together)
            found[name].append(limit)
            print(f"{year} {name}: {limit:.3f} (sensitivity {sensitivity:.2f}, specificity {specificity:.2f})")
    limits = {name: float(np.median(of_years)) for name, of_years in found.items()}
    LIMITS.write_text(json.dumps(limits))
    print(f"limits {limits}")


# ---------------------------------------------------------------------------------------------------------------------
# Step embed
# ---------------------------------------------------------------------------------------------------------------------


def embed_reports() -> None:
    """Write text, narratives and vector of every report of the units in the 36 months before their list dates."""
    explain, tune = load_script("explain", "96_explain.py"), load_script("tune", "98_tune_ranker.py")
    SCREENED.mkdir(parents=True, exist_ok=True)
    units = pd.read_parquet(explain.UNITS)
    list_days = [mi_to_day(mi) for mi in units.list_mi]
    reports = explain.candidate_reports(
        explain.boxes_of_entries(units), min(list_days) - BLOCKS[-1][1], max(list_days)
    ).drop_duplicates(["mdr_report_key", *explain.BOX])
    tables, narratives = [], []
    for shard, of_shard in reports.groupby("shard"):
        texts = pd.read_parquet(PRED / "texts" / str(shard))
        firm_of = of_shard.drop_duplicates("mdr_report_key").set_index("mdr_report_key").mfr_n
        texts = texts[texts.mdr_report_key.isin(firm_of.index)].sort_values("seq")
        firms = texts.mdr_report_key.map(firm_of)
        texts["text"] = [explain.shown_text(str(text), str(firm)) for text, firm in zip(texts.text, firms)]
        first = texts[texts.kind == "desc"].drop_duplicates("mdr_report_key")
        first = first[["mdr_report_key", "text"]].rename(columns={"text": "description"})
        tables.append(of_shard.merge(first, on="mdr_report_key"))
        narratives.append(texts[texts.kind == "mfr"][["mdr_report_key", "day", "text"]])
    table = pd.concat(tables, ignore_index=True)
    table = table[table.description != ""].reset_index(drop=True)
    pd.concat(narratives, ignore_index=True).to_parquet(NARRATIVES, index=False)
    table[["mdr_report_key", "day_received", "event_type", *explain.BOX, "description"]].to_parquet(
        REPORTS, index=False
    )
    print(f"reports {len(table):,}", flush=True)
    model = tune.Encoder(str(EXPLORATORY / "tuned" / "embedder")).cuda().eval()
    order = np.argsort(-table.description.str.len().to_numpy(), kind="stable")  # like lengths together
    vectors = np.lib.format.open_memmap(VECTORS, "w+", np.float16, (len(table), model.body.config.hidden_size))
    descriptions, started = table.description.to_numpy(), time.time()
    for start in range(0, len(order), EMBED_CHUNK):
        rows = order[start : start + EMBED_CHUNK]
        vectors[rows] = tune.normal_vectors(model, list(descriptions[rows]), tune.MAX_TOKENS)
        print(f"  {start + len(rows):,} reports, {(time.time() - started) / 60:.0f} min", flush=True)
    vectors.flush()
    print("EMBEDDED", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Step read
# ---------------------------------------------------------------------------------------------------------------------


def load_reports() -> Reports:
    """The reports written by the step embed."""
    table = pd.read_parquet(REPORTS)
    stored = pd.read_parquet(NARRATIVES).sort_values("day", kind="stable")
    narratives: dict[str, list[tuple[int, str]]] = {}
    for key, day, text in zip(stored.mdr_report_key, stored.day, stored.text):
        narratives.setdefault(key, []).append((int(day), text))
    return Reports(table, narratives, np.load(VECTORS, mmap_mode="r"))


def unit_rows_of_reports(explain: ModuleType, table: pd.DataFrame) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
    """Every unit with the rows of its reports of the 36 months before the list date, newest first."""
    inputs, units = pd.read_parquet(explain.INPUTS), pd.read_parquet(explain.UNITS)
    boxes = explain.boxes_of_entries(units)
    numbered = table[[*explain.BOX, "day_received", "mdr_report_key"]].assign(row=np.arange(len(table)))
    for year in sorted(inputs.cohort.unique()):
        of_entry = numbered.merge(boxes[boxes.cohort == year], on=explain.BOX)
        of_entry = of_entry.sort_values(["day_received", "mdr_report_key"], ascending=False)
        of_entry = of_entry.drop_duplicates(["entry", "mdr_report_key"])  # a report can name two devices of an entry
        reports_of = {entry: rows for entry, rows in of_entry.groupby("entry")}
        for unit in explain.unit_rows(inputs[inputs.cohort == year]):
            reports, list_day = reports_of.get(unit["entry"]), mi_to_day(int(unit["list_mi"]))
            if reports is None:
                yield unit, np.array([], dtype=int)
                continue
            days = reports.day_received.to_numpy()
            yield unit, reports.row.to_numpy()[(days < list_day) & (days >= list_day - BLOCKS[-1][1])]


def batch_prompt(
    explain: ModuleType, unit: dict[str, Any], reports: Reports, rows: np.ndarray, labels: list[str]
) -> str:
    """The prompt of the text B of 96_explain.py for the picked reports."""
    list_day, shown = mi_to_day(int(unit["list_mi"])), []
    of_batch = reports.table.iloc[rows]
    for label, key, day, event_type, text in zip(
        labels, of_batch.mdr_report_key, of_batch.day_received, of_batch.event_type, of_batch.description
    ):
        lines = [f"{label} | received {explain.month_name(day_to_mi(int(day)))} | {event_type or 'type not given'}"]
        lines.append("EVENT: " + text)
        visible = [narrative for seen, narrative in reports.narratives.get(key, []) if seen < list_day]
        if visible and visible[-1]:
            lines.append("MANUFACTURER: " + visible[-1])
        shown.append("\n".join(lines))
    device = f"DEVICE TYPE (FDA product code name): {unit['device_name']}"
    return f"{explain.INTRO['B']}\n\n{device}\n\nREPORTS:\n\n" + "\n\n".join(shown) + f"\n\n{explain.TASK['B']}"


def read_unit(
    explain: ModuleType, screen: Screen, reports: Reports, unit: dict[str, Any], rows: np.ndarray, key: str
) -> dict[str, Any] | None:
    """Read one unit until nothing new comes; None if a call failed.

    Returns:
        unit_id, blocks (per block: reports, covered at the end, ended (why), batches with their problems and the
        report keys behind the labels).
    """
    vectors = (
        np.asarray(reports.vectors[np.sort(rows)])[np.argsort(np.argsort(rows))] if len(rows) else np.empty((0, 1))
    )
    age = mi_to_day(int(unit["list_mi"])) - reports.table.day_received.to_numpy()[rows]
    keys = reports.table.mdr_report_key.to_numpy()[rows]
    rng = np.random.default_rng(explain.seed_of(unit["unit_id"]))
    listed = np.empty((0, vectors.shape[1]), dtype=np.float32)
    blocks = []
    for newest, oldest in BLOCKS:
        block = np.flatnonzero((age > newest) & (age <= oldest))
        unread = np.ones(len(block), dtype=bool)
        batches: list[dict[str, Any]] = []
        ended = "safety limit"
        while len(batches) < MAX_BATCHES:
            open_rows = np.flatnonzero(unread & ~screen.covered(vectors[block], listed))
            if not len(open_rows):
                ended = "all covered or read"
                break
            picked = open_rows[screen.examples(vectors[block[open_rows]], rng)]
            unread[picked] = False
            positions = block[picked]
            labels = [f"R{position + 1}" for position in positions]
            prompt = batch_prompt(explain, unit, reports, rows[positions], labels)
            problems = None
            for attempt in range(explain.ATTEMPTS):
                content = explain.chat(explain.WRITER, prompt, explain.BATCH_MAX_TOKENS, key)
                problems = explain.parse_problems(content, explain.MAX_BATCH_PROBLEMS) if content else None
                if problems is not None:
                    break
                time.sleep(5 * (attempt + 1))
            if problems is None:
                return None
            batches.append({"report_keys": dict(zip(labels, keys[positions])), "problems": problems})
            n_new = 0
            if problems:
                for vector in screen.vectors_of([problem["problem"] for problem in problems]):
                    if not len(listed) or float((listed @ vector).max()) < NEW_LIMIT:
                        listed = np.vstack([listed, vector[None, :]])
                        n_new += 1
            if n_new == 0:
                ended = "nothing new"
                break
        n_covered = int(screen.covered(vectors[block], listed).sum())
        blocks.append({"reports": len(block), "covered": n_covered, "ended": ended, "batches": batches})
    return {"unit_id": unit["unit_id"], "blocks": blocks}


def read_all(workers: int) -> None:
    """Read every unit that is not in the texts file yet."""
    explain, tune = load_script("explain", "96_explain.py"), load_script("tune", "98_tune_ranker.py")
    reports, key = load_reports(), explain.load_key()
    screen = Screen(tune, json.loads(LIMITS.read_text()))
    done = {row["unit_id"] for row in explain.read_jsonl(TEXTS)}
    todo = [(unit, rows) for unit, rows in unit_rows_of_reports(explain, reports.table) if unit["unit_id"] not in done]
    todo.sort(key=lambda item: -len(item[1]))  # the large units first, so that the end does not wait for one of them
    print(f"units to read {len(todo):,}, done {len(done):,}", flush=True)
    n_done = n_failed = n_batches = 0
    started = time.time()
    with open(TEXTS, "a") as out, ThreadPoolExecutor(workers) as executor:
        jobs = [executor.submit(read_unit, explain, screen, reports, unit, rows, key) for unit, rows in todo]
        for job in as_completed(jobs):
            result = job.result()
            if result is None:
                n_failed += 1
                continue
            out.write(json.dumps(result) + "\n")
            out.flush()
            n_done += 1
            n_batches += sum(len(block["batches"]) for block in result["blocks"])
            if n_done % PROGRESS_EVERY == 0:
                minutes = (time.time() - started) / 60
                print(f"units {n_done:,}, failed {n_failed}, batches {n_batches:,}, {minutes:.0f} min", flush=True)
    print(f"DONE units {n_done:,}, failed {n_failed}, batches {n_batches:,}", flush=True)


def main() -> None:
    """Run the step named by the first argument."""
    match sys.argv[1:]:
        case ["limits"]:
            find_limits()
        case ["embed"]:
            embed_reports()
        case ["read", *workers]:
            read_all(int(workers[0]) if workers else DEFAULT_WORKERS)
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    main()
