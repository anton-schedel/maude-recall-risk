"""Tune a reranker and embeddings that choose the problem of a listed device (baselines section 91). Needs a GPU.

Both models learn from the verdicts of the linking judges on recalls that were public before 2017. The reranker reads
the device type and one report, never the recall, and says how much the report looks like one that precedes a recall.

Steps (first argument):
  rank <seed>   tune the reranker                       -> tuned/ranker_<seed>/
  embed         tune the embeddings                     -> tuned/embedder/
  score         score reports and statements of 96      -> tuned/report_scores.parquet, tuned/statement_scores.parquet,
                                                           tuned/vectors_<tuned|plain>.npz
  candidates    score and vector of every candidate reason (section 92) -> tuned/candidate_texts.parquet and .npy
  reports       vectors of the reports by the tuned embeddings (section 92) -> tuned/report_vectors.npz

Usage: python 98_tune_ranker.py <step> [seed] [quick]     (quick: a few steps only, to test the code)
"""

import json
import os
import re
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[3]

# ---------------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------------

BASE_MODEL = "BAAI/bge-base-en-v1.5"
EXPLORATORY = ROOT / "data" / "prediction" / "exploratory"
BENCH_DIR = EXPLORATORY / "bench"
# TUNE_BEFORE=2015 learns only from recalls public before 2015 and writes to tuned_2015 (training units of section 92)
BEFORE_YEAR = int(os.environ.get("TUNE_BEFORE", "2017"))
TUNED = EXPLORATORY / ("tuned" if BEFORE_YEAR == 2017 else f"tuned_{BEFORE_YEAR}")
PAIRS = EXPLORATORY / "matcher_pairs.parquet"
CANDIDATE_ROWS = ROOT / "data" / "linking" / "candidates"  # index_rows_core_<t1t3|t4>.csv.gz: every judged report
RECALLS = ROOT / "data" / "prediction" / "recalls.parquet"
PRODUCT_CODES = ROOT / "data" / "linking" / "product_code_classification.csv"
# EXPLAIN_YEARS=2016 scores the units of that year (section 92) and writes to scored_2016
YEARS = "".join(f"_{year}" for year in os.environ.get("EXPLAIN_YEARS", "").split())
SCORED = EXPLORATORY / f"scored{YEARS}" if YEARS else TUNED
BATCHES = BENCH_DIR / f"explain{YEARS}_batches.parquet"
INPUTS = BENCH_DIR / f"explain{YEARS}_inputs.parquet"
TEXTS = BENCH_DIR / f"explain{YEARS}_texts__gemma_4_31b_it.jsonl"
RECALL_CANDIDATES = BENCH_DIR / f"reason{YEARS}_recalls.parquet"
SCREEN_TEXTS = BENCH_DIR / f"screen{YEARS}_texts.jsonl"  # the problems of 102_screen_reports.py, if they are written
SEEDS = (0, 1, 2)
MAX_TOKENS = 256
REASON_TOKENS = 128
NEGATIVES = 7
MAX_POSITIVES = 32  # matching reports per recall and epoch
HELD_OUT_SHARE = 0.1  # of the product codes
RANK_EPOCHS, RANK_GROUPS = 3, 6  # groups (one matching and NEGATIVES other reports) per step
EMBED_EPOCHS, EMBED_BATCH = 2, 32
LEARNING_RATE = 2e-5
SCALE = 20.0  # cosine scale of the contrastive loss
SCORE_BATCH = 256
QUICK_STEPS = 15
PROGRESS_EVERY = 200
REPORT = re.compile(r"^(R\d+) \| received .*?(?=^R\d+ \| received |\Z)", re.MULTILINE | re.DOTALL)


# ---------------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------------


class Encoder(nn.Module):
    """The text model with the first token as the text vector and a linear score on top."""

    def __init__(self, source: str) -> None:
        """Load the text model from the hub or from a folder; the score layer starts at random."""
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.body = AutoModel.from_pretrained(source)
        self.score = nn.Linear(self.body.config.hidden_size, 1)

    def vectors(self, texts: list[str], max_tokens: int = MAX_TOKENS) -> Tensor:
        """One vector per text."""
        tokens = self.tokenizer(texts, truncation=True, max_length=max_tokens, padding=True, return_tensors="pt")
        return self.body(**tokens.to("cuda")).last_hidden_state[:, 0]

    def scores(self, texts: list[str]) -> Tensor:
        """One score per text."""
        return self.score(self.vectors(texts)).squeeze(-1)

    def save(self, folder: Path) -> None:
        """Write the model to a folder."""
        folder.mkdir(parents=True, exist_ok=True)
        self.body.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)
        torch.save(self.score.state_dict(), folder / "score.pt")


def load_encoder(folder: Path) -> Encoder:
    """A model written by Encoder.save."""
    model = Encoder(str(folder))
    model.score.load_state_dict(torch.load(folder / "score.pt", weights_only=True))
    return model.cuda().eval()


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------


def device_names() -> dict[str, str]:
    """FDA's name of every product code."""
    names = pd.read_csv(PRODUCT_CODES, dtype=str, keep_default_na=False)
    return dict(zip(names.product_code, names.device_name))


def with_device(device: str, text: str) -> str:
    """What the reranker reads."""
    return f"{device}. {text}"


def training_pairs() -> pd.DataFrame:
    """The judged pairs of the recalls before 2017.

    Returns:
        res_event_number, text_a (report), text_b (recall reason), label, device, held_out (its product code is kept
        for the check).
    """
    pairs = pd.read_parquet(PAIRS)
    recalls = pd.read_parquet(RECALLS, columns=["res_event_number", "day_public"])
    public = recalls.res_event_number[recalls.day_public < date(BEFORE_YEAR, 1, 1).toordinal()]
    pairs = pairs[(pairs.split == "train") & pairs.res_event_number.isin(set(public))].reset_index(drop=True)
    code_of = pd.concat(
        [
            pd.read_csv(path, dtype=str, keep_default_na=False, usecols=["mdr_report_key", "product_code"])
            for path in sorted(CANDIDATE_ROWS.glob("index_rows_core_*.csv.gz"))
        ]
    ).drop_duplicates("mdr_report_key")
    pairs = pairs.merge(code_of, on="mdr_report_key", how="left")
    if pairs.product_code.isna().any():
        sys.exit(f"{int(pairs.product_code.isna().sum()):,} training reports have no product code")
    names = device_names()
    pairs["device"] = [names.get(str(code), "Medical device") for code in pairs.product_code]
    last_day = recalls.day_public[recalls.res_event_number.isin(set(pairs.res_event_number))].max()
    if pd.Timestamp.fromordinal(int(last_day)).year >= BEFORE_YEAR:
        sys.exit("a training recall was made public too late")
    main_code = pairs.groupby("res_event_number").product_code.agg(lambda codes: codes.mode().iloc[0])
    codes = np.sort(main_code.unique())
    held_out = set(np.random.default_rng(0).choice(codes, int(len(codes) * HELD_OUT_SHARE), replace=False))
    pairs["held_out"] = pairs.res_event_number.map(main_code).isin(held_out)
    return pairs


def recall_groups(pairs: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per recall the rows of its matching and of its unrelated reports, recalls without both left out."""
    groups: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for event, of_event in pairs.groupby("res_event_number"):
        same, other = of_event.index[of_event.label == 1], of_event.index[of_event.label == 0]
        if len(same) and len(other):
            groups[str(event)] = (same.to_numpy(), other.to_numpy())
    return groups


def draw_groups(groups: dict[str, tuple[np.ndarray, np.ndarray]], rng: np.random.Generator) -> np.ndarray:
    """One epoch: rows of (matching report, NEGATIVES unrelated reports of the same recall), shuffled."""
    rows = []
    for same, other in groups.values():
        for positive in rng.permutation(same)[:MAX_POSITIVES]:
            rows.append([positive, *rng.choice(other, NEGATIVES, replace=len(other) < NEGATIVES)])
    return rng.permutation(np.array(rows))


# ---------------------------------------------------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------------------------------------------------


def score_texts(model: Encoder, texts: list[str]) -> np.ndarray:
    """The score of every text, long texts first so that a memory problem shows at once."""
    order = np.argsort([-len(text) for text in texts])
    scores = np.zeros(len(texts), dtype=np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(order), SCORE_BATCH):
            rows = order[start : start + SCORE_BATCH]
            scores[rows] = model.scores([texts[row] for row in rows]).float().cpu().numpy()
    return scores


def area_inside_recalls(model: Encoder, pairs: pd.DataFrame) -> float:
    """Mean share of (matching, unrelated) report pairs of one recall in the right order."""
    held = pairs[pairs.held_out].reset_index(drop=True)
    held = held.groupby(["res_event_number", "label"]).head(100).reset_index(drop=True)
    scores = score_texts(model, [with_device(device, text) for device, text in zip(held.device, held.text_a)])
    areas = []
    for same, other in recall_groups(held).values():
        above = scores[same][:, None] - scores[other][None, :]
        areas.append(float((above > 0).mean() + 0.5 * (above == 0).mean()))
    return float(np.mean(areas))


def optimizer_steps(model: Encoder, n_steps: int) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """AdamW with a warm-up over a tenth of the steps."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    return optimizer, get_linear_schedule_with_warmup(optimizer, n_steps // 10, n_steps)


def take_step(
    model: Encoder, loss: Tensor, optimizer: torch.optim.Optimizer, schedule: torch.optim.lr_scheduler.LRScheduler
) -> None:
    """One update of the weights."""
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    schedule.step()
    optimizer.zero_grad()


def tune_ranker(seed: int, quick: bool) -> None:
    """Tune the reranker with one seed and print its check on the held-out recalls."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pairs = training_pairs()
    texts = [with_device(device, text) for device, text in zip(pairs.device, pairs.text_a)]
    groups = recall_groups(pairs[~pairs.held_out])
    epochs = [draw_groups(groups, rng) for _ in range(RANK_EPOCHS)]
    steps = [rows for epoch in epochs for rows in np.array_split(epoch, max(1, len(epoch) // RANK_GROUPS))]
    steps = steps[:QUICK_STEPS] if quick else steps
    model = Encoder(BASE_MODEL).cuda()
    print(
        f"reranker {seed}: recalls {len(groups):,}, held out {pairs[pairs.held_out].res_event_number.nunique()}, "
        f"steps {len(steps):,}; area before {area_inside_recalls(model.eval(), pairs):.3f}",
        flush=True,
    )
    model.train()
    optimizer, schedule = optimizer_steps(model, len(steps))
    started, losses = time.time(), []
    for number, rows in enumerate(steps, start=1):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = model.scores([texts[row] for row in rows.ravel()]).float().view(len(rows), -1)
        loss = functional.cross_entropy(scores, torch.zeros(len(rows), dtype=torch.long, device="cuda"))
        take_step(model, loss, optimizer, schedule)
        losses.append(loss.item())
        if number % PROGRESS_EVERY == 0 or number == len(steps):
            left = (time.time() - started) / number * (len(steps) - number) / 60
            print(f"  step {number:,}: loss {np.mean(losses[-PROGRESS_EVERY:]):.3f}, {left:.0f} min left", flush=True)
    print(f"reranker {seed}: area after {area_inside_recalls(model.eval(), pairs):.3f}", flush=True)
    model.save(TUNED / f"ranker_{seed}")


def tune_embedder(quick: bool) -> None:
    """Tune the embeddings: the reason of a recall next to the reports of its problem."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    pairs = training_pairs()
    groups = recall_groups(pairs[~pairs.held_out])
    report, reason, event = pairs.text_a.to_numpy(), pairs.text_b.to_numpy(), pairs.res_event_number.to_numpy()
    steps = []
    for _ in range(EMBED_EPOCHS):
        rows = draw_groups(groups, rng)[:, :2]
        steps += np.array_split(rows, max(1, len(rows) // EMBED_BATCH))
    steps = steps[:QUICK_STEPS] if quick else steps
    model = Encoder(BASE_MODEL).cuda().train()
    optimizer, schedule = optimizer_steps(model, len(steps))
    for number, rows in enumerate(steps, start=1):
        shown = np.concatenate([rows[:, 0], rows[:, 1]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            of_reports = functional.normalize(model.vectors(list(report[shown])).float(), dim=-1)
            of_reasons = functional.normalize(model.vectors(list(reason[rows[:, 0]]), REASON_TOKENS).float(), dim=-1)
        likeness = of_reasons @ of_reports.T * SCALE
        # another matching report of the same recall is not a wrong answer
        same_event = event[rows[:, 0]][:, None] == event[rows[:, 0]][None, :]
        np.fill_diagonal(same_event, False)
        hidden = np.concatenate([same_event, np.zeros_like(same_event)], axis=1)
        likeness = likeness.masked_fill(torch.tensor(hidden, device="cuda"), -1e4)
        take_step(
            model, functional.cross_entropy(likeness, torch.arange(len(rows), device="cuda")), optimizer, schedule
        )
        if number % PROGRESS_EVERY == 0 or number == len(steps):
            print(f"  embeddings step {number:,} of {len(steps):,}", flush=True)
    model.save(TUNED / "embedder")


# ---------------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------------


def shown_reports() -> pd.DataFrame:
    """Every report of the batch lists with an event description: unit_id, label, text."""
    rows = []
    batches = pd.read_parquet(BATCHES, columns=["unit_id", "reports"])
    for unit_id, block in zip(batches.unit_id, batches.reports):
        for match in REPORT.finditer(block):
            event = match.group(0).partition("EVENT: ")[2].partition("\nMANUFACTURER: ")[0].strip()
            if event:
                rows.append((unit_id, match.group(1), event))
    return pd.DataFrame(rows, columns=["unit_id", "label", "text"])


def normal_vectors(model: Encoder, texts: list[str], max_tokens: int = REASON_TOKENS) -> np.ndarray:
    """Unit-length vectors of the texts."""
    parts = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(texts), SCORE_BATCH):
            vectors = model.vectors(texts[start : start + SCORE_BATCH], max_tokens).float()
            parts.append(functional.normalize(vectors, dim=-1).cpu().numpy())
    return np.concatenate(parts).astype(np.float32)


def score_all(quick: bool) -> None:
    """Score the reports and statements of the units and write the vectors of statements and recall reasons."""
    device_of = pd.read_parquet(INPUTS, columns=["unit_id", "device_name"]).set_index("unit_id").device_name.to_dict()
    reports = shown_reports()
    listed = [json.loads(line) for line in TEXTS.read_text().splitlines()]
    statements = pd.DataFrame(
        [
            (row["key"].rpartition("#")[0], problem["problem"])
            for row in listed
            if row["variant"] == "B"
            for problem in row["problems"]
        ],
        columns=["unit_id", "statement"],
    ).drop_duplicates(ignore_index=True)
    if quick:
        reports, statements = reports.head(2000), statements.head(500)
    print(f"reports {len(reports):,}, statements {len(statements):,}", flush=True)
    for seed in SEEDS[:1] if quick else SEEDS:
        model = load_encoder(TUNED / f"ranker_{seed}")
        for table, column in ((reports, "text"), (statements, "statement")):
            texts = [with_device(device_of[unit], text) for unit, text in zip(table.unit_id, table[column])]
            table[f"score_{seed}"] = score_texts(model, texts)
        del model
    reports.drop(columns="text").to_parquet(SCORED / "report_scores.parquet", index=False)
    statements.to_parquet(SCORED / "statement_scores.parquet", index=False)
    recalls = pd.read_parquet(RECALLS, columns=["res_event_number", "reason"])
    recalls = recalls.head(500) if quick else recalls
    for name, source in (("tuned", str(TUNED / "embedder")), ("plain", BASE_MODEL)):
        model = Encoder(source).cuda().eval()
        np.savez(
            SCORED / f"vectors_{name}.npz",
            statements=normal_vectors(model, list(statements.statement)),
            reasons=normal_vectors(model, [str(reason) for reason in recalls.reason]),
            events=recalls.res_event_number.to_numpy().astype(str),
        )
        del model


def write_candidate_vectors() -> None:
    """Score and embed every candidate of 100_reason_model.py: statements of the texts B, R, W, H and recall reasons."""
    device_of = pd.read_parquet(INPUTS, columns=["unit_id", "device_name"]).set_index("unit_id").device_name.to_dict()
    listed = [json.loads(line) for line in TEXTS.read_text().splitlines()]
    pairs = {
        (device_of[row["key"].partition("#")[0]], problem["problem"])
        for row in listed
        if row["variant"] in {"B", "R", "W", "H"}
        for problem in row["problems"]
    }
    screened = [json.loads(line) for line in SCREEN_TEXTS.read_text().splitlines()] if SCREEN_TEXTS.exists() else []
    pairs |= {
        (device_of[row["unit_id"]], problem["problem"])
        for row in screened
        for block in row["blocks"]
        for batch in block["batches"]
        for problem in batch["problems"]
    }
    recalls = pd.read_parquet(RECALL_CANDIDATES)
    pairs |= set(zip(recalls.unit_id.map(device_of), recalls.statement))
    table = pd.DataFrame(sorted(pairs), columns=["device", "statement"])
    for seed in SEEDS:
        texts = [with_device(device, text) for device, text in zip(table.device, table.statement)]
        table[f"score_{seed}"] = score_texts(load_encoder(TUNED / f"ranker_{seed}"), texts)
    vectors = normal_vectors(Encoder(str(TUNED / "embedder")).cuda().eval(), list(table.statement))
    np.save(SCORED / "candidate_texts.npy", vectors)
    table.to_parquet(SCORED / "candidate_texts.parquet", index=False)
    print(f"candidate texts {len(table):,}", flush=True)


def write_report_vectors(quick: bool) -> None:
    """Write the vector of every report of the units (half precision), with its unit and label."""
    reports = shown_reports()
    reports = reports.head(2000) if quick else reports
    order = np.argsort([-len(text) for text in reports.text])
    reports = reports.iloc[order].reset_index(drop=True)
    vectors = normal_vectors(Encoder(str(TUNED / "embedder")).cuda().eval(), list(reports.text), MAX_TOKENS)
    np.savez(
        SCORED / "report_vectors.npz",
        vectors=vectors.astype(np.float16),
        unit_id=reports.unit_id.to_numpy().astype(str),
        label=reports.label.to_numpy().astype(str),
    )
    print(f"vectors of {len(reports):,} reports", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main() -> None:
    """Run the step named by the first argument."""
    arguments = [argument for argument in sys.argv[1:] if argument != "quick"]
    quick = "quick" in sys.argv
    SCORED.mkdir(parents=True, exist_ok=True)
    match arguments:
        case ["rank", seed]:
            tune_ranker(int(seed), quick)
        case ["embed"]:
            tune_embedder(quick)
        case ["score"]:
            score_all(quick)
        case ["candidates"]:
            write_candidate_vectors()
        case ["reports"]:
            write_report_vectors(quick)
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    main()
