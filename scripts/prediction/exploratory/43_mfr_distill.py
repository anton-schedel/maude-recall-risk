"""EXPLORATORY (step A2/A3, server GPU): distil the LLM reading of manufacturer narratives into a small model, then
score every manufacturer narrative up to 2020 (report stream from 2013-01).

Labels (Qwen on mfr_label_sample.parquet, 36_mfr_llm_labels.py -> mfr_llm_labels.jsonl): evaluated, confirmed defect,
confirmed defect with a named cause (design / manufacturing / software / labeling), manufacturing cause, beyond this
unit, corrective action. Model: all-MiniLM-L6-v2 encoder + 6 sigmoid outputs, 256 tokens, 3 epochs; 10% of the DEVICES
held out (no device in both) for the check (AUC per label against the LLM answers).

Then scores mfr_all.parquet (44_...) -> mfr_scores.parquet (mdr_report_key, firm_key, product_code, mi, p_<label>).

Usage: nice -n 19 .venv-gpu/bin/python scripts/prediction/exploratory/43_mfr_distill.py
       BASE=<model name> takes another encoder; SMOKE=1 trains one epoch and writes nothing
"""

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

type Encoder = Any  # the Hugging Face model; its classes are not typed precisely enough to name
type Tokenizer = Any

ROOT = Path(__file__).resolve().parents[3]
EXPLORATORY = ROOT / "data" / "prediction" / "exploratory"
# e.g. BASE=roberta-base if MiniLM reads too coarsely
BASE = os.environ.get("BASE", "sentence-transformers/all-MiniLM-L6-v2")
SMOKE = bool(os.environ.get("SMOKE"))  # a short test run: one epoch, nothing is written
LABELS = ["evaluated", "confirmed", "confirmed_cause", "manufacturing", "beyond", "action"]
ANSWER_COLUMNS = ["item_id", "ev", "finding", "cause", "beyond_unit", "act"]  # one line of mfr_llm_labels.jsonl
NAMED_CAUSES = ["DESIGN", "MANUFACTURING", "SOFTWARE", "LABELING"]
BOX = ["firm_key", "product_code"]
HELD_OUT_SHARE = 10  # one in this many devices is held out for the check
MAX_TOKENS = 256
TRAIN_BATCH = 64
PREDICT_BATCH = 256
EPOCHS = 1 if SMOKE else 3
LEARNING_RATE = 5e-5
SCORE_CHUNK = 200_000  # narratives scored per chunk of mfr_all.parquet


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve of the scores against the 0/1 labels."""
    return float(cast(float, roc_auc_score(labels, scores)))


def load_labelled() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(labelled narratives, their 0/1 labels in the order of LABELS, mask of the held-out devices)."""
    sample = pd.read_parquet(EXPLORATORY / "mfr_label_sample.parquet")
    with open(EXPLORATORY / "mfr_llm_labels.jsonl") as lines:
        answers = pd.DataFrame([json.loads(line) for line in lines], columns=ANSWER_COLUMNS).drop_duplicates("item_id")
    labelled = sample.merge(answers, on="item_id")
    confirmed = labelled.finding.eq("CONFIRMED_DEFECT")
    labels = np.stack(
        [
            labelled.ev.eq("EVALUATED"),
            confirmed,
            confirmed & labelled.cause.isin(NAMED_CAUSES),
            labelled.cause.eq("MANUFACTURING"),
            labelled.beyond_unit.eq("YES"),
            labelled.act.eq("YES"),
        ],
        1,
    ).astype(np.float32)
    # 10% of the devices are held out, so that no device is in both parts
    boxes = labelled[BOX].drop_duplicates().sample(frac=1, random_state=0)
    held_out_boxes = set(map(tuple, boxes.head(len(boxes) // HELD_OUT_SHARE).values))
    held_out = np.array([box in held_out_boxes for box in zip(labelled.firm_key, labelled.product_code)])
    return labelled, labels, held_out


def batches(
    tokenizer: Tokenizer,
    texts: list[str],
    labels: np.ndarray | None = None,
    size: int = TRAIN_BATCH,
    shuffle: bool = False,
) -> Iterator[tuple[Any, torch.Tensor | None]]:
    """Tokenised batches of the texts on the GPU, with their labels if given; `shuffle` uses a fixed order."""
    order = np.random.default_rng(0).permutation(len(texts)) if shuffle else np.arange(len(texts))
    for start in range(0, len(texts), size):
        rows = order[start : start + size]
        encoded = tokenizer(
            [texts[row] for row in rows], truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt"
        ).to("cuda")
        yield encoded, (torch.tensor(labels[rows]).cuda() if labels is not None else None)


def predict(model: Encoder, tokenizer: Tokenizer, texts: list[str], size: int = PREDICT_BATCH) -> np.ndarray:
    """Probability of every label for every text."""
    model.eval()
    probabilities = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for encoded, _ in batches(tokenizer, texts, size=size):
            probabilities.append(torch.sigmoid(model(**encoded).logits.float()).cpu().numpy())
    return np.concatenate(probabilities)


def train(
    model: Encoder, tokenizer: Tokenizer, labelled: pd.DataFrame, labels: np.ndarray, held_out: np.ndarray
) -> np.ndarray:
    """Train on the devices that are not held out and print the check AUC after every epoch.

    Returns the predictions for the held-out narratives after the last epoch.
    """
    train_texts, train_labels = labelled.text[~held_out].tolist(), labels[~held_out]
    held_out_texts = labelled.text[held_out].tolist()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    steps = EPOCHS * ((len(train_texts) + TRAIN_BATCH - 1) // TRAIN_BATCH)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LEARNING_RATE, total_steps=steps, pct_start=0.06)
    scaler = torch.cuda.amp.GradScaler()
    predicted = np.empty((0, len(LABELS)))
    for epoch in range(EPOCHS):
        model.train()
        for encoded, batch_labels in batches(tokenizer, train_texts, train_labels, shuffle=True):
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    model(**encoded).logits.float(), cast(torch.Tensor, batch_labels)
                )
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
        predicted = predict(model, tokenizer, held_out_texts)
        print(
            f"epoch {epoch + 1}: check AUC "
            + ", ".join(
                f"{label} {auc(labels[held_out][:, i], predicted[:, i]):.3f}" for i, label in enumerate(LABELS)
            ),
            flush=True,
        )
    return predicted


def check_summary(labels: np.ndarray, predicted: np.ndarray) -> dict[str, dict[str, float]]:
    """Per label: AUC against the LLM answers, the rate of the LLM and the rate of the model at 0.5."""
    return {
        label: {
            "auc": round(auc(labels[:, i], predicted[:, i]), 4),
            "llm_rate": round(float(labels[:, i].mean()), 4),
            "model_rate_at_0.5": round(float((predicted[:, i] >= 0.5).mean()), 4),
        }
        for i, label in enumerate(LABELS)
    }


def score_all(model: Encoder, tokenizer: Tokenizer) -> None:
    """Score every manufacturer narrative up to 2020 (report stream from 2013-01) and write mfr_scores.parquet."""
    narratives = pq.ParquetFile(EXPLORATORY / "mfr_all.parquet")
    scored = []
    for chunk in narratives.iter_batches(batch_size=SCORE_CHUNK):
        frame = chunk.to_pandas()
        probabilities = predict(model, tokenizer, frame.text.tolist())
        scores = frame[["mdr_report_key", *BOX, "mi"]].copy()
        for i, label in enumerate(LABELS):
            scores["p_" + label] = probabilities[:, i].astype(np.float16)
        scored.append(scores)
        print(f"scored {sum(len(part) for part in scored):,}", flush=True)
    pd.concat(scored).to_parquet(EXPLORATORY / "mfr_scores.parquet", index=False)


def main() -> None:
    """Train the reader on the LLM labels, check it on the held-out devices, save it and score every narrative."""
    torch.manual_seed(0)
    labelled, labels, held_out = load_labelled()
    print(
        f"labelled {len(labelled):,}; train {(~held_out).sum():,}, check {held_out.sum():,}; label rates "
        + ", ".join(f"{label} {labels[:, i].mean():.1%}" for i, label in enumerate(LABELS)),
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(LABELS), problem_type="multi_label_classification"
    ).cuda()
    predicted = train(model, tokenizer, labelled, labels, held_out)
    summary = check_summary(labels[held_out], predicted)
    if SMOKE:
        sys.exit(0)
    (EXPLORATORY / "mfr_distill_check.json").write_text(json.dumps(summary, indent=1))
    model.save_pretrained(EXPLORATORY / "mfr_reader")
    tokenizer.save_pretrained(EXPLORATORY / "mfr_reader")
    print(json.dumps(summary, indent=1), flush=True)
    score_all(model, tokenizer)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
