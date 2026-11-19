"""EXPLORATORY (P3 step 2, server GPU): fine-tune a bi-encoder "same problem" matcher (report narrative vs recall reason)
on the judge-labelled pairs from 26_matcher_trainset.py, then compare on the CHECK pairs (recalls 2018-2020, never
trained on): TF-IDF cosine, off-the-shelf MiniLM cosine, fine-tuned MiniLM cosine (ROC AUC, average precision).
Exit criterion fixed beforehand: continue P3 only if the fine-tuned AUC >= 0.80 and above the off-the-shelf model.
Run on the server with the separate GPU venv (the judge venv stays untouched):
  nice -n 19 .venv-gpu/bin/python scripts/prediction/exploratory/27_matcher_train.py
Writes data/prediction/exploratory/matcher_minilm/ (model) and matcher_check.json."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "data" / "prediction" / "exploratory"
BASE = os.environ.get("BASE", "sentence-transformers/all-MiniLM-L6-v2")
OUT = S / "matcher_minilm"
P = pd.read_parquet(S / "matcher_pairs.parquet")
tr, dv, ck = (P[P.split == s].reset_index(drop=True) for s in ("train", "dev", "check"))
print({k: len(v) for k, v in (("train", tr), ("dev", dv), ("check", ck))}, "cuda", torch.cuda.is_available(), flush=True)


def cos_scores(model, d):
    a = model.encode(d.text_a.tolist(), batch_size=256, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    b = model.encode(d.text_b.tolist(), batch_size=256, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return (a * b).sum(1)


def metrics(y, s):
    return {"auc": round(float(roc_auc_score(y, s)), 4), "ap": round(float(average_precision_score(y, s)), 4)}


res = {}
tf = TfidfVectorizer(min_df=3, max_features=200_000, sublinear_tf=True, stop_words="english").fit(pd.concat([tr.text_a, tr.text_b]))
A, B = tf.transform(ck.text_a), tf.transform(ck.text_b)
res["tfidf cosine"] = metrics(ck.label, np.asarray(A.multiply(B).sum(1)).ravel())
m0 = SentenceTransformer(BASE, device="cuda")
m0.max_seq_length = 256
res["off-the-shelf"] = metrics(ck.label, cos_scores(m0, ck))
print(res, flush=True)
loss = losses.OnlineContrastiveLoss(m0)
args = SentenceTransformerTrainingArguments(output_dir=str(S / "matcher_tmp"), num_train_epochs=2, per_device_train_batch_size=64,
                                            learning_rate=2e-5, warmup_ratio=0.05, fp16=True, eval_strategy="steps", eval_steps=1000,
                                            save_strategy="steps", save_steps=1000, save_total_limit=2, load_best_model_at_end=True,
                                            metric_for_best_model="eval_loss", logging_steps=500, report_to=[], seed=0)
cols = ["text_a", "text_b", "label"]
trainer = SentenceTransformerTrainer(model=m0, args=args, train_dataset=Dataset.from_pandas(tr[cols].sample(frac=1, random_state=0), preserve_index=False),
                                     eval_dataset=Dataset.from_pandas(dv[cols], preserve_index=False), loss=loss)
trainer.train()
m0.save(str(OUT))
res["fine-tuned"] = metrics(ck.label, cos_scores(m0, ck))
res["dev fine-tuned"] = metrics(dv.label, cos_scores(m0, dv))
res["base"] = BASE
print(json.dumps(res, indent=1), flush=True)
(S / "matcher_check.json").write_text(json.dumps(res, indent=1))
