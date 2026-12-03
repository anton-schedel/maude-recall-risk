"""EXPLORATORY (step A2/A3, server GPU): distil the LLM reading of manufacturer narratives into a small model, then
score every manufacturer narrative up to 2020 (report stream from 2013-01).
Labels (Qwen on mfr_label_sample.parquet, 36_mfr_llm_labels.py -> mfr_llm_labels.jsonl): evaluated, confirmed defect,
confirmed defect with a named cause (design / manufacturing / software / labeling), manufacturing cause, beyond this
unit, corrective action. Model: all-MiniLM-L6-v2 encoder + 6 sigmoid outputs, 256 tokens, 3 epochs; 10% of the DEVICES
held out (no device in both) for the check (AUC per label against the LLM answers).
Then scores mfr_all.parquet (44_...) -> mfr_scores.parquet (mdr_report_key, firm_key, product_code, mi, p_<label>).
  nice -n 19 .venv-gpu/bin/python scripts/prediction/exploratory/43_mfr_distill.py"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "data" / "prediction" / "exploratory"
BASE = os.environ.get("BASE", "sentence-transformers/all-MiniLM-L6-v2")   # e.g. BASE=roberta-base if MiniLM reads too coarsely
LABELS = ["evaluated", "confirmed", "confirmed_cause", "manufacturing", "beyond", "action"]
torch.manual_seed(0)
smp = pd.read_parquet(S / "mfr_label_sample.parquet")
lab = pd.DataFrame([json.loads(l) for l in open(S / "mfr_llm_labels.jsonl")],
                   columns=["item_id", "ev", "finding", "cause", "beyond_unit", "act"]).drop_duplicates("item_id")
x = smp.merge(lab, on="item_id")
Y = np.stack([x.ev.eq("EVALUATED"), x.finding.eq("CONFIRMED_DEFECT"),
              x.finding.eq("CONFIRMED_DEFECT") & x.cause.isin(["DESIGN", "MANUFACTURING", "SOFTWARE", "LABELING"]),
              x.cause.eq("MANUFACTURING"), x.beyond_unit.eq("YES"), x.act.eq("YES")], 1).astype(np.float32)
boxes = x[["firm_key", "product_code"]].drop_duplicates().sample(frac=1, random_state=0)
held = set(map(tuple, boxes.head(len(boxes) // 10).values))
te = np.array([(a, b) in held for a, b in zip(x.firm_key, x.product_code)])
print(f"labelled {len(x):,}; train {(~te).sum():,}, check {te.sum():,}; label rates " +
      ", ".join(f"{l} {Y[:, i].mean():.1%}" for i, l in enumerate(LABELS)), flush=True)
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=len(LABELS), problem_type="multi_label_classification").cuda()


def batches(texts, ys=None, bs=64, shuffle=False):
    order = np.random.default_rng(0).permutation(len(texts)) if shuffle else np.arange(len(texts))
    for s in range(0, len(texts), bs):
        ix = order[s:s + bs]
        enc = tok([texts[i] for i in ix], truncation=True, max_length=256, padding=True, return_tensors="pt").to("cuda")
        yield enc, (torch.tensor(ys[ix]).cuda() if ys is not None else None)


def predict(texts, bs=256):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for enc, _ in batches(texts, bs=bs):
            out.append(torch.sigmoid(model(**enc).logits.float()).cpu().numpy())
    return np.concatenate(out)


tr_text, tr_y = x.text[~te].tolist(), Y[~te]
opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
steps = (1 if os.environ.get("SMOKE") else 3) * ((len(tr_text) + 63) // 64)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-5, total_steps=steps, pct_start=0.06)
scaler = torch.cuda.amp.GradScaler()
EPOCHS = 1 if os.environ.get("SMOKE") else 3
for ep in range(EPOCHS):
    model.train()
    for enc, yb in batches(tr_text, tr_y, shuffle=True):
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(**enc).logits.float(), yb)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
    pr = predict(x.text[te].tolist())
    print(f"epoch {ep + 1}: check AUC " + ", ".join(f"{l} {roc_auc_score(Y[te][:, i], pr[:, i]):.3f}" for i, l in enumerate(LABELS)), flush=True)
res = {l: {"auc": round(float(roc_auc_score(Y[te][:, i], pr[:, i])), 4), "llm_rate": round(float(Y[te][:, i].mean()), 4),
           "model_rate_at_0.5": round(float((pr[:, i] >= 0.5).mean()), 4)} for i, l in enumerate(LABELS)}
if os.environ.get("SMOKE"):
    sys.exit(0)
(S / "mfr_distill_check.json").write_text(json.dumps(res, indent=1))
model.save_pretrained(S / "mfr_reader")
tok.save_pretrained(S / "mfr_reader")
print(json.dumps(res, indent=1), flush=True)
# score every manufacturer narrative up to 2020 (report stream from 2013-01)
pf = pq.ParquetFile(S / "mfr_all.parquet")
outs = []
for i, rg in enumerate(pf.iter_batches(batch_size=200_000)):
    d = rg.to_pandas()
    p = predict(d.text.tolist())
    o = d[["mdr_report_key", "firm_key", "product_code", "mi"]].copy()
    for j, l in enumerate(LABELS):
        o["p_" + l] = p[:, j].astype(np.float16)
    outs.append(o)
    print(f"scored {sum(len(z) for z in outs):,}", flush=True)
pd.concat(outs).to_parquet(S / "mfr_scores.parquet", index=False)
print("DONE", flush=True)
