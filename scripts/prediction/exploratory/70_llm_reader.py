"""EXPLORATORY (Anton 2026-11-06: "you can do the test; the API key in .env is limited to $100"). Can a strong LLM
reading a no-history device's report history separate the devices that get recalled within 12 months from the many
devices with equally alarming reports? Design and bar: baselines section 31.
Stages (state in data/prediction/exploratory/llm_reader/):
  prepare   sample per cohort (2017 development, 2018 confirmation), baseline scores, prompts: report arm, control arm
            (device type only), knowledge arm (device type + manufacturer name, no reports)
  smoke     5 report-arm prompts as direct calls: measured tokens -> cost estimate of the full batch
  submit    all prompts as one Message Batch (50% price)
  collect   batch results -> llm_reader_results.csv, AUC per cohort vs side model, txt_max12 and control arm
Usage: .venv/bin/python scripts/prediction/exploratory/70_llm_reader.py prepare|smoke|submit|collect"""
import ctypes
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
sys.path.insert(0, ROOT + "/scripts/linking")
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402

OUTD = ROOT + "/data/prediction/exploratory/llm_reader/"
os.makedirs(OUTD, exist_ok=True)
MODEL, EFFORT, MAX_TOKENS = "claude-opus-5-5", "medium", 8000
PRICE_IN, PRICE_OUT = 4.00, 20.00            # $ per million tokens, standard; batches cost half
COHORTS, N_NEG, MAX_POS, MAX_REPORTS, MAX_CHARS = (2017, 2018), 300, 160, 25, 1200
BOX = ["firm_key", "product_code"]

TASK = """Task: estimate the probability that this device will be subject to an FDA recall (any class) initiated within
the next 12 months. Weigh evidence of a systematic product defect (the same failure mode repeating or increasing,
failures across several reports, the manufacturer confirming a device or component cause, design or manufacturing
problems) against isolated failures, use error, patient condition, or reports without a confirmed device problem.
Most devices like this one are not recalled within a year (roughly 2-5% are).
Answer with JSON only: {"probability": <integer 0-100>, "pattern": "systematic" | "isolated" | "unclear", "reason": "<one sentence>"}"""


def mask(text):
    """Hide calendar time and registration ids that would let the model connect a device to a recall it knows:
    MAUDE report numbers (registration-year-sequence) and four-digit years."""
    text = re.sub(r"\b\d{6,10}-(19|20)\d{2}-\d{3,6}\b", "[report number]", text)
    return re.sub(r"\b(19|20)\d{2}\b", "[year]", text)


def codes(problems):
    seen = list(dict.fromkeys(c for c in str(problems or "").split("|") if c))
    return " | ".join(seen) or "n/a"


def header(r):
    return (f"You are assessing post-market safety signals for a medical device from FDA MAUDE adverse event reports.\n"
            f"Device type: {r.device_name} (FDA product code {r.product_code}).\n"
            f"Reports received in the last 12 months: {int(r.n_reports)}.\n")


def prepare():
    ctypes.CDLL(glob.glob(ROOT + "/.venv/lib/python3.9/site-packages/torch/lib/libomp.dylib")[0], mode=ctypes.RTLD_GLOBAL)
    import lightgbm as lgb
    from wl_features import TRAIN_START, known_label, load
    D, COLS = load()
    D["has_hist"] = D.hist36 > 0
    rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
    rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number").drop_duplicates(["res_event_number", *BOX])
    names = pd.read_csv(ROOT + "/data/linking/product_code_classification.csv", usecols=["product_code", "device_name"]).drop_duplicates("product_code")
    samples = []
    for yr in COHORTS:
        T0, d0 = yr * 12, mi_to_day(yr * 12)
        tr = D[(D["T"] >= TRAIN_START) & (D["T"] + 13 <= T0) & ~D.has_hist]
        y = known_label(tr, rb, T0, 365)
        m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, random_state=0).fit(tr[COLS], y)
        X = D[(D["T"] == T0 - 1) & ~D.has_hist].copy()
        X["p_model"] = m.predict_proba(X[COLS])[:, 1]
        X["pct_txt"] = 100 * X.txt_max12.rank(pct=True)
        rec_boxes = set(map(tuple, rb[(rb.day_init >= d0) & (rb.day_init < d0 + 365)][BOX].values))
        X["y"] = [tuple(b) in rec_boxes for b in X[BOX].values]
        pool = X[(X.pct_txt >= 82) & (X.vol12 >= 1)]
        pos, neg = pool[pool.y], pool[~pool.y]
        s = pd.concat([pos.sample(min(len(pos), MAX_POS), random_state=yr), neg.sample(N_NEG, random_state=yr)])
        s["cohort"], s["list_day"] = yr, d0
        print(f"{yr}: pool {len(pool):,} devices, {len(pos)} recalled within 12 months; sample {len(s)}", flush=True)
        samples.append(s[[*BOX, "cohort", "list_day", "y", "p_model", "txt_max12", "pct_txt", "vol12"]])
    S = pd.concat(samples, ignore_index=True).merge(names, on="product_code", how="left")
    S["device_name"] = S.device_name.fillna("unknown device type")
    S["sid"] = [f"{c}-{i:04d}" for i, c in enumerate(S.cohort)]
    # reports of the 12 months before the list date, text visible by the list date (rule D: each entry from its own day)
    fk = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]]
    rep = pd.concat(pd.read_parquet(f, columns=["mdr_report_key", "day_received", "product_code", "mfr_n", "event_type", "problems"])
                    for f in sorted((PRED / "reports").glob("*.parquet")) if 2015 <= int(f.name[:4]) <= 2018)
    rep = rep.merge(fk, on="mfr_n").merge(S[[*BOX, "sid", "list_day"]], on=BOX)
    rep = rep[(rep.day_received < rep.list_day) & (rep.day_received >= rep.list_day - 365)]
    keys = set(rep.mdr_report_key)
    txt = pd.concat(t[t.mdr_report_key.isin(keys)] for t in (pd.read_parquet(f) for f in sorted((PRED / "texts").glob("*.parquet"))
                                                                if 2015 <= int(f.name[:4]) <= 2018))
    txt = txt.merge(rep[["mdr_report_key", "list_day"]].drop_duplicates(), on="mdr_report_key")
    txt = txt[txt.day < txt.list_day].sort_values(["mdr_report_key", "kind", "seq"])
    lab = {"desc": "Event description", "mfr": "Manufacturer narrative"}
    body = txt.groupby(["mdr_report_key", "kind"]).text.apply(" ".join).reset_index()
    body["t"] = body.kind.map(lab) + ": " + body.text.str.replace(r"\s+", " ", regex=True)
    body = body.groupby("mdr_report_key").t.apply("\n".join)
    S = S.merge(rep.groupby("sid").size().rename("n_reports"), left_on="sid", right_index=True, how="left").fillna({"n_reports": 0})
    S = S.merge(rep.groupby("sid").mfr_n.agg(lambda x: x.value_counts().index[0]).rename("manufacturer"), left_on="sid",
                right_index=True, how="left")
    S.to_parquet(OUTD + "sample.parquet", index=False)
    reqs = []
    for r in S.itertuples(index=False):
        rr = rep[rep.sid == r.sid].sort_values("day_received", ascending=False).head(MAX_REPORTS)
        blocks = []
        for i, x in enumerate(rr.itertuples(index=False), 1):
            months = (r.list_day - x.day_received) / 30.44
            text = mask(body.get(x.mdr_report_key, "(no text)"))[:MAX_CHARS]
            blocks.append(f"--- Report {i} | {months:.1f} months ago | event type: {x.event_type or 'n/a'} | problem codes: {codes(x.problems)}\n{text}")
        shown = f"Below are the {len(blocks)} most recent reports, newest first.\n\n" + "\n\n".join(blocks)
        reqs.append({"custom_id": f"{r.sid}-rep", "prompt": header(r) + shown + "\n\n" + TASK})
        reqs.append({"custom_id": f"{r.sid}-ctl", "prompt": header(r) + "No report texts are available for this assessment.\n\n" + TASK})
        # knowledge arm: the manufacturer's name but no reports; if it scores as well as the report arm, the model's
        # signal is memory of real recalls, not reading
        reqs.append({"custom_id": f"{r.sid}-kno", "prompt": header(r) + f"Manufacturer: {r.manufacturer}.\n"
                     "No report texts are available for this assessment.\n\n" + TASK})
    with open(OUTD + "requests.jsonl", "w") as fh:
        for q in reqs:
            fh.write(json.dumps(q) + "\n")
    L = pd.Series([len(q["prompt"]) for q in reqs if q["custom_id"].endswith("-rep")])
    print(f"{len(S)} devices, {len(reqs)} prompts; report-arm prompt length chars median {int(L.median())}, p90 {int(L.quantile(.9))}, max {int(L.max())}")
    print(S.groupby("cohort").agg(devices=("sid", "size"), recalled=("y", "sum"), reports_median=("n_reports", "median")).to_string())


def client():
    import anthropic
    from rules import load_env
    load_env()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY missing in .env")
    return anthropic.Anthropic(max_retries=4)


def params(prompt):
    return {"model": MODEL, "max_tokens": MAX_TOKENS, "output_config": {"effort": EFFORT},
            "messages": [{"role": "user", "content": prompt}]}


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        return float(d.get("probability")), str(d.get("pattern", "")), str(d.get("reason", ""))
    except (ValueError, TypeError, json.JSONDecodeError):
        return np.nan, "", ""


def requests_():
    return [json.loads(l) for l in open(OUTD + "requests.jsonl")]


def smoke():
    import anthropic
    c, reqs = client(), [q for q in requests_() if q["custom_id"].endswith("-rep")]
    rng = np.random.default_rng(0)
    pick = [reqs[i] for i in rng.choice(len(reqs), 5, replace=False)]
    tin = tout = 0
    for q in pick:
        try:
            r = c.messages.create(**params(q["prompt"]))
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError, anthropic.BadRequestError) as e:
            sys.exit(f"{type(e).__name__}: {e.message}")
        text = "".join(b.text for b in r.content if b.type == "text")
        tin, tout = tin + r.usage.input_tokens, tout + r.usage.output_tokens
        print(q["custom_id"], r.stop_reason, r.usage.input_tokens, "in /", r.usage.output_tokens, "out |", parse(text), flush=True)
    n_rep = len(reqs)
    per_in, per_out = tin / 5, tout / 5
    full = n_rep * (per_in * PRICE_IN + per_out * PRICE_OUT) / 1e6 / 2           # report arm, batch price
    ctl = 2 * n_rep * (1200 * PRICE_IN + per_out * 0.6 * PRICE_OUT) / 1e6 / 2       # control + knowledge arm: short input (estimate)
    smoke_cost = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6
    print(f"\nsmoke cost ${smoke_cost:.2f}; per report-arm request {per_in:,.0f} in / {per_out:,.0f} out tokens")
    print(f"estimate full batch: report arm ${full:.2f} + control + knowledge arms ~${ctl:.2f} = ~${full + ctl:.2f} (batch = 50% price)")


def submit():
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    if os.path.exists(OUTD + "batch_id.txt"):
        sys.exit(f"a batch was already submitted ({open(OUTD + 'batch_id.txt').read().strip()}); delete batch_id.txt to resubmit")
    c = client()
    b = c.messages.batches.create(requests=[Request(custom_id=q["custom_id"], params=MessageCreateParamsNonStreaming(**params(q["prompt"])))
                                           for q in requests_()])
    open(OUTD + "batch_id.txt", "w").write(b.id)
    print("submitted", b.id, b.processing_status)


def collect():
    from sklearn.metrics import roc_auc_score
    c, bid = client(), open(OUTD + "batch_id.txt").read().strip()
    b = c.messages.batches.retrieve(bid)
    if b.processing_status != "ended":
        sys.exit(f"batch {bid}: {b.processing_status}, {b.request_counts}")
    rows, tin, tout = [], 0, 0
    for res in c.messages.batches.results(bid):
        row = {"custom_id": res.custom_id, "type": res.result.type}
        if res.result.type == "succeeded":
            msg = res.result.message
            text = "".join(x.text for x in msg.content if x.type == "text")
            row.update(zip(("prob", "pattern", "reason"), parse(text)))
            row.update(stop_reason=msg.stop_reason, tin=msg.usage.input_tokens, tout=msg.usage.output_tokens)
            tin, tout = tin + msg.usage.input_tokens, tout + msg.usage.output_tokens
        rows.append(row)
    R = pd.DataFrame(rows)
    R["sid"], R["arm"] = R.custom_id.str[:-4], R.custom_id.str[-3:]
    S = pd.read_parquet(OUTD + "sample.parquet")
    W = R.pivot_table(index="sid", columns="arm", values="prob", aggfunc="first").rename(
        columns={"rep": "llm", "ctl": "llm_control", "kno": "llm_knowledge"})
    P = R[R.arm == "rep"].set_index("sid")[["pattern", "reason"]]
    S = S.join(W, on="sid").join(P, on="sid")
    S.to_csv(OUTD + "llm_reader_results.csv", index=False)
    print(f"batch {bid}: {R.type.value_counts().to_dict()}; stop reasons {R.stop_reason.value_counts().to_dict()}; "
          f"unparsed {int(R.prob.isna().sum())}; cost ${(tin * PRICE_IN + tout * PRICE_OUT) / 1e6 / 2:.2f} (batch price)")
    rows = []
    for yr, g in S.groupby("cohort"):
        g = g.dropna(subset=["llm", "llm_control", "llm_knowledge"])
        auc = {k: roc_auc_score(g.y, g[k]) for k in ("llm", "llm_control", "llm_knowledge", "p_model", "txt_max12", "vol12")}
        rows.append({"cohort": yr, "devices": len(g), "recalled": int(g.y.sum()), **{f"AUC {k}": round(v, 3) for k, v in auc.items()},
                     "bar": auc["llm"] >= auc["p_model"] + 0.05 and auc["llm"] >= auc["llm_control"] + 0.05,
                     "reading_not_memory": auc["llm"] >= auc["llm_knowledge"] + 0.03})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nrecalled share by LLM pattern:", S.groupby("pattern").y.agg(["size", "mean"]).round(3).to_dict())


if __name__ == "__main__":
    {"prepare": prepare, "smoke": smoke, "submit": submit, "collect": collect}[sys.argv[1]]()
