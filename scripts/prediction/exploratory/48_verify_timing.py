"""EXPLORATORY (Anton 2026-10-25: "are we sure we did everything right?"): verify the chain premise A -> full test.
1. The distilled reader reproduces the premise check: mean p_confirmed / p_confirmed_cause on the 4,000 premise
   narratives (capa_sample) by bin, next to Qwen's answers.
2. Out of sample: the same report-level comparison for no-history recalls initiated 2018-2020 (near 0-6 m, mid 6-12 m,
   far 24-48 m before, same devices; controls = devices of the same codes without a recall from 36 m before to 24 m after),
   with the distilled scores on ALL their manufacturer narratives.
3. Device-level event study: monthly share of narratives with p_confirmed >= 0.5 per device, by months before
   initiation (-36 .. -1), no-history recalls 2014-2020, against control device-months.
4. Feature trace: for three no-history recalls 2018-2020 with many narratives, the device-month features a_confirmed_n6,
   a_confirmed_mean6, a_confirmed_rise recomputed independently here, month by month before initiation.
Usage: .venv/bin/python scripts/prediction/exploratory/48_verify_timing.py"""
import json
import sys
from datetime import date

import numpy as np
import pandas as pd

ROOT = "/Users/antonschedel/Documents/projects/thesis"
sys.path.insert(0, ROOT + "/scripts/prediction")
from pred_rules import PRED, day_to_mi  # noqa: E402

S = ROOT + "/data/prediction/exploratory/"
BOX = ["firm_key", "product_code"]
A = pd.read_parquet(S + "mfr_scores.parquet", columns=["mdr_report_key", *BOX, "mi", "p_confirmed", "p_confirmed_cause"])
A["pc"] = A.p_confirmed.astype(np.float32)
A["pcc"] = A.p_confirmed_cause.astype(np.float32)
# 1
smp = pd.read_parquet(S + "capa_sample.parquet")
q = pd.DataFrame([json.loads(l) for l in open(S + "capa_llm_results.jsonl")], columns=["item_id", "ev", "finding", "cause", "b", "a"])
smp = smp.merge(q, on="item_id").merge(A[["mdr_report_key", "pc", "pcc"]], on="mdr_report_key", how="left")
smp["qwen_confirmed"] = smp.finding.eq("CONFIRMED_DEFECT")
print("1. premise sample: Qwen vs distilled reader (mean probability), share with a score:", f"{smp.pc.notna().mean():.1%}")
print(smp.groupby("bin")[["qwen_confirmed", "pc", "pcc"]].mean().round(3).reindex(["near", "mid", "far", "control"]).to_string())
# recall cases
rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_init", "day_public"])
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec, on="res_event_number")
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
nh = rb[~rb.res_event_number.isin(set(h.res_event_number))].copy()
nh["init_mi"] = nh.day_init.map(day_to_mi)
# 2
v = nh[(nh.day_init >= date(2018, 1, 1).toordinal()) & (nh.day_init < date(2021, 1, 1).toordinal())]
m = A.merge(v[[*BOX, "res_event_number", "init_mi"]], on=BOX)
m["rel"] = m.init_mi - m.mi
m["bin"] = np.select([(m.rel >= 1) & (m.rel <= 6), (m.rel >= 7) & (m.rel <= 12), (m.rel >= 25) & (m.rel <= 48)], ["near", "mid", "far"], "")
m = m[m.bin != ""]
rbm = rb[[*BOX, "day_init"]].assign(init_mi=lambda d: d.day_init.map(day_to_mi))
cand = A[A.product_code.isin(set(v.product_code)) & (A.mi >= 2017 * 12) & (A.mi < 2021 * 12)]
cand = cand[~cand.set_index(BOX).index.isin(set(map(tuple, v[BOX].values)))].sample(400000, random_state=0)
x = cand.merge(rbm, on=BOX, how="left")
bad = set(x[(x.init_mi >= x.mi - 36) & (x.init_mi <= x.mi + 24)].mdr_report_key)
ctrl = cand[~cand.mdr_report_key.isin(bad)].assign(bin="control")
both = pd.concat([m[["bin", "pc", "pcc", "res_event_number"]], ctrl[["bin", "pc", "pcc"]]])
print("\n2. out of sample, no-history recalls 2018-2020, all manufacturer narratives (distilled reader):")
print(both.groupby("bin").agg(narratives=("pc", "size"), recalls=("res_event_number", "nunique"), mean_pc=("pc", "mean"),
                              share_pc_ge_05=("pc", lambda s: (s >= 0.5).mean()), mean_pcc=("pcc", "mean")).round(4)
      .reindex(["near", "mid", "far", "control"]).to_string())
# per-recall weighting (each recall counts once, as in the premise sample with <= 5 per recall)
pr = m.groupby(["res_event_number", "bin"]).pc.mean().unstack()
print("   per-recall mean of p_confirmed: " + ", ".join(f"{b} {pr[b].mean():.3f} (n={pr[b].notna().sum()})" for b in ("near", "mid", "far") if b in pr))
# 3
w = nh[(nh.day_init >= date(2014, 1, 1).toordinal()) & (nh.day_init < date(2021, 1, 1).toordinal())]
e = A.merge(w[[*BOX, "res_event_number", "init_mi"]], on=BOX)
e["rel"] = e.init_mi - e.mi
e = e[(e.rel >= 1) & (e.rel <= 36)]
dm = e.groupby(["res_event_number", "rel"]).agg(share=("pc", lambda s: (s >= 0.5).mean()), n=("pc", "size")).reset_index()
dm["bin"] = pd.cut(dm.rel, [0, 3, 6, 12, 24, 36], labels=["1-3 m", "4-6 m", "7-12 m", "13-24 m", "25-36 m"])
print("\n3. device-level event study (no-history recalls 2014-2020): per recall-month share of narratives with p_confirmed >= 0.5")
print(dm.groupby("bin", observed=True).agg(recall_months=("share", "size"), mean_share=("share", "mean"), median_n=("n", "median")).round(3).to_string())
cm = ctrl.groupby([*BOX, "mi"]).pc.apply(lambda s: (s >= 0.5).mean())
print(f"   control device-months: {len(cm):,}, mean share {cm.mean():.3f}")
# 4
big = m[m.bin == "near"].groupby("res_event_number").size().sort_values(ascending=False).head(3).index
for ev in big:
    c = v[v.res_event_number == ev].iloc[0]
    g = A[(A.firm_key == c.firm_key) & (A.product_code == c.product_code)]
    rows = []
    for k in range(18, 0, -1):
        T = c.init_mi - k + 1
        w6, wb = g[(g.mi >= T - 6) & (g.mi < T)], g[(g.mi >= T - 30) & (g.mi < T - 6)]
        rows.append({"months before": k - 1, "narratives 6m": len(w6), "a_confirmed_n6": round(float(w6.pc.sum()), 1),
                     "a_confirmed_mean6": round(float(w6.pc.mean()), 3) if len(w6) else -1,
                     "rise": round(float((w6.pc.mean() + 0.01) / (wb.pc.mean() + 0.01)), 2) if len(w6) and len(wb) else -1})
    print(f"\n4. trace recall {ev} ({c.firm_key}, {c.product_code}), alarm month T = initiation month - k + 1:")
    print(pd.DataFrame(rows).to_string(index=False))
