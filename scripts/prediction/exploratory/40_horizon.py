"""EXPLORATORY (Anton 2026-10-25): sensitivity of the alarm evaluation to the catch window (12 vs 24 months).
An alarm is a hit if the device's next recall is initiated within H days; a recall is caught if an alarm came within
H days before its initiation. Same device-month table and models as 19 (counts + history), labels with horizon H known
at 2017-01. To give every recall a full H-day look-back inside the alarm period (from 2017-01), coverage is measured on
recalls initiated 2019-2020 for both windows; precision on alarms whose window closes by 2020-12-31 (test years untouched).
Usage: .venv/bin/python scripts/prediction/exploratory/40_horizon.py"""
import sys
from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = "/Users/antonschedel/Documents/projects/thesis"
sys.path.insert(0, ROOT + "/scripts/prediction")
from pred_eval import alarm_precision, event_coverage, summary, top_k_new  # noqa: E402
from pred_rules import PRED, VAL_END_MI, VAL_START_MI, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402

BOX = ["firm_key", "product_code"]
AS = VAL_START_MI - 12
END = mi_to_day(VAL_END_MI + 1) - 1
P = pd.read_parquet(PRED / "panel_D_all.parquet")
P["has_prob"] = (P.problem != "").astype(int)
D = (P.groupby([*BOX, "T"]).agg(p3=("p3", "sum"), p12=("p12", "sum"), p12_max=("p12", "max"), growth_max=("growth", "max"),
                                prr_max=("prr", "max"), new_codes=("new_code", "sum"), n_problems=("has_prob", "sum"),
                                vol12=("vol12", "first"), death12=("death12", "first"), injury12=("injury12", "first"),
                                hist36=("hist36", "first"), hist60=("hist60", "first"), months_since_recall=("months_since_recall", "first"))
     .reset_index())
del P
D["problem"] = ""
BASE = ["p3", "p12", "p12_max", "growth_max", "prr_max", "new_codes", "n_problems", "vol12", "death12", "injury12", "hist36", "hist60", "months_since_recall"]
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
WH = set(h.res_event_number)
V = D[(D["T"] >= AS) & (D["T"] <= VAL_END_MI)].copy()
nxt = rb[["firm_key", "product_code", "day_init"]]
rows = []
for H in (365, 730):
    tr = D[(D["T"] >= 2013 * 12) & (D["T"] + H // 30 + 1 <= AS)].copy()
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[BASE], label_known_at(tr, rb, cutoff_day=mi_to_day(AS), horizon_days=H))
    V["GB counts+history"] = gb.predict_proba(V[BASE])[:, 1]
    V["recall in the last 36 months"] = V.hist36 + V.vol12 / 1e9
    for k in (20, 100):
        for nm in ["random", "recall in the last 36 months", "GB counts+history"]:
            acc = []
            for sd in (range(5) if nm == "random" else [None]):
                if sd is not None:
                    V["random"] = np.random.default_rng(sd).random(len(V))
                a = top_k_new(V, nm, k, cooldown_months=12, unit="device")
                # days to the device's next recall after the alarm month (any horizon)
                a = a.drop(columns=[c for c in ("days_to_next",) if c in a.columns]).merge(nxt, on=BOX, how="left")
                a["t0"] = a["T"].map(mi_to_day)
                a = a[a.day_init.isna() | (a.day_init >= a.t0)]
                a = a.groupby([*BOX, "T"]).agg(t0=("t0", "first"), nx=("day_init", "min")).reset_index()
                a["days_to_next"] = a.nx - a.t0
                cov = event_coverage(a, rb, date(2019, 1, 1).toordinal(), END, max_lead_days=H, full_credit_days=H)
                acc.append((alarm_precision(a, H, END), summary(cov)["caught_share"],
                            summary(cov[~cov.res_event_number.isin(WH)])["caught_share"]))
            rows.append({"window": f"{H // 365 * 12} m", "k": k, "score": nm, "precision": np.mean([x[0] for x in acc]),
                         "caught all": np.mean([x[1] for x in acc]), "caught no history": np.mean([x[2] for x in acc])})
    print("window", H, "done", flush=True)
R = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(R.round(3).to_string(index=False))
R.to_csv(ROOT + "/data/prediction/exploratory/horizon_sensitivity.csv", index=False)
