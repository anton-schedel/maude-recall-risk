"""Evaluation of the alarm lists (spec S7): k alarms per month, alarm precision with censoring,
recall coverage with lead time and lead-time weighting (Kleinman & Abrams 2006)."""
import numpy as np
import pandas as pd

from pred_rules import mi_to_day

KEY = ["firm_key", "product_code"]


def top_k(panel, score, k):
    p = panel.sort_values(["T", score, "vol12", "firm_key", "product_code", "problem"],
                          ascending=[True, False, False, True, True, True])
    return p.groupby("T", sort=False).head(k).reset_index(drop=True)


def top_k_new(panel, score, k, cooldown_months=12, unit="problem"):
    """k alarms per month among boxes NOT alarmed in the previous cooldown_months: a reviewed signal leaves the queue
    for that time, so the budget counts new reviews (vigiRank / Dal Pozzolo practice). unit="device": at most one
    alarm (its best problem box) per firm + code box, cooldown on the device box (entity-level counting)."""
    pk = ["firm_key", "product_code", "problem"]
    p = panel.sort_values(["T", score, "vol12", *pk], ascending=[True, False, False, True, True, True])
    last, out = {}, []
    for T, g in p.groupby("T", sort=True):
        n, seen = 0, set()
        for row in g[pk].itertuples(index=False, name=None):
            ent = row if unit == "problem" else row[:2]
            if ent in seen or T - last.get(ent, -10**6) < cooldown_months:
                continue
            seen.add(ent)
            last[ent] = T
            out.append((T, *row))
            n += 1
            if n == k:
                break
    keys = pd.DataFrame(out, columns=["T", *pk])
    return keys.merge(panel, on=["T", *pk], how="left")


def alarm_precision(alarms, horizon_days, end_day):
    start = alarms["T"].map(mi_to_day)
    a = alarms[start + horizon_days <= end_day]
    if len(a) == 0:
        return float("nan")
    return float((a.days_to_next.fillna(np.inf) <= horizon_days).mean())


def event_coverage(alarms, rec_box, ev_from_day, ev_to_day, max_lead_days=365, full_credit_days=365):
    """An event is caught by the earliest alarm on one of its boxes at most max_lead_days before initiation
    (headline 12 months; 1096 = 36-month sensitivity)."""
    ev = rec_box[(rec_box.day_init >= ev_from_day) & (rec_box.day_init <= ev_to_day)]
    al = alarms[KEY + ["T"]].drop_duplicates().assign(t0=lambda d: d["T"].map(mi_to_day))
    m = ev.merge(al, on=KEY, how="left")
    m["lead"] = m.day_init - m.t0
    m = m[(m.lead >= 0) & (m.lead <= max_lead_days)]
    best = m.groupby("res_event_number").lead.max()                 # earliest alarm = longest lead
    out = pd.DataFrame({"res_event_number": ev.res_event_number.unique()})
    out["lead_days"] = out.res_event_number.map(best)
    out["caught"] = out.lead_days.notna()
    out["weight"] = (out.lead_days.fillna(0) / full_credit_days).clip(upper=1.0).where(out.caught, 0.0)
    return out


def summary(cov):
    c = cov[cov.caught]
    s = {"events": int(len(cov)), "caught_share": float(cov.caught.mean()) if len(cov) else float("nan"),
         "weighted_score": float(cov.weight.mean()) if len(cov) else float("nan"),
         "lead_median_days": float(c.lead_days.median()) if len(c) else float("nan")}
    for mth in (3, 6, 12):
        s[f"caught_ge_{mth}m"] = float((cov.lead_days >= mth * 30.44).mean()) if len(cov) else float("nan")
    return s
