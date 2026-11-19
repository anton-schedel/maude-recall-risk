"""Replay at month T (spec S3, S5): features from months < T only; recall history by public month < T;
outcomes = next initiation on/after the first day of T."""
import numpy as np
import pandas as pd

from pred_rules import mi_to_day

KEY = ["firm_key", "product_code"]


def _win(d, T, a, b):
    return d[(d.mi >= T + a) & (d.mi < T + b)]


def snapshot(T, dev, prob, rec_box, min_active=3, universe="active"):
    """universe "active": problem boxes with >= min_active reports in the last 12 months (build of 2026-10-17).
    universe "all" (2026-10-18): every problem box with a report in the last 12 months, plus one device row
    (problem "") for every device box with a report before T or a recall public before T but no such problem box,
    so boxes with few reports or only a recall history can still be alarmed (validation register: alarm universe)."""
    pk = KEY + ["problem"]
    p = {w: _win(prob, T, -w, 0).groupby(pk).n.sum() for w in (3, 6, 12)}
    base = _win(prob, T, -48, -12).groupby(pk).n.sum() / 3
    ever = _win(prob, T, -10**6, -12).groupby(pk).n.sum()
    S = pd.DataFrame({"p3": p[3], "p6": p[6], "p12": p[12]}).fillna(0)
    S = S[S.p12 >= (1 if universe == "all" else min_active)]
    if universe == "all":
        seen = pd.concat([_win(dev, T, -10**6, 0)[KEY], rec_box[rec_box.public_mi < T][KEY]]).drop_duplicates()
        have = S.reset_index()[KEY].drop_duplicates()
        quiet = seen.merge(have, on=KEY, how="left", indicator=True)
        quiet = quiet[quiet._merge == "left_only"][KEY].assign(problem="")
        S = pd.concat([S, pd.DataFrame(0.0, index=pd.MultiIndex.from_frame(quiet), columns=["p3", "p6", "p12"])])
    S["p_base"] = base.reindex(S.index).fillna(0)
    S["growth"] = (S.p12 + 1) / (S.p_base + 1)
    S["new_code"] = ((ever.reindex(S.index).fillna(0) == 0) & (S.index.get_level_values("problem") != "")).astype(int)
    # PRR of the problem in the box vs the same problem in the product code's other boxes, last 12 months
    w12 = _win(prob, T, -12, 0)
    box_tot = w12.groupby(KEY).n.sum()
    code_prob = w12.groupby(["product_code", "problem"]).n.sum()
    code_tot = w12.groupby("product_code").n.sum()
    S = S.reset_index()
    a = S.p12.values
    b = box_tot.reindex(pd.MultiIndex.from_frame(S[KEY])).fillna(0).values - a
    c = code_prob.reindex(pd.MultiIndex.from_frame(S[["product_code", "problem"]])).fillna(0).values - a
    d = code_tot.reindex(S.product_code).fillna(0).values - a - b - c
    S["prr"] = (a / np.maximum(a + b, 1)) / np.maximum((c + 0.5) / np.maximum(c + d, 1), 1e-9)
    dv = _win(dev, T, -12, 0).groupby(KEY)[["n", "n_death", "n_injury"]].sum()
    S = S.merge(dv.rename(columns={"n": "vol12", "n_death": "death12", "n_injury": "injury12"}), left_on=KEY, right_index=True, how="left")
    known = rec_box[rec_box.public_mi < T]
    for w in (36, 60):
        h = known[known.public_mi >= T - w].groupby(KEY).res_event_number.nunique().rename(f"hist{w}")
        S = S.merge(h, left_on=KEY, right_index=True, how="left")
    last = known.groupby(KEY).public_mi.max().rename("last_public_mi")
    S = S.merge(last, left_on=KEY, right_index=True, how="left")
    S["months_since_recall"] = (T - S.last_public_mi).fillna(999)
    S = S.drop(columns="last_public_mi").fillna({"vol12": 0, "death12": 0, "injury12": 0, "hist36": 0, "hist60": 0})
    S["T"] = T
    return S


def next_initiation(T, rec_box):
    t0 = mi_to_day(T)
    f = rec_box[rec_box.day_init >= t0]
    n = f.groupby(KEY).day_init.min().rename("next_init").reset_index()
    n["days_to_next"] = n.next_init - t0
    return n[KEY + ["days_to_next"]]


def label_known_at(panel, rec_box, cutoff_day, horizon_days):
    """Training label of a box-month as knowable at cutoff_day (spec S3, review I2): a recall of the box initiated
    within horizon_days after the first day of T AND public by the cutoff."""
    known = rec_box[rec_box.day_public <= cutoff_day]
    t0 = panel["T"].map(mi_to_day).rename("t0")
    m = panel[KEY].assign(t0=t0.values, row=range(len(panel))).merge(known[KEY + ["day_init"]], on=KEY, how="left")
    m["hit"] = (m.day_init >= m.t0) & (m.day_init <= m.t0 + horizon_days)
    return m.groupby("row").hit.any().astype(int).reindex(range(len(panel)), fill_value=0).set_axis(panel.index)
