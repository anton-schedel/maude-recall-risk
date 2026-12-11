"""Shared loader of the recall list (bench.py and every analysis on it): device-months of panel_D_all with the count / history features
and the cached feature families (52, 57, 58).

Time convention (fixed after the code review of 2026-11-09, baselines section 35):
  - Row T is used for the list of the first day of month T+1.
  - Report-based features of row T cover the months before T: the last month before the list date is not used. MAUDE is
    published with a lag of about a month, so this is the publication buffer.
  - The device's own recall history (hist36, hist60, months_since_recall, family rhist) counts every recall PUBLIC by the
    end of month T (recomputed here; the panel stops one month earlier). Clearances (57) likewise include month T.
  - Training labels (`known_label`) start on the first day of T+1, like the evaluation.
  - Universe (fixed 2026-12-03, baselines section 50): a box has a row for month T only if it has a report in a month
    before T. The panel also holds rows of boxes with an earlier recall whose FIRST report comes later (the box table is
    built from the reports of all years); such a row is known only with hindsight and is dropped here.
  - Company-level and code-level recall counts (families company, code) stop one month earlier than the box's own
    history: recalls public in [T-60, T). Conservative, kept as built.
  - Deaths and injuries are counted by the event type of the latest report version in the month of receipt (rule D is
    applied to problem codes only); a later change of the event type is a known, unmeasured limit.
Removed after the review: families contag and emerg (their inputs kept only product codes with a recall by 2020-12: future
information) and the empty feature x_evaluated.
Tested and rejected (baselines section 36): setting features with a look-back before the start of the report stream
(2013-01) to missing and starting the training in 2014-01 lowered the no-history list."""
import sys

import numpy as np
import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, ROOT + "/scripts/prediction")
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402
from replay import label_known_at  # noqa: E402

FC = ROOT + "/data/prediction/exploratory/feat_cache/"
BOX = ["firm_key", "product_code"]
BASE = ["p3", "p12", "p12_max", "growth_max", "prr_max", "new_codes", "n_problems", "vol12", "death12", "injury12",
        "hist36", "hist60", "months_since_recall"]
FAMILIES = (("extra", BOX), ("mfr", BOX), ("text", BOX), ("long", BOX), ("insp", ["firm_key"]),
            ("company", ["firm_key"]), ("code", ["product_code"]), ("clear", BOX), ("rhist", BOX))
DROP = ["x_evaluated"]
TRAIN_START = 2013 * 12 + 6                  # first panel month


def own_history(D):
    """hist36, hist60, months_since_recall with every recall public by the end of month T (windows (T-w, T])."""
    rec = pd.read_parquet(PRED / "recalls.parquet", columns=["res_event_number", "day_public"])
    rb = pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", *BOX]].drop_duplicates().merge(rec, on="res_event_number")
    rb["pm"] = rb.day_public.map(day_to_mi)
    rb = rb.sort_values("pm")
    rb["cum"] = rb.groupby(BOX).cumcount() + 1
    d = D[[*BOX, "T"]].assign(_i=np.arange(len(D)))

    def at(shift):
        q = d.assign(Tq=d["T"] - shift).sort_values("Tq")
        m = pd.merge_asof(q, rb[[*BOX, "pm", "cum"]], left_on="Tq", right_on="pm", by=BOX, direction="backward").sort_values("_i")
        return m.cum.fillna(0).values, m.pm.values

    now, last = at(0)
    out = {"hist36": now - at(36)[0], "hist60": now - at(60)[0],
           "months_since_recall": np.where(np.isnan(last), 999, D["T"].values - last)}
    return out


def load(fam=False):
    """-> (D, cols): one row per box and month T, cols = BASE + every family column. fam=True -> (D, BASE, FAM)."""
    P = pd.read_parquet(PRED / "panel_D_all.parquet")
    P["has_prob"] = (P.problem != "").astype(int)
    D = (P.groupby([*BOX, "T"]).agg(p3=("p3", "sum"), p12=("p12", "sum"), p12_max=("p12", "max"), growth_max=("growth", "max"),
                                    prr_max=("prr", "max"), new_codes=("new_code", "sum"), n_problems=("has_prob", "sum"),
                                    vol12=("vol12", "first"), death12=("death12", "first"), injury12=("injury12", "first"))
         .reset_index())
    del P
    for c, v in own_history(D).items():
        D[c] = v
    FAM = {}
    for name, keys in FAMILIES:
        F = pd.read_parquet(FC + name + ".parquet").drop(columns=DROP, errors="ignore")
        fc = [c for c in F.columns if c not in (*BOX, "T")]
        D = D.merge(F, on=[*keys, "T"], how="left")
        for c in fc:
            D[c] = D[c].fillna(999 if "m_since" in c else (-1 if any(s in c for s in ("mean", "share", "rise", "x_", "txt_m")) else 0))
        FAM[name] = fc
    # company recalls in OTHER product codes over 60 months
    cr = pd.read_parquet(FC + "company_recalls_raw.parquet").drop_duplicates(["firm_key", "product_code", "res_event_number", "T"])
    tot = cr.groupby(["firm_key", "T"]).res_event_number.nunique().rename("tot")
    same = cr.groupby(["firm_key", "product_code", "T"]).res_event_number.nunique().rename("same")
    D = D.merge(tot.reset_index(), on=["firm_key", "T"], how="left").merge(same.reset_index(), on=[*BOX, "T"], how="left")
    D["co_recalls_other60"] = D.tot.fillna(0) - D.same.fillna(0)
    D = D.drop(columns=["tot", "same"])
    FAM["company"] = FAM["company"] + ["co_recalls_other60"]
    first = pd.read_parquet(PRED / "box_dev_D.parquet", columns=[*BOX, "mi", "n"])
    first = first[first.n > 0].groupby(BOX).mi.min().rename("first_report").reset_index()
    D = D.merge(first, on=BOX, how="left")
    D = D[D.first_report < D["T"]].drop(columns="first_report").reset_index(drop=True)   # see "Universe" above
    if fam:
        return D, list(BASE), FAM
    return D, BASE + [c for v in FAM.values() for c in v]


def known_label(tr, rb, T0, horizon_days):
    """Training label of rows tr as knowable on the first day of month T0: a recall of the box initiated within
    horizon_days after the first day of T+1 (the list date of row T) and public by the first day of T0."""
    return label_known_at(tr.assign(T=tr["T"] + 1), rb, cutoff_day=mi_to_day(T0), horizon_days=horizon_days)
