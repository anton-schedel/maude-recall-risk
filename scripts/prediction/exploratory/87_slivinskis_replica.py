"""EXPLORATORY (baselines section 49): the case-control design of Slivinskis et al. (West J Emerg Med 2025) with plain
MAUDE report counts instead of Google Trends / PubMed. Cases: Class I recall events initiated 2017-2019; controls 4:1,
never recalled: (A) random registered owner x product code units, (B) random MAUDE device boxes.
Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/87_slivinskis_replica.py"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
import reglist  # noqa: E402
from pred_rules import PRED, day_to_mi, mi_to_day  # noqa: E402

BOX = ["firm_key", "product_code"]
rng = np.random.default_rng(0)
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet")[["res_event_number", *BOX]].drop_duplicates()
dev = pd.read_parquet(PRED / "box_dev_D.parquet")
k = dev[BOX].drop_duplicates().reset_index(drop=True); k["_i"] = np.arange(len(k))
MI0 = dev.mi.min()
M = dev.mi.max() - MI0 + 2
g = {c: np.zeros((len(k), M), np.float32) for c in ("n", "n_death", "n_injury")}
d = dev.merge(k, on=BOX)
for c in g:
    np.add.at(g[c], (d._i.values, d.mi.values - MI0 + 1), d[c].values)
cs = {c: a.cumsum(1) for c, a in g.items()}


def feats(box_idx, ref_day, lead):
    """box_idx: list of arrays of box rows per unit (empty = unit not in MAUDE); window = the 60 months ending `lead` months
    before the reference day (the report stream starts 2013-01, so early windows are shorter)"""
    out = []
    for ix, rd in zip(box_idx, ref_day):
        j = int(np.clip(day_to_mi(int(rd)) - lead - MI0, 0, M - 1))
        if len(ix) == 0:
            out.append((0, 0, 0, 0)); continue
        j0 = max(j - 60, 0); j12 = max(j - 12, 0)
        out.append(((cs["n"][ix, j] - cs["n"][ix, j0]).sum(), (cs["n_death"][ix, j] - cs["n_death"][ix, j0]).sum(),
                    (cs["n_injury"][ix, j] - cs["n_injury"][ix, j0]).sum(), (cs["n"][ix, j] - cs["n"][ix, j12]).sum()))
    return np.array(out, float)


cases = rec[(rec.cls == "Class I") & (rec.day_init >= mi_to_day(2017 * 12)) & (rec.day_init < mi_to_day(2020 * 12))][["res_event_number", "day_init"]]
m = {e: np.array(sorted(set(v))) for e, v in rb.merge(k, on=BOX).groupby("res_event_number")._i}
case_idx = [m.get(e, np.array([], int)) for e in cases.res_event_number]
print(f"cases: {len(cases)} Class I recall events 2017-2019; with a MAUDE box {sum(len(i) > 0 for i in case_idx)}")
recalled_boxes = set(map(tuple, rb[BOX].values))
never = k[[t not in recalled_boxes for t in zip(k.firm_key, k.product_code)]]
ko = reglist.key_owner()
ko = ko[~ko.g.str.startswith("self:")]
L = reglist.products().drop_duplicates(["owner", "product_code"])
own_box = {t: np.array(sorted(set(v))) for t, v in k.merge(ko, on="firm_key").groupby(["g", "product_code"])._i}
rec_owner_units = set()                                      # owner x code pairs with any recall (through the boxes' owners)
for (o, c), ix in own_box.items():
    if any((k.firm_key[i], k.product_code[i]) in recalled_boxes for i in ix):
        rec_owner_units.add((o, c))
n_ctrl = 4 * len(cases)
ctrlB = never.sample(n_ctrl, random_state=0)
ctrlB_idx = [np.array([i]) for i in ctrlB._i.values]
La = L[[t not in rec_owner_units for t in zip(L.owner, L.product_code)]].sample(n_ctrl, random_state=0)
ctrlA_idx = [own_box.get(t, np.array([], int)) for t in zip(La.owner, La.product_code)]
ref_ctrl = rng.choice(cases.day_init.values, n_ctrl)
y = np.r_[np.ones(len(cases)), np.zeros(n_ctrl)]
for nm, cidx in (("A: controls = random registered devices", ctrlA_idx), ("B: controls = random MAUDE device boxes", ctrlB_idx)):
    print(f"\n== {nm} (controls in MAUDE: {np.mean([len(i) > 0 for i in cidx]):.1%}; cases in MAUDE: {np.mean([len(i) > 0 for i in case_idx]):.1%})")
    for lead in (3, 6, 12):
        X = np.vstack([feats(case_idx, cases.day_init.values, lead), feats(cidx, ref_ctrl, lead)])
        se, sp, au = [], [], []
        for r in range(50):
            p = np.random.default_rng(r).permutation(len(y)); te, tr = p[:len(y) // 5], p[len(y) // 5:]
            s = RandomForestRegressor(n_estimators=200, random_state=r, n_jobs=4).fit(X[tr], y[tr]).predict(X[te])
            se.append(((s >= 0.5) & (y[te] == 1)).sum() / max((y[te] == 1).sum(), 1)); sp.append(((s < 0.5) & (y[te] == 0)).sum() / max((y[te] == 0).sum(), 1))
            au.append(roc_auc_score(y[te], s))
        anyrep = X[:, 0] > 0
        print(f"   T-{lead:<2d} random forest on 4 count features: sensitivity {np.mean(se):.0%}, specificity {np.mean(sp):.0%}, AUC {np.mean(au):.3f} | "
              f"rule 'any report in the window': sensitivity {anyrep[y == 1].mean():.0%}, specificity {(~anyrep[y == 0]).mean():.0%} | "
              f"rule '>= 20 reports': sensitivity {(X[y == 1, 0] >= 20).mean():.0%}, specificity {(X[y == 0, 0] < 20).mean():.0%} | AUC of the report count alone {roc_auc_score(y, X[:, 0]):.3f}")
