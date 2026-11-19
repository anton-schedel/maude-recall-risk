"""EXPLORATORY: sequence model. For each device-month (box, T) a GRU reads the box's last 24 monthly vectors
(months T-24 .. T-1: log reports, deaths, injuries, recalls made public, mean cross-fitted text score) plus the static
device-month features of complex_models.py, and predicts a recall initiated within 12 months after T. Same split and
evaluation as complex_models.py (train T 2013-07 .. 2016-12, labels known 2017-01; alarms 2017-01 .. 2020-12)."""
import sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, "/Users/antonschedel/Documents/projects/thesis/scripts/prediction")
from pred_eval import alarm_precision, event_coverage, summary, top_k_new
from pred_rules import PRED, VAL_START_MI, VAL_END_MI, mi_to_day, day_to_mi
from replay import label_known_at

S = "/Users/antonschedel/Documents/projects/thesis/data/prediction/exploratory/"
BOX = ["firm_key", "product_code"]; AS = VAL_START_MI - 12; END = mi_to_day(VAL_END_MI + 1) - 1
M0, M1, W = 2011 * 12, VAL_END_MI + 1, 24
t00 = time.time(); log = lambda *a: print(f"[{(time.time() - t00) / 60:5.1f} min]", *a, flush=True)
torch.manual_seed(0); np.random.seed(0)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
# ---- device-month table (as complex_models.py)
P = pd.read_parquet(PRED / "panel_D_all.parquet"); P["has_prob"] = (P.problem != "").astype(int)
D = (P.groupby([*BOX, "T"]).agg(p3=("p3", "sum"), p12=("p12", "sum"), p12_max=("p12", "max"), growth_max=("growth", "max"),
                                prr_max=("prr", "max"), new_codes=("new_code", "sum"), n_problems=("has_prob", "sum"),
                                vol12=("vol12", "first"), death12=("death12", "first"), injury12=("injury12", "first"),
                                hist36=("hist36", "first"), hist60=("hist60", "first"), months_since_recall=("months_since_recall", "first"),
                                days_to_next=("days_to_next", "first"))
     .reset_index()); del P
D["problem"] = ""
BASE = ["p3", "p12", "p12_max", "growth_max", "prr_max", "new_codes", "n_problems", "vol12", "death12", "injury12", "hist36", "hist60", "months_since_recall"]
boxes = D[BOX].drop_duplicates().reset_index(drop=True); boxes["bid"] = np.arange(len(boxes))
D = D.merge(boxes, on=BOX)
# ---- monthly sequence tensor [box, month, feature]
F = 5; X = np.zeros((len(boxes), M1 - M0, F), np.float32)
bd = pd.read_parquet(PRED / "box_dev_D.parquet").merge(boxes, on=BOX)
bd = bd[(bd.mi >= M0) & (bd.mi < M1)]
X[bd.bid.values, bd.mi.values - M0, 0] = np.log1p(bd.n.values); X[bd.bid.values, bd.mi.values - M0, 1] = np.log1p(bd.n_death.values)
X[bd.bid.values, bd.mi.values - M0, 2] = np.log1p(bd.n_injury.values)
rec = pd.read_parquet(PRED / "recalls.parquet")
rb = pd.read_parquet(PRED / "recall_boxes.parquet").merge(rec[["res_event_number", "day_init", "day_public"]], on="res_event_number")
pub = rb.merge(boxes, on=BOX).assign(mi=lambda d: d.day_public.map(day_to_mi))
pub = pub[(pub.mi >= M0) & (pub.mi < M1)].groupby(["bid", "mi"]).size().reset_index(name="c")
X[pub.bid.values, pub.mi.values - M0, 3] = pub.c.values
try:
    import os
    if os.path.exists(S + "text_crossfit_devmonth.parquet"):
        t = pd.read_parquet(S + "text_crossfit_devmonth.parquet")[[*BOX, "T", "txt_mean3"]].merge(boxes, on=BOX)
        # txt_mean3 at T covers months T-3 .. T-1; use it as the value of month T-1 (visible before T)
        t = t[(t["T"] - 1 >= M0) & (t["T"] - 1 < M1)]
        X[t.bid.values, t["T"].values - 1 - M0, 4] = t.txt_mean3.fillna(-1).values
except Exception as e:
    print("no text channel:", e)
X = np.nan_to_num(X, nan=-1.0); log("tensor", X.shape)
h = rb.merge(rb[[*BOX, "res_event_number", "day_public"]], on=BOX, suffixes=("", "_o"))
h = h[(h.res_event_number_o != h.res_event_number) & (h.day_public_o < h.day_init) & (h.day_public_o >= h.day_init - 1096)]
WH = set(h.res_event_number)
mu = D[BASE].mean(); sd = D[BASE].std().replace(0, 1)
Xt = torch.tensor(X)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(F, 64, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(64 + len(BASE), 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, seq, stat):
        _, hN = self.gru(seq)
        return self.mlp(torch.cat([hN[-1], stat], 1)).squeeze(1)


def batch(rows):
    idx = torch.tensor(rows.bid.values); t = torch.tensor(rows["T"].values - M0)
    ar = torch.arange(-W, 0)
    seq = Xt[idx[:, None], (t[:, None] + ar[None, :]).clamp(min=0)]
    stat = torch.tensor(((rows[BASE] - mu) / sd).clip(-10, 10).values, dtype=torch.float32)
    return seq.to(dev), stat.to(dev)


def train(trn, y, epochs=int(__import__("os").environ.get("EPOCHS", 3)), bs=2048):
    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    pos = trn[y.values == 1]; neg = trn[y.values == 0]
    for ep in range(epochs):
        d = pd.concat([pos, neg.sample(min(len(neg), 5 * len(pos)), random_state=ep)]).sample(frac=1, random_state=ep)
        yy = torch.tensor(y.loc[d.index].values, dtype=torch.float32)
        net.train(); tot = 0
        for i in range(0, len(d), bs):
            seq, stat = batch(d.iloc[i:i + bs])
            loss = nn.functional.binary_cross_entropy_with_logits(net(seq, stat), yy[i:i + bs].to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(seq)
        log(f"epoch {ep}: loss {tot / len(d):.4f} on {len(d):,}")
    return net


@torch.no_grad()
def predict(net, rows, bs=8192):
    net.eval(); out = []
    for i in range(0, len(rows), bs):
        seq, stat = batch(rows.iloc[i:i + bs]); out.append(torch.sigmoid(net(seq, stat)).float().cpu().numpy())
    return np.concatenate(out)


tr = D[(D["T"] >= 2013 * 12 + 6) & (D["T"] + 12 <= AS)]
y = label_known_at(tr, rb, cutoff_day=mi_to_day(AS), horizon_days=365)
net = train(tr, y)
V = D[(D["T"] >= AS) & (D["T"] <= VAL_END_MI)].copy()
V["GRU sequence model"] = predict(net, V)
V["recall in the last 36 months"] = V.hist36 + V.vol12 / 1e9
V["random"] = np.random.default_rng(0).random(len(V))
rows = []
for k in (5, 20, 100):
    for nm in ["random", "recall in the last 36 months", "GRU sequence model"]:
        a = top_k_new(V, nm, k, cooldown_months=12, unit="device"); prec = alarm_precision(a, 365, END)
        cov = event_coverage(a, rb, mi_to_day(VAL_START_MI), END, max_lead_days=365)
        r = {"k": k, "score": nm, "precision": prec}
        for sp, cc in (("all", cov), ("no history", cov[~cov.res_event_number.isin(WH)])):
            r[sp] = summary(cc)["caught_share"]
        rows.append(r)
R = pd.DataFrame(rows); pd.set_option("display.width", 200)
print(R.pivot_table(index="score", columns="k", values=["all", "no history", "precision"]).round(3).to_string())
R.to_csv(S + "seq_model_e10.csv", index=False)
yrows = []
for yr in (2018, 2019, 2020):
    T0 = yr * 12
    trY = D[(D["T"] >= 2013 * 12 + 6) & (D["T"] + 12 <= T0)]
    netY = train(trY, label_known_at(trY, rb, cutoff_day=mi_to_day(T0), horizon_days=365))
    Xy = D[D["T"] == T0 - 1].copy(); Xy["s"] = predict(netY, Xy)
    L = Xy.sort_values(["s", "vol12"], ascending=False).reset_index(drop=True); L["rank"] = np.arange(len(L))
    evs = rb[(rb.day_init >= mi_to_day(T0)) & (rb.day_init < mi_to_day(T0 + 12))]
    best = evs.merge(L[[*BOX, "rank"]], on=BOX).groupby("res_event_number")["rank"].min()
    for N in (100, 500, 1000, 2000):
        yrows.append({"N": N, "events": evs.res_event_number.nunique(), "caught": int((best < N).sum()),
                      "caught_nohist": int(((best < N) & ~best.index.isin(WH)).sum()), "n_nohist": sum(e not in WH for e in evs.res_event_number.unique())})
Y = pd.DataFrame(yrows).groupby("N").sum().reset_index()
Y["caught %"] = (100 * Y.caught / Y.events).round(1); Y["no-history %"] = (100 * Y.caught_nohist / Y.n_nohist).round(1)
print(Y.to_string(index=False)); Y.to_csv(S + "seq_model_yearly.csv", index=False)
