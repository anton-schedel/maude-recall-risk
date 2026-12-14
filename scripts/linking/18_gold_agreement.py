#!/usr/bin/env python3
"""Gold set agreement: the human annotators, Claude Opus 5.5 and the two judges compared with each other, question by
question, at three levels of strictness (decided with the supervisor, 2026-12-14: neighbouring labels such as
UNRELATED / UNCLEAR or RELATED_PROBLEM / SAME_PROBLEM are not the same kind of disagreement as UNRELATED / SAME_PROBLEM).

Each answer is put on an ordered scale of three levels (LEVELS below). Per pair of readers:
  exact       same original label
  one step    the two levels differ by at most one (only opposite ends count as disagreement)
  lenient     both at level >= 1 or both at level 0   (problem: connected or not; device: same line or not)
  strict      both at level 2 or both below           (problem: SAME_PROBLEM or not; the definition of a confirmed warning)
with Cohen's kappa for the two cuts and the linear weighted kappa for the three levels. Then the problem question by
judge verdict (both / one / no judge SAME_PROBLEM) against what the humans and Opus say.

Reliability and the formal test, as fixed in the annotation protocol (methodology document, D5):
  Krippendorff's alpha (Krippendorff 2011)  between the humans and over all readers, nominal on the original labels and
                                            ordinal on the three levels; 90% interval from a bootstrap over pairs
  alt-test (Calderon, Reichart & Dror 2025) per model and per human left out: on how many pairs does the model agree
                                            with the other human at least as well as the left-out human does (rho_f against
                                            rho_h); H0: rho_f <= rho_h - epsilon, paired t-test on W_h - W_f, Benjamini-
                                            Yekutieli correction (q 0.05), winning rate omega = share of humans with H0
                                            rejected, pass at omega >= 0.5. The paper asks for at least three annotators;
                                            with two the test is defined but only compares the model with each of them.

Input: data/gold/<set>/<set>_key.csv (judges), <set>_human_answers.csv (15), <set>_opus55.jsonl (14 with SET, MODEL).
Output: data/gold/<set>/<set>_agreement.txt, <set>_agreement_<question>.csv (long table), <set>_alt_test.csv,
        <set>_agreement_problem.png
Usage: .venv/bin/python scripts/linking/18_gold_agreement.py [g2]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import ROOT  # noqa: E402

SET = sys.argv[1] if len(sys.argv) > 1 else "g2"
G = ROOT / "data" / "gold" / SET
QN = {"q1": "device_match", "q2": "problem_match", "q3": "known_recall", "q4": "recall_response"}
LEVELS = {"device_match": {"DIFFERENT_FIRM": 0, "UNCLEAR": 0, "SAME_FIRM_OTHER_PRODUCT": 0, "SAME_FAMILY": 1, "SAME_PRODUCT": 2},
          "problem_match": {"UNRELATED": 0, "UNCLEAR": 0, "RELATED_PROBLEM": 1, "SAME_PROBLEM": 2}}
MEASURES = ["exact", "one step", "lenient", "strict", "kappa weighted", "kappa lenient", "kappa strict"]

K = pd.read_csv(G / f"{SET}_key.csv", dtype=str, keep_default_na=False).set_index("gid")
H = pd.read_csv(G / f"{SET}_human_answers.csv", dtype=str, keep_default_na=False)
O = pd.DataFrame([{"gid": d["gid"], **(d["answer"] or {})} for d in map(json.loads, (G / f"{SET}_opus55.jsonl").open())]).set_index("gid")
humans = sorted(H.annotator.unique())
READERS = humans + ["Opus", "Qwen", "Gemma"]
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


def answers(q):
    name = QN[q]
    D = pd.DataFrame({**{h: H[H.annotator == h].set_index("gid")[q] for h in humans},
                      "Opus": O[name].astype(str), "Qwen": K[name + "_qwen"], "Gemma": K[name + "_gemma"]}).loc[K.index]
    assert not (D == "").any().any(), f"{q}: missing answers"
    return D


def kappa(a, b):
    return 1.0 if a.equals(b) else float(cohen_kappa_score(a, b)) if a.nunique() + b.nunique() > 2 else float("nan")


def pairwise(D, X):
    rows = []
    for a in READERS:
        for b in READERS:
            d = (X[a] - X[b]).abs()
            rows.append({"reader_a": a, "reader_b": b, "exact": (D[a] == D[b]).mean(), "one step": (d <= 1).mean(),
                         "lenient": ((X[a] >= 1) == (X[b] >= 1)).mean(), "strict": ((X[a] == 2) == (X[b] == 2)).mean(),
                         "opposite ends": int((d == 2).sum()), "kappa weighted": cohen_kappa_score(X[a], X[b], weights="linear") if a != b else 1.0,
                         "kappa lenient": kappa(X[a] >= 1, X[b] >= 1), "kappa strict": kappa(X[a] == 2, X[b] == 2)})
    return pd.DataFrame(rows)


def matrix(P, m, pct=True):
    M = P.pivot(index="reader_a", columns="reader_b", values=m).loc[READERS, READERS]
    return (100 * M).round().astype(int) if pct else M.round(2)


say(f"gold set {SET}: {len(K)} pairs, readers {', '.join(READERS)}")
tables = {}
for q in ("q2", "q1"):
    name = QN[q]
    D = answers(q)
    X = D.apply(lambda s: s.map(LEVELS[name]))
    P = pairwise(D, X)
    P.to_csv(G / f"{SET}_agreement_{name}.csv", index=False)
    tables[name] = (D, X, P)
    say(f"\n===== {name}: levels {LEVELS[name]}")
    say("labels given:\n" + D.apply(lambda s: s.value_counts()).fillna(0).astype(int).to_string())
    for m in MEASURES:
        say(f"\n{m}" + (" (% of pairs)" if "kappa" not in m else "") + "\n" + matrix(P, m, "kappa" not in m).to_string())
    say("\nopposite ends (number of pairs)\n" + matrix(P, "opposite ends", False).astype(int).to_string())

for q in ("q3", "q4"):                       # two levels only: an earlier recall named / a recall response, or not
    name = QN[q]
    D = answers(q)
    Y = D.apply(lambda s: s.str.match(r"\d") if q == "q3" else s == "YES")
    say(f"\n===== {name}: {'an earlier recall is named' if q == 'q3' else 'YES'} or not")
    say("readers saying yes: " + ", ".join(f"{r} {int(Y[r].sum())}" for r in READERS))
    say("agreement (% of pairs)\n" + pd.DataFrame({a: {b: round(100 * (Y[a] == Y[b]).mean()) for b in READERS} for a in READERS}).loc[READERS, READERS].to_string())

D, X, P = tables["problem_match"]
judges = pd.Series(np.select([(X.Qwen == 2) & (X.Gemma == 2), (X.Qwen == 2) | (X.Gemma == 2)], ["both judges SAME", "one judge SAME"], "no judge SAME"),
                   index=X.index, name="judges")
order = ["both judges SAME", "one judge SAME", "no judge SAME"]
say("\n===== problem_match by judge verdict (number of pairs)")
for r in humans + ["Opus"]:
    say(f"\n{r}\n" + pd.crosstab(judges, D[r]).reindex(order).fillna(0).astype(int).to_string())
if len(humans) >= 2:
    n1, n2 = (X[humans] >= 1).sum(axis=1), (X[humans] == 2).sum(axis=1)
    lab = lambda n, w: n.map(lambda v: f"all humans {w}" if v == len(humans) else f"no human {w}" if v == 0 else f"some humans {w}")
    say("\nhumans, lenient (connected = RELATED_PROBLEM or SAME_PROBLEM)\n" + pd.crosstab(judges, lab(n1, "connected")).reindex(order).fillna(0).astype(int).to_string())
    say("\nhumans, strict (SAME_PROBLEM)\n" + pd.crosstab(judges, lab(n2, "SAME")).reindex(order).fillna(0).astype(int).to_string())


def kripp(X, ordinal):
    """Krippendorff's alpha for complete data; X: pairs x readers, values = categories (ordinal: sortable levels)"""
    cats = sorted(pd.unique(X.to_numpy().ravel()))
    idx = {c: i for i, c in enumerate(cats)}
    V = np.vectorize(idx.get)(X.to_numpy())
    m, k = V.shape[1], len(cats)
    cnt = np.stack([(V == c).sum(axis=1) for c in range(k)], axis=1).astype(float)          # pairs x categories
    o = (cnt.T @ cnt - np.diag(cnt.sum(axis=0))) / (m - 1)                                   # coincidence matrix
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if ordinal:
        cum = np.cumsum(n_c)
        d = np.array([[(cum[max(a, b)] - cum[min(a, b)] + n_c[min(a, b)] - (n_c[a] + n_c[b]) / 2) ** 2 if a != b else 0.0
                       for b in range(k)] for a in range(k)])
    else:
        d = 1.0 - np.eye(k)
    De = (np.outer(n_c, n_c) * d).sum() / (n - 1)
    return float("nan") if De == 0 else 1 - (o * d).sum() / De


def alpha_ci(X, ordinal, B=2000, seed=20261214):
    rng = np.random.default_rng(seed)
    bs = [kripp(X.iloc[rng.integers(0, len(X), len(X))], ordinal) for _ in range(B)]
    lo, hi = np.nanpercentile(bs, [5, 95])
    return f"{kripp(X, ordinal):.2f} ({lo:.2f} .. {hi:.2f})"


def alt_test(f, HX, eps):
    """f: the model's answers, HX: the humans' answers (same coding). Returns rho_f, rho_h, p per left-out human, omega."""
    from scipy import stats
    res = []
    for j in HX.columns:
        others = HX.drop(columns=j)
        s_f = others.eq(f, axis=0).mean(axis=1)                 # share of the other humans the model matches (ACC)
        s_h = others.eq(HX[j], axis=0).mean(axis=1)
        w_f, w_h = (s_f >= s_h).astype(float), (s_h >= s_f).astype(float)
        d = w_h - w_f
        sd = d.std(ddof=1)
        t = (d.mean() - eps) / (sd / np.sqrt(len(d))) if sd > 0 else (-np.inf if d.mean() < eps else np.inf)
        res.append((j, w_f.mean(), w_h.mean(), float(stats.t.cdf(t, len(d) - 1))))
    ps = sorted(r[3] for r in res)
    mm = len(ps)
    thr = [(i + 1) / mm * 0.05 / sum(1 / x for x in range(1, mm + 1)) for i in range(mm)]
    cut = max([ps[i] for i in range(mm) if ps[i] <= thr[i]], default=-1)
    return res, float(np.mean([r[3] <= cut for r in res]))


if len(humans) >= 2:
    say("\n===== Krippendorff's alpha, 90% interval (bootstrap over pairs)")
    rows = []
    for name, (D, X, _) in tables.items():
        for grp, cols in [("humans", humans), ("humans + Opus", humans + ["Opus"]), ("humans + Qwen", humans + ["Qwen"]),
                          ("humans + Gemma", humans + ["Gemma"]), ("judges", ["Qwen", "Gemma"]), ("all readers", READERS)]:
            rows.append({"question": name, "readers": grp, "nominal, original labels": alpha_ci(D[cols], False),
                         "ordinal, three levels": alpha_ci(X[cols], True), "lenient cut": alpha_ci(X[cols] >= 1, False),
                         "strict cut": alpha_ci(X[cols] == 2, False)})
    say(pd.DataFrame(rows).to_string(index=False))
    say(f"\n===== alt-test (Calderon et al. 2025) with {len(humans)} human annotators" +
        (" (the paper asks for at least three: read as a comparison with each human, not as the formal gate)" if len(humans) < 3 else ""))
    rows = []
    for name, (D, X, _) in tables.items():
        codings = {"original labels": D, "three levels": X, "lenient cut": X >= 1, "strict cut": X == 2}
        cands = {"Opus": lambda C: C["Opus"], "Qwen": lambda C: C["Qwen"], "Gemma": lambda C: C["Gemma"]}
        for cname, C in codings.items():
            cc = dict(cands)
            if cname == "strict cut":
                cc["both judges same"] = lambda C: C["Qwen"] & C["Gemma"]
            if cname == "lenient cut":                      # the judges' strict verdict read as the humans' "connected"
                cc["both judges same, as connected"] = lambda C: (X["Qwen"] == 2) & (X["Gemma"] == 2)
            for mname, get in cc.items():
                row = {"question": name, "coding": cname, "model": mname}
                for eps in (0.2, 0.15, 0.1):
                    res, omega = alt_test(get(C), C[humans], eps)
                    if eps == 0.2:
                        row["rho (advantage prob.)"] = round(float(np.mean([r[1] for r in res])), 2)
                        for j, rf, rh, _ in res:
                            row[f"without {j}: rho_f / rho_h"] = f"{rf:.2f} / {rh:.2f}"
                    row[f"omega eps {eps}"] = omega
                    row[f"p eps {eps}"] = " ".join(f"{r[3]:.3f}" for r in res)
                rows.append(row)
    A = pd.DataFrame(rows)
    A.to_csv(G / f"{SET}_alt_test.csv", index=False)
    say(A.drop(columns=[c for c in A.columns if c.startswith("p eps")]).to_string(index=False))
(G / f"{SET}_agreement.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

# figure: the problem question, reader by reader, at three levels of strictness (one sequential hue, value in every cell)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

cmap = LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be"])
panels = [("exact", "Same label"), ("lenient", "Same side: connected or not"), ("one step", "At most one step apart")]
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9), constrained_layout=True)
for ax, (m, title) in zip(axes, panels):
    M = matrix(P, m).to_numpy()
    ax.imshow(np.where(np.eye(len(READERS), dtype=bool), np.nan, M), cmap=cmap, vmin=20, vmax=100)
    for i in range(len(READERS)):
        for j in range(len(READERS)):
            if i != j:
                ax.text(j, i, f"{M[i, j]}", ha="center", va="center", fontsize=12, color="white" if M[i, j] >= 78 else "#1f2933")
    ax.set_xticks(range(len(READERS)), READERS, fontsize=10.5)
    ax.set_yticks(range(len(READERS)), READERS, fontsize=10.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(READERS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(READERS)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel(title, fontsize=12, labelpad=10)
fig.suptitle(f"Does the report describe the recall's problem? Agreement between readers, % of {len(K)} pairs", fontsize=13, x=0.01, ha="left")
fig.savefig(G / f"{SET}_agreement_problem.png", dpi=180, facecolor="white")
print(f"-> {G / f'{SET}_agreement.txt'}, {SET}_agreement_<question>.csv, {SET}_agreement_problem.png")
