"""Owner of every device box (company key x product code), for a list with one entry per owner x product code
(baselines sections 68, 73, 74).

Why per box and not per key: a box on a name-only key can hold reports with a wrong firm name but the right
registration number; such a box is a second copy of a real device and must fall to the real owner.
Rules, in this order (`via` names the one that applied):
  key_number   the key is a registration number that a listing ties to an owner
  box_number   the most frequent registration number of the box's reports does
  key_name     the key's report names equal (normalised) the names of exactly one owner
  number       no listing knows the number: the registration number itself is the owner ("R:<number>"), so the
               boxes that share it fall together
  name_match   scored name match against the names of owners that list the box's product code, score at least
               NAME_MIN; only a single best owner is taken. NAME_MIN = 0.75: in a read sample of 40 recall-linked
               matches at the calibrated cutoff of the linking study (0.3) 5 were wrong, all with a score below 0.72
               (section 74). A wrong match would hide a real device, a missed one leaves a possible duplicate.
  self         nothing found: the key stays its own owner
Listings: openFDA 2026-10-27 (`reglist`) and FDA's download files of February 2013 (Internet Archive capture of
2013-02-01, data/external/fda_reglist_2013-02/). A 2013 owner is renamed to today's owner number when all its sites
that are still registered belong to one owner today. Limit: ownership is that of the listings, not of the list date.
Everything used is on the reports or in the listings; no recall is used.
Output: data/prediction/exploratory/bench/box_owner.parquet (firm_key, product_code, owner, via, owner13, reg).

Which boxes are ONE list entry is decided by `entries()`, not by the owner alone (section 75). Today's owner projects
later take-overs back (Wright Medical and Stryker, merged in 2020, would be one entry in 2017). So two boxes of a
product code are one entry only with evidence that was there on every list date:
  - the same most frequent registration number on their reports received before the list year, or
  - the same owner (today's listing or the listing of February 2013) AND a manufacturer-report name of one box
    resembles one of the other (score >= 0.5), both names used before the list year: two signals that agree.
Boxes under one owner whose names do not resemble each other stay separate entries: they are either a firm bought
later (not one firm on the list date) or one firm under two unlike names, and the data cannot tell which. They are
written to bench/box_entries_open_<year>.csv. `93_owner_pairs_llm.py` lets a model judge those that can meet on a
list, and web research checked the unsure ones and every take-over year (bench/owner_pairs_research.csv, with a
source per pair). A pair is joined as "model judgment" when the research verified it, or the model was sure and the
research did not contradict it; for a take-over only from the first full year after the deal closed.
Usage: .venv/bin/python -W ignore scripts/prediction/exploratory/owners.py   (rebuilds and prints the shares)"""
import os
import sys

import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/prediction/exploratory")
sys.path.insert(0, ROOT + "/scripts/linking")
import reglist  # noqa: E402
from pred_rules import PRED, calibrated_cutoff  # noqa: E402
from rules import NAME_DECAY_DEFAULT, IdfFirmMatcher, norm_firm  # noqa: E402

D13 = ROOT + "/data/external/fda_reglist_2013-02/"
OUT = reglist.OUT + "box_owner.parquet"
BOX = ["firm_key", "product_code"]
NAME_MIN = 0.75
strip = lambda x: "" if pd.isna(x) else str(x).split(".")[0].lstrip("0")  # pandas 3 reads a missing number as NaN, not None


def _read13(name):
    return pd.read_csv(D13 + name + ".zip", sep="|", dtype=str, encoding="latin-1", on_bad_lines="skip", quoting=3).fillna("")


def lookups():
    """(number -> owner, normalised name -> owner, owner x product code pairs), 2026 listing first, then 2013."""
    n26, m26 = reglist.owner_lookups()
    P26 = reglist.products()
    own26 = set(P26.owner.astype(str)) | set(map(str, n26.values()))
    R = _read13("registration").merge(_read13("owner_operator")[["REG_KEY", "OWNER_OPERATOR_NUMBER", "FIRM_NAME"]].drop_duplicates("REG_KEY"), on="REG_KEY")
    today = {}
    for reg, fei, o in zip(R.REGISTRATION_NUMBER, R.FEI_NUMBER, R.OWNER_OPERATOR_NUMBER):
        for v in (strip(reg), strip(fei)):
            if v and v in n26:
                today.setdefault(o, set()).add(str(n26[v]))
    canon = lambda o: o if o in own26 else (next(iter(today[o])) if len(today.get(o, ())) == 1 else o)
    number = {}
    for reg, fei, o in zip(R.REGISTRATION_NUMBER, R.FEI_NUMBER, R.OWNER_OPERATOR_NUMBER):
        for v in (strip(reg), strip(fei)):
            if v:
                number[v] = canon(o)
    n13 = {}
    for reg, fei, o in zip(R.REGISTRATION_NUMBER, R.FEI_NUMBER, R.OWNER_OPERATOR_NUMBER):
        for v in (strip(reg), strip(fei)):
            if v:
                n13[v] = o
    m13raw = pd.concat([R[["NAME", "OWNER_OPERATOR_NUMBER"]].set_axis(["n", "o"], axis=1), R[["FIRM_NAME", "OWNER_OPERATOR_NUMBER"]].set_axis(["n", "o"], axis=1)])
    m13raw["n"] = m13raw.n.map(norm_firm)
    lookups.y2013 = (n13, m13raw[m13raw.n != ""].drop_duplicates().groupby("n").o.agg(lambda s: s.iloc[0] if s.nunique() == 1 else None).dropna().to_dict())
    number.update({k: str(v) for k, v in n26.items()})
    n = pd.concat([R[["NAME", "OWNER_OPERATOR_NUMBER"]].set_axis(["n", "o"], axis=1), R[["FIRM_NAME", "OWNER_OPERATOR_NUMBER"]].set_axis(["n", "o"], axis=1)])
    n["n"], n["o"] = n.n.map(norm_firm), n.o.map(canon)
    name = n[n.n != ""].drop_duplicates().groupby("n").o.agg(lambda s: s.iloc[0] if s.nunique() == 1 else None).dropna().to_dict()
    name.update({k: str(v) for k, v in m26.items()})
    L13 = _read13("listing_pcd")
    pairs = pd.concat([P26[["owner", "product_code"]].astype(str),
                       pd.DataFrame({"owner": L13.OWNER_OPERATOR_NUMBER.map(canon), "product_code": L13.PRODUCT_CODE})]).drop_duplicates()
    return number, name, pairs[(pairs.owner != "") & (pairs.product_code.str.len() == 3)]


def build(name_match=True):
    number, name, pairs = lookups()
    bn = pd.read_parquet(PRED / "box_names.parquet")
    fk = pd.read_parquet(PRED / "firm_keys.parquet").groupby("firm_key").mfr_n.agg(lambda s: sorted({norm_firm(x) for x in s} - {""}))
    B = bn.groupby(BOX, as_index=False).agg(reg=("reg_no_dom", "first"), names=("mfr_n", lambda s: sorted({norm_firm(x) for x in s} - {""})))
    owner_names = {}
    for n, o in name.items():
        owner_names.setdefault(o, []).append(n)
    names = sorted(name)
    nid = {n: i for i, n in enumerate(names)}
    cand = {c: sorted({nid[n] for o in g.owner for n in owner_names.get(o, [])}) for c, g in pairs.groupby("product_code")}
    M, cut = IdfFirmMatcher(names, mode="min", decay=NAME_DECAY_DEFAULT), max(NAME_MIN, calibrated_cutoff("min"))
    n13, m13 = lookups.y2013
    out, o13 = [], []
    for key, code, reg, bnames in zip(B.firm_key, B.product_code, B.reg, B.names):
        kn, bx = (strip(key[2:]) if key.startswith("F:") else ""), strip(reg)
        f13 = {m13[n] for n in fk.get(key, []) if n in m13}
        o13.append(n13.get(bx) or n13.get(kn) or (f13.pop() if len(f13) == 1 else None))
        if kn in number:
            out.append((number[kn], "key_number")); continue
        if bx in number:
            out.append((number[bx], "box_number")); continue
        found = {name[n] for n in fk.get(key, []) if n in name}
        if len(found) == 1:
            out.append((found.pop(), "key_name")); continue
        if kn or bx:
            out.append(("R:" + (kn or bx), "number")); continue
        best = {}
        if name_match and code in cand:
            for n in set(bnames) | set(fk.get(key, [])):
                for _, nm, sc in M.match(n, code, cand[code], cut):
                    best[name[nm]] = max(best.get(name[nm], (0, ""))[0], sc), nm
        top = sorted(best.items(), key=lambda t: -t[1][0])
        if top and (len(top) == 1 or top[0][1][0] > top[1][1][0]):
            out.append((top[0][0], "name_match")); continue
        out.append(("self:" + key, "self"))
    B["owner"], B["via"], B["owner13"], B["reg"] = [o for o, _ in out], [v for _, v in out], o13, B.reg.map(strip)
    B[[*BOX, "owner", "via", "owner13", "reg"]].to_parquet(OUT, index=False)
    return B[[*BOX, "owner", "via", "owner13", "reg"]]


NAME_EVIDENCE = 0.5
RESEARCH = reglist.OUT + "owner_pairs_research.csv"


def number_counts():
    """firm_key, product_code, num, year, n: manufacturer reports of a box by registration number and year received."""
    path = reglist.OUT + "box_number_counts.parquet"
    if os.path.exists(path):
        return pd.read_parquet(path)
    import glob
    from pred_rules import mi_to_day
    R = pd.concat([pd.read_parquet(f, columns=["product_code", "reg_no", "mfr_n", "source", "day_received"]) for f in sorted(glob.glob(str(PRED / "reports" / "*.parquet")))])
    R = R[(R.source == "Manufacturer report") & (R.product_code != "")]
    R["num"] = R.reg_no.map(strip)
    cuts = {y: mi_to_day(y * 12) for y in range(2010, 2028)}
    R["year"] = pd.cut(R.day_received, [-1] + [cuts[y] for y in sorted(cuts)], labels=[y - 1 for y in sorted(cuts)], right=False).astype(float)
    fk = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]].drop_duplicates("mfr_n")
    R = R.merge(fk, on="mfr_n")
    C = R[R.num != ""].groupby([*BOX, "num", "year"]).size().rename("n").reset_index()
    C.to_parquet(path, index=False)
    N = R.groupby([*BOX, "mfr_n"]).year.min().rename("first_year").reset_index()      # year a name first appears on a box
    N.to_parquet(reglist.OUT + "box_name_years.parquet", index=False)
    return C


def entries(year):
    """firm_key, product_code -> entry for the lists of `year` (boxes with the same entry are one list entry) and why
    (`evidence`). The registration number of a box is the most frequent one on its manufacturer reports received
    before 1 January of `year`."""
    T = box_owner().drop(columns="reg")
    C = number_counts()
    dom = (C[C.year < year].groupby([*BOX, "num"]).n.sum().reset_index().sort_values("n", ascending=False)
           .drop_duplicates(BOX).rename(columns={"num": "reg"})[[*BOX, "reg"]])
    T = T.merge(dom, on=BOX, how="left")
    bn = pd.read_parquet(reglist.OUT + "box_name_years.parquet")       # written by number_counts()
    bn["n"] = bn.mfr_n.map(norm_firm)
    seen = bn[(bn.n != "") & (bn.first_year < year)]                  # only names used on the box before the list year
    names = seen.groupby(BOX).n.agg(lambda s: sorted(set(s))[:8]).to_dict()
    M = IdfFirmMatcher(sorted(set(bn.n) - {""}), mode="max", decay=NAME_DECAY_DEFAULT)
    entry, why, open_ = {}, {}, []
    judged = {}
    if os.path.exists(RESEARCH):       # 93_owner_pairs_llm.py + web research (section 77): verdicts on open pairs
        V = pd.read_csv(RESEARCH)
        has = V.relation_research.notna()
        rel = V.relation_research.where(has, V.relation_model)
        since = V.same_group_since_research.where(has, V.same_group_since_model)
        sure = (V.certainty == "verified") | ((V.certainty == "likely") & (V.confidence == "high")) | (~has & (V.confidence == "high"))
        V = V[sure & ((rel == "same_company") | ((rel == "same_group_after_takeover") & (since <= year)))]
        judged = {tuple(sorted((a, b))) for a, b in zip(V.a, V.b)}
    for code, g in T.groupby("product_code"):
        keys = list(g.firm_key)
        parent = {k: k for k in keys}

        def find(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k

        for v, h in g[g.reg.notna() & (g.reg != "")].groupby("reg"):
            ks = list(h.firm_key)
            for k in ks[1:]:
                if find(k) != find(ks[0]):
                    parent[find(k)] = find(ks[0]); why[(k, code)] = "report number"
        for col, label in (("owner", "owner today + names"), ("owner13", "owner 2013 + names")):
            for v, h in g[g[col].notna() & ~g[col].astype(str).str.startswith("self:")].groupby(col):
                ks = list(h.firm_key)
                for i, a in enumerate(ks):
                    for b in ks[i + 1:]:
                        if find(a) == find(b):
                            continue
                        if max([M.score_names(x, y) for x in names.get((a, code), []) for y in names.get((b, code), [])] or [0]) >= NAME_EVIDENCE:
                            parent[find(b)] = find(a); why[(b, code)] = label
                        elif tuple(sorted((a, b))) in judged:
                            parent[find(b)] = find(a); why[(b, code)] = "model judgment"
                        else:
                            open_.append((code, a, b, label.split(" +")[0]))
        for k in keys:
            entry[(k, code)] = code + ":" + find(k)
    T["entry"] = [entry[(k, c)] for k, c in zip(T.firm_key, T.product_code)]
    T["evidence"] = [why.get((k, c), "") for k, c in zip(T.firm_key, T.product_code)]
    entries.open = pd.DataFrame(open_, columns=["product_code", "a", "b", "same"]).drop_duplicates(["product_code", "a", "b"])
    return T[[*BOX, "entry", "evidence", "owner", "owner13", "reg"]]


def box_owner():
    return pd.read_parquet(OUT) if os.path.exists(OUT) else build()


if __name__ == "__main__":
    T = build()
    rb = pd.read_parquet(PRED / "recall_boxes.parquet")[BOX].drop_duplicates().merge(T, on=BOX, how="left")
    print("boxes", len(T), "| owners", T.owner.nunique())
    print("all boxes, share by rule:", T.via.value_counts(normalize=True).round(3).to_dict())
    print("recall-linked boxes, share by rule:", rb.via.fillna("not in box_names").value_counts(normalize=True).round(3).to_dict())
    for year in (2017, 2018, 2019):
        E = entries(year)
        E.to_parquet(reglist.OUT + f"box_entries_{year}.parquet", index=False)
        entries.open.to_csv(reglist.OUT + f"box_entries_open_{year}.csv", index=False)
        print(year, "entries", E.entry.nunique(), "for", len(E), "boxes | boxes joined to another by:", E[E.evidence != ""].evidence.value_counts().to_dict(),
              "| same owner, unlike names, left separate:", len(entries.open), "pairs")
