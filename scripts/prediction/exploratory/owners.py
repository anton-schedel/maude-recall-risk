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

Which boxes are ONE list entry is decided by `entries()`, not by the owner alone (sections 75, 77, 85). Today's owner
projects later take-overs back (Wright Medical and Stryker, merged in 2020, would be one entry in 2017). Two boxes of a product
code are one entry on one of these grounds, the first that applies:
  report number          the same most frequent registration number on their reports received before the list year; for a box
                         that starts during the list year, the number on its first report (it is on no list before that)
  owner + names          the same owner (today's listing or that of February 2013) AND a name of one box resembles one of
                         the other (score >= 0.5), names used before the list year or on the first report
  model judgment         `93_owner_pairs_llm.py` and web research found one firm, or a take-over whose first full year is not after
                         the list year (bench/owner_pairs_research.csv, a source per row; used when the research verified it, or
                         the model was sure and the research did not contradict it)
  site number            a box without a numbered report has the registration number its key is
  owner 2013 and today   both numbers had one owner in February 2013 and have one owner today
  owner 2013, closed     both had one owner in 2013, one site is no longer registered, and no research found that it left
Except for the same report number, no ground joins two boxes the research found apart for the list year, also not
through a third box: proven different firms, a take-over after the list date, a sale before it (`same_group_until` = last list
year together; "S:<number>" = one plant sold to another firm, valid only for boxes whose reports carry that number). An
unproven "different" counts only where the registry of 2013 does not name one owner for both.
Boxes under one owner that no ground joins are written to bench/box_entries_open_<year>.csv.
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


def first_reports():
    """firm_key, product_code, num, mfr_n, year: the first manufacturer report of a box that carries a registration
    number, and the year it was received. A box has no row on any list before its first report, so what this report
    says is known on every list the box can be on."""
    path = reglist.OUT + "box_first_report.parquet"
    if os.path.exists(path):
        return pd.read_parquet(path)
    import glob
    from pred_rules import mi_to_day
    fk = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]].drop_duplicates("mfr_n")
    parts = []
    for f in sorted(glob.glob(str(PRED / "reports" / "*.parquet"))):
        R = pd.read_parquet(f, columns=["mdr_report_key", "product_code", "reg_no", "mfr_n", "source", "day_received"])
        R = R[(R.source == "Manufacturer report") & (R.product_code != "")]
        R["num"] = R.reg_no.map(strip)
        R = R[R.num != ""].merge(fk, on="mfr_n").sort_values(["day_received", "mdr_report_key"])
        parts.append(R.drop_duplicates(BOX)[[*BOX, "num", "mfr_n", "day_received"]])
    F = pd.concat(parts).sort_values("day_received", kind="stable").drop_duplicates(BOX)
    cuts = {y: mi_to_day(y * 12) for y in range(2010, 2028)}
    F["year"] = pd.cut(F.day_received, [-1] + [cuts[y] for y in sorted(cuts)], labels=[y - 1 for y in sorted(cuts)], right=False).astype(float)
    F[[*BOX, "num", "mfr_n", "year"]].to_parquet(path, index=False)
    return F[[*BOX, "num", "mfr_n", "year"]]


def entries(year):
    """firm_key, product_code -> entry for the lists of `year` (boxes with the same entry are one list entry) and why
    (`evidence`). The registration number of a box is the most frequent one on its manufacturer reports received
    before 1 January of `year`; for a box whose first report arrives during `year`, the number on that first report."""
    T = box_owner().drop(columns="reg")
    C = number_counts()
    dom = (C[C.year < year].groupby([*BOX, "num"]).n.sum().reset_index().sort_values("n", ascending=False)
           .drop_duplicates(BOX).rename(columns={"num": "reg"})[[*BOX, "reg"]])
    F = first_reports()
    F = F[F.year == year].merge(dom[BOX], on=BOX, how="left", indicator=True)
    F = F[F._merge == "left_only"]                                    # boxes that start during the list year
    T = T.merge(pd.concat([dom, F.rename(columns={"num": "reg"})[[*BOX, "reg"]]]), on=BOX, how="left")
    lookups()
    n13, n26 = lookups.y2013[0], {k: str(v) for k, v in reglist.owner_lookups()[0].items()}
    bn = pd.read_parquet(reglist.OUT + "box_name_years.parquet")       # written by number_counts()
    bn["n"] = bn.mfr_n.map(norm_firm)
    seen = bn[(bn.n != "") & (bn.first_year < year)][[*BOX, "n"]]      # only names used on the box before the list year
    seen = pd.concat([seen, F.assign(n=F.mfr_n.map(norm_firm))[[*BOX, "n"]]])
    seen = seen[seen.n != ""]
    names = seen.groupby(BOX).n.agg(lambda s: sorted(set(s))[:8]).to_dict()
    M = IdfFirmMatcher(sorted(set(bn.n) - {""}), mode="max", decay=NAME_DECAY_DEFAULT)
    entry, why, open_ = {}, {}, []
    judged, apart, left = {}, {}, set()
    main_owner = {}                                                   # owner of 2013 -> the owner most of its sites have today
    for v, o in n13.items():
        if v in n26:
            main_owner.setdefault(o, []).append(n26[v])
    main_owner = {o: max(sorted(set(x)), key=x.count) for o, x in main_owner.items()}
    if os.path.exists(RESEARCH):       # 93_owner_pairs_llm.py + web research (section 77): verdicts on open pairs
        V = pd.read_csv(RESEARCH)
        V = V[~(V.a.str.startswith("S:") & (V.same_group_since_research > year))].reset_index(drop=True)     # plant not sold yet
        has = V.relation_research.notna()
        rel = V.relation_research.where(has, V.relation_model)
        since = V.same_group_since_research.where(has, V.same_group_since_model)
        until = V.same_group_until if "same_group_until" in V else pd.Series(float("nan"), index=V.index)   # last list year before a sale
        sure = (V.certainty == "verified") | ((V.certainty == "likely") & (V.confidence == "high")) | (~has & (V.confidence == "high"))
        # found apart: a later take-over, a sale before the list year, a proven "different companies"; an unproven "different"
        # only where FDA's 2013 registry does not name one owner for both sites (the registry was right in every such case)
        o2013 = lambda k: n13.get(strip(k[2:])) if k.startswith("F:") else None
        one13 = pd.Series([bool(o2013(a)) and o2013(a) == o2013(b) for a, b in zip(V.a, V.b)], index=V.index)
        proven = V.certainty == "verified"
        usable = proven | (V.certainty == "likely") | (~has & (V.confidence == "high"))
        sep = (usable & (rel == "same_group_after_takeover") & (since > year)) | (usable & (until < year)) | (
            (rel == "different_companies") & (proven | (usable & ~one13)))
        for a, b in V.loc[sep, ["a", "b"]].values:
            apart.setdefault(a, set()).add(b)
            apart.setdefault(b, set()).add(a)
        # sites the research found outside the group of their owner of 2013 (sold or spun off): no rule joins them by that owner
        in_group = lambda k: strip(k[2:]) in n26 and str(n26[strip(k[2:])]) == main_owner.get(o2013(k))
        left = {k for a, b in V.loc[sep & one13, ["a", "b"]].values for k, other in ((a, b), (b, a)) if in_group(other) and not in_group(k)}
        V = V[sure & ((rel == "same_company") | ((rel == "same_group_after_takeover") & (since <= year))) & ~(until < year)]
        judged = {tuple(sorted((a, b))) for a, b in zip(V.a, V.b)}
    # number -> the name under which the research judged it; "S:<number>" is a verdict on one plant (sold to another firm) and
    # holds only for boxes whose reports carry that number, "F:<number>" one on the firm behind a key
    ruled = sorted({*apart, *(k for pair in judged for k in pair)})
    site_key = {strip(k[2:]): k for p in ("F:", "S:") for k in ruled if k.startswith(p)}
    for code, g in T.groupby("product_code"):
        # the number on the reports; without one, the registration number the key itself is
        num = {k: r if isinstance(r, str) and r else (strip(k[2:]) if k.startswith("F:") else "") for k, r in zip(g.firm_key, g.reg)}

        def owned(a, b):
            """the same number (one of them from the key), or both numbers had the same owner in February 2013 and have the
            same owner today, or one of the two sites is no longer registered today and no research found that it left the
            group -> the evidence, else "" """
            x, y = num[a], num[b]
            if x and x == y:
                return "site number"
            if not n13.get(x) or n13.get(x) != n13.get(y):
                return ""
            if x in n26 and y in n26:
                return "owner 2013 and today" if n26[x] == n26[y] else ""
            return "" if a in left or b in left else "owner 2013, site closed since"

        keys = list(g.firm_key)
        parent = {k: k for k in keys}

        def find(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k

        members = {k: [k] for k in keys}
        reported = dict(zip(g.firm_key, g.reg))

        def sites(k):
            """the keys whose research verdicts hold for the box: the site whose number its reports carry; without a verdict
            on that site the box's own key, unless the number belongs to another owner (then the typed name is wrong)"""
            v, own = num[k], strip(k[2:]) if k.startswith("F:") else ""
            if v in site_key and (v != own or site_key[v].startswith("S:")) and isinstance(reported.get(k), str):
                return {site_key[v]}
            listed = v in n13 or v in n26
            return {k} if not listed or v == own or (n13.get(v) and n13.get(v) == n13.get(own)) else set()

        def named(k):
            """the keys whose "one firm" verdicts may join the box: its own key too, unless its plant was sold to another firm"""
            s = sites(k)
            return s if any(x.startswith("S:") for x in s) else s | {k}

        def join(a, b, reason, hard=False):
            """put the entries of a and b together, unless that would join two boxes the research found apart"""
            ra, rb = find(a), find(b)
            if ra == rb:
                return True
            if not hard and any(y in apart.get(x, ()) for m in members[ra] for x in sites(m) for n in members[rb] for y in sites(n)):
                return False
            parent[rb] = ra
            members[ra] += members.pop(rb)
            why[(b, code)] = reason
            return True

        for v, h in g[g.reg.notna() & (g.reg != "")].groupby("reg"):
            ks = list(h.firm_key)
            for k in ks[1:]:
                join(ks[0], k, "report number", hard=True)
        for col, label in (("owner", "owner today + names"), ("owner13", "owner 2013 + names")):
            for v, h in g[g[col].notna() & ~g[col].astype(str).str.startswith("self:")].groupby(col):
                ks = list(h.firm_key)
                for i, a in enumerate(ks):
                    for b in ks[i + 1:]:
                        if find(a) == find(b):
                            continue
                        if max([M.score_names(x, y) for x in names.get((a, code), []) for y in names.get((b, code), [])] or [0]) >= NAME_EVIDENCE:
                            reason = label
                        elif any(x == y or tuple(sorted((x, y))) in judged for x in named(a) for y in named(b)):
                            reason = "model judgment"
                        else:
                            reason = owned(a, b)
                        if not reason or not join(a, b, reason):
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
