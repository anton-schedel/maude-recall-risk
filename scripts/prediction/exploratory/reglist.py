"""FDA establishment registration and device listing (openFDA device/registrationlisting, snapshot 2026-10-27):
who owns a registered site, and which device types (product codes) an owner has listed.

Used to group our company keys by registered owner and to name devices that are not in MAUDE (86, 87). The three
tables are parsed once from the two JSON files and cached in data/prediction/exploratory/bench/:
  reglist_sites.parquet     one row per registered site: reg, fei, name, owner, owner_name, status, country
  reglist_products.parquet  one row per site x listed product: owner, fei, product_code, created, exempt, etype
  key_owner.parquet         firm_key -> g (owner number, or "self:<firm_key>" when no owner is found)

Limits: the snapshot holds only firms that are registered today and their current listings; ownership is today's
(acquisitions after a list date are projected back).
"""
import json
import os
import sys

import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3])
sys.path.insert(0, ROOT + "/scripts/prediction")
sys.path.insert(0, ROOT + "/scripts/linking")
from pred_rules import PRED  # noqa: E402
from rules import norm_firm  # noqa: E402

RAW = ROOT + "/data/external/openfda_2026-10-27/"
FILES = ("device-registrationlisting-0001-of-0002.json", "device-registrationlisting-0002-of-0002.json")
OUT = ROOT + "/data/prediction/exploratory/bench/"


def _parse():
    sites, products = [], []
    for name in FILES:
        for r in json.load(open(RAW + name))["results"]:
            reg = r.get("registration") or {}
            owner = reg.get("owner_operator") or {}
            owner_no = str(owner.get("owner_operator_number") or "")
            fei = str(reg.get("fei_number") or "")
            sites.append((str(reg.get("registration_number") or ""), fei, reg.get("name") or "", owner_no,
                          owner.get("firm_name") or "", reg.get("status_code") or "", reg.get("iso_country_code") or ""))
            for p in r.get("products") or []:
                products.append((owner_no, fei, p.get("product_code") or "", p.get("created_date") or "",
                                 p.get("exempt") or "", "|".join(r.get("establishment_type") or [])))
    S = pd.DataFrame(sites, columns=["reg", "fei", "name", "owner", "owner_name", "status", "country"]).drop_duplicates()
    P = pd.DataFrame(products, columns=["owner", "fei", "product_code", "created", "exempt", "etype"])
    P = P[(P.owner != "") & (P.product_code.str.len() == 3)]
    S.to_parquet(OUT + "reglist_sites.parquet", index=False)
    P.to_parquet(OUT + "reglist_products.parquet", index=False)


def _cached(name):
    if not os.path.exists(OUT + name):
        os.makedirs(OUT, exist_ok=True)
        _parse()
    return pd.read_parquet(OUT + name)


def sites():
    return _cached("reglist_sites.parquet")


def products():
    return _cached("reglist_products.parquet")


def owner_lookups():
    """(number -> owner, normalised name -> owner). Numbers are registration and FEI numbers without leading zeros;
    a name is used only if it points to exactly one owner."""
    S = sites()
    S = S[S.owner != ""]
    by_number = {}
    for reg, fei, owner in zip(S.reg, S.fei, S.owner):
        if reg:
            by_number[reg.lstrip("0")] = owner
        if fei:
            by_number[fei.lstrip("0")] = owner
    names = pd.concat([S[["name", "owner"]].rename(columns={"name": "n"}),
                       S[["owner_name", "owner"]].rename(columns={"owner_name": "n"})])
    names["n"] = names.n.map(norm_firm)
    by_name = (names[names.n != ""].drop_duplicates().groupby("n").owner
               .agg(lambda s: s.iloc[0] if s.nunique() == 1 else None).dropna().to_dict())
    return by_number, by_name


def recall_owner(rec):
    """owner of each recall (Series aligned with rec): through the recall's FEI, else its exact normalised firm name"""
    by_number, by_name = owner_lookups()
    return pd.Series([by_number.get(str(f).split(".")[0].lstrip("0")) or by_name.get(norm_firm(n or ""))
                      for f, n in zip(rec.fei, rec.firm)], index=rec.index)


def key_owner():
    """firm_key -> g: the registered owner of a company key (through its number, else through its report names)"""
    path = OUT + "key_owner.parquet"
    if os.path.exists(path):
        return pd.read_parquet(path)
    by_number, by_name = owner_lookups()
    fk = pd.read_parquet(PRED / "firm_keys.parquet")
    rows = []
    for key, names in fk.groupby("firm_key").mfr_n.agg(list).items():
        owner = by_number.get(key[2:].lstrip("0")) if key.startswith("F:") else None
        if owner is None:
            found = {by_name[n] for n in map(norm_firm, names) if n in by_name}
            owner = found.pop() if len(found) == 1 else None
        rows.append((key, owner or "self:" + key))
    K = pd.DataFrame(rows, columns=["firm_key", "g"])
    K.to_parquet(path, index=False)
    return K
