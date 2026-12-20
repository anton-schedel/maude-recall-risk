"""FDA establishment registration and device listing (openFDA device/registrationlisting, snapshot 2026-10-27).

Who owns a registered site, and which device types (product codes) an owner has listed. Used to group our company keys
by registered owner and to name devices that are not in MAUDE (86, 87). The three tables are parsed once from the two
JSON files and cached in data/prediction/exploratory/bench/:
  reglist_sites.parquet     one row per registered site: reg, fei, name, owner, owner_name, status, country
  reglist_products.parquet  one row per site x listed product: owner, fei, product_code, created, exempt, etype
  key_owner.parquet         firm_key -> g (owner number, or "self:<firm_key>" when no owner is found)

Limits: the snapshot holds only firms that are registered today and their current listings; ownership is today's
(acquisitions after a list date are projected back).
"""

import json
import sys
from pathlib import Path
from typing import cast

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "linking"))
from pred_rules import BENCH_DIR, EXTERNAL_DIR, PRED, SITE_KEY_PREFIX  # noqa: E402
from rules import norm_firm  # noqa: E402

RAW = EXTERNAL_DIR / "openfda_2026-10-27"
FILES = ("device-registrationlisting-0001-of-0002.json", "device-registrationlisting-0002-of-0002.json")
SITES = "reglist_sites.parquet"
PRODUCTS = "reglist_products.parquet"
KEY_OWNER = BENCH_DIR / "key_owner.parquet"
SITE_COLUMNS = ["reg", "fei", "name", "owner", "owner_name", "status", "country"]
PRODUCT_COLUMNS = ["owner", "fei", "product_code", "created", "exempt", "etype"]
SELF_OWNER_PREFIX = "self:"  # owner of a company key for which no registered owner is found


def _parse() -> None:
    """Read the two JSON files and write the site table and the product table."""
    sites, products = [], []
    for file_name in FILES:
        with open(RAW / file_name) as raw:
            records = json.load(raw)["results"]
        for record in records:
            registration = record.get("registration") or {}
            owner = registration.get("owner_operator") or {}
            owner_number = str(owner.get("owner_operator_number") or "")
            fei = str(registration.get("fei_number") or "")
            sites.append(
                (
                    str(registration.get("registration_number") or ""),
                    fei,
                    registration.get("name") or "",
                    owner_number,
                    owner.get("firm_name") or "",
                    registration.get("status_code") or "",
                    registration.get("iso_country_code") or "",
                )
            )
            for product in record.get("products") or []:
                products.append(
                    (
                        owner_number,
                        fei,
                        product.get("product_code") or "",
                        product.get("created_date") or "",
                        product.get("exempt") or "",
                        "|".join(record.get("establishment_type") or []),
                    )
                )
    site_table = pd.DataFrame(sites, columns=SITE_COLUMNS).drop_duplicates()
    product_table = pd.DataFrame(products, columns=PRODUCT_COLUMNS)
    product_table = product_table[(product_table.owner != "") & (product_table.product_code.str.len() == 3)]
    site_table.to_parquet(BENCH_DIR / SITES, index=False)
    product_table.to_parquet(BENCH_DIR / PRODUCTS, index=False)


def _cached(file_name: str) -> pd.DataFrame:
    """One of the two parsed tables; both are parsed first if the file is missing."""
    if not (BENCH_DIR / file_name).exists():
        BENCH_DIR.mkdir(parents=True, exist_ok=True)
        _parse()
    return pd.read_parquet(BENCH_DIR / file_name)


def sites() -> pd.DataFrame:
    """One row per registered site: reg, fei, name, owner, owner_name, status, country."""
    return _cached(SITES)


def products() -> pd.DataFrame:
    """One row per site x listed product: owner, fei, product_code, created, exempt, etype."""
    return _cached(PRODUCTS)


def owner_lookups() -> tuple[dict[str, str], dict[str, str]]:
    """(number -> owner, normalised name -> owner).

    Numbers are registration and FEI numbers without leading zeros; a name is used only if it points to exactly one
    owner.
    """
    owned_sites = sites()
    owned_sites = owned_sites[owned_sites.owner != ""]
    by_number = {}
    for reg, fei, owner in zip(owned_sites.reg, owned_sites.fei, owned_sites.owner):
        if reg:
            by_number[reg.lstrip("0")] = owner
        if fei:
            by_number[fei.lstrip("0")] = owner
    names = pd.concat(
        [
            owned_sites[["name", "owner"]].rename(columns={"name": "n"}),
            owned_sites[["owner_name", "owner"]].rename(columns={"owner_name": "n"}),
        ]
    )
    names["n"] = names.n.map(norm_firm)
    by_name = (
        names[names.n != ""]
        .drop_duplicates()
        .groupby("n")
        .owner.agg(lambda owners: owners.iloc[0] if owners.nunique() == 1 else None)
        .dropna()
        .to_dict()
    )
    return by_number, cast(dict[str, str], by_name)


def recall_owner(recalls: pd.DataFrame) -> pd.Series:
    """Owner of each recall (aligned with `recalls`): through the recall's FEI, else its exact normalised firm name."""
    by_number, by_name = owner_lookups()
    return pd.Series(
        [
            by_number.get(str(fei).split(".")[0].lstrip("0")) or by_name.get(norm_firm(firm or ""))
            for fei, firm in zip(recalls.fei, recalls.firm)
        ],
        index=recalls.index,
    )


def key_owner() -> pd.DataFrame:
    """firm_key -> g: the registered owner of a company key (through its number, else through its report names)."""
    if KEY_OWNER.exists():
        return pd.read_parquet(KEY_OWNER)
    by_number, by_name = owner_lookups()
    firm_keys = pd.read_parquet(PRED / "firm_keys.parquet")
    rows = []
    for firm_key, names in firm_keys.groupby("firm_key").mfr_n.agg(list).items():
        key = cast(str, firm_key)  # the index of a Series is untyped
        owner = by_number.get(key[2:].lstrip("0")) if key.startswith(SITE_KEY_PREFIX) else None
        if owner is None:
            found = {by_name[name] for name in map(norm_firm, names) if name in by_name}
            owner = found.pop() if len(found) == 1 else None
        rows.append((key, owner or SELF_OWNER_PREFIX + key))
    table = pd.DataFrame(rows, columns=["firm_key", "g"])
    table.to_parquet(KEY_OWNER, index=False)
    return table
