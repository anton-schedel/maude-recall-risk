#!/usr/bin/env python3
"""Event-level recall label table from the frozen recall + enforcement files.

One row per recall EVENT (res_event_number), all device types:
  res_event_number, event_date_initiated (earliest across product rows),
  classification (event level; if product rows disagree -> most severe,
  flagged), n_product_rows, product_codes, recalling_firm, k_numbers (union),
  root_causes, reason_for_recall (longest), recall_status,
  center_classification_date (earliest).

Outputs:
  data/freeze/2026-08-31/recall_events.csv
  data/freeze/2026-08-31/recall_events_summary.json (events per class per year)
"""
import csv
import io
import json
import pathlib
import zipfile
from collections import defaultdict, Counter

BASE = pathlib.Path(__file__).resolve().parents[2] / "data" / "freeze" / "2026-08-31"


def load(name):
    with zipfile.ZipFile(BASE / "raw_bulk" / name) as zf:
        with zf.open(zf.namelist()[0]) as fh:
            return json.load(io.TextIOWrapper(fh, encoding="utf-8"))["results"]


recalls = load("device-recall.json.zip")
enforce = load("device-enforcement.json.zip")

enf_by_id = {}
for e in enforce:
    rn = e.get("recall_number")
    if rn:
        enf_by_id[rn] = {"classification": (e.get("classification") or "").strip(),
                         "center_classification_date": e.get("center_classification_date") or ""}

SEVERITY = {"Class I": 0, "Class II": 1, "Class III": 2}
events = defaultdict(list)
no_event_key = 0
for r in recalls:
    ev = r.get("res_event_number")
    if not ev:
        no_event_key += 1
        ev = f"NOEVENT::{r.get('product_res_number') or id(r)}"
    events[ev].append(r)

rows = []
for ev, rs in events.items():
    classes, cdates = set(), []
    for r in rs:
        e = enf_by_id.get(r.get("product_res_number"))
        if e and e["classification"]:
            classes.add(e["classification"])
            if e["center_classification_date"]:
                cdates.append(e["center_classification_date"])
    known = [c for c in classes if c in SEVERITY]
    if known:
        cls = min(known, key=lambda c: SEVERITY[c])
    elif classes:
        cls = sorted(classes)[0]  # e.g. "Not Yet Classified"
    else:
        cls = "UNLABELED"
    dates = sorted(d for d in (r.get("event_date_initiated") for r in rs) if d)
    reasons = sorted((r.get("reason_for_recall") or "" for r in rs), key=len)
    ks = sorted({k for r in rs for k in (r.get("k_numbers") or [])})
    rows.append({
        "res_event_number": ev,
        "event_date_initiated": dates[0] if dates else "",
        "classification": cls,
        "class_conflict": "Y" if len(known) > 1 else "",
        "n_product_rows": len(rs),
        "product_codes": ";".join(sorted({r.get("product_code") or "" for r in rs} - {""})),
        "recalling_firm": Counter(r.get("recalling_firm") or "" for r in rs).most_common(1)[0][0],
        "k_numbers": ";".join(ks[:20]),
        "root_causes": ";".join(sorted({r.get("root_cause_description") or "" for r in rs} - {""})),
        "recall_status": Counter(r.get("recall_status") or "" for r in rs).most_common(1)[0][0],
        "center_classification_date": sorted(cdates)[0] if cdates else "",
        "reason_for_recall": reasons[-1] if reasons else "",
    })

rows.sort(key=lambda r: r["event_date_initiated"])
out_csv = BASE / "recall_events.csv"
with open(out_csv, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

summary = defaultdict(Counter)
conflicts = sum(1 for r in rows if r["class_conflict"])
for r in rows:
    y = (r["event_date_initiated"] or "?")[:4]
    summary[y][r["classification"]] += 1
summ = {"total_events": len(rows), "total_product_rows": len(recalls),
        "rows_without_event_key": no_event_key,
        "class_conflict_events": conflicts,
        "events_per_year_class": {y: dict(c) for y, c in sorted(summary.items())}}
(BASE / "recall_events_summary.json").write_text(json.dumps(summ, indent=1))

print(f"events: {len(rows):,} from {len(recalls):,} product rows "
      f"(ratio {len(recalls)/len(rows):.2f}); class conflicts: {conflicts}")
tot = Counter(r["classification"] for r in rows)
print("event-level classes:", dict(tot.most_common()))
for y in [str(v) for v in range(2013, 2027)]:
    c = summary.get(y, {})
    print(f"  {y}: I={c.get('Class I',0):>4} II={c.get('Class II',0):>5} "
          f"III={c.get('Class III',0):>3} unlabeled={c.get('UNLABELED',0):>4}")
print(f"-> {out_csv}")
