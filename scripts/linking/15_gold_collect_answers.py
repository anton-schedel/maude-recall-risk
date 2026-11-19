#!/usr/bin/env python3
"""Collect gold-standard answers from the booklets the annotators send back (13: "Save" downloads the booklet with the
answers in a JSON block <script id="goldset-answers">). One row per annotator and pair: annotator, gid, q1-q4, note,
saved_at. Every answer is checked against the options of its drop-down in the same file (only labels the judges could
give); missing answers are counted per annotator.
Usage: .venv/bin/python scripts/linking/15_gold_collect_answers.py --set g2 returned/*.html
       -> data/gold/<set>/<set>_human_answers.csv (PRIVATE together with the key)"""
import argparse
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import ROOT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--set", required=True, choices=["g1", "g2"])
ap.add_argument("files", nargs="+")
args = ap.parse_args()
OUT = ROOT / "data" / "gold" / args.set
key = pd.read_csv(OUT / f"{args.set}_key.csv", dtype=str, keep_default_na=False)
Q = ["q1", "q2", "q3", "q4"]
rows = []
for f in args.files:
    s = Path(f).read_text(encoding="utf-8")
    m = re.search(r"<script type=['\"]application/json['\"] id=['\"]goldset-answers['\"]>(.*?)</script>", s, re.S)
    data = json.loads(m.group(1) or "{}") if m else {}
    if not data.get("answers"):
        sys.exit(f"{f}: no saved answers in this file (was it saved with the Save button?)")
    opts = {}
    # the browser re-serializes the page on Save (double quotes, selected="" attributes): match both quote styles
    for sel in re.finditer(r"""<select class=["']a["'] data-gid=["'](\w+)["'] data-q=["'](q\d)["']>(.*?)</select>""", s, re.S):
        opts[(sel.group(1), sel.group(2))] = {html.unescape(v) for v in re.findall(r"""<option value=["']([^"']*)["']""", sel.group(3))} - {""}
    name = data.get("annotator") or Path(f).stem
    for gid in key.gid:
        a = data["answers"].get(gid, {})
        for q in Q:
            v = a.get(q, "")
            assert not v or v in opts.get((gid, q), set()), f"{f} {gid} {q}: '{v}' is not an option of this question"
        rows.append({"annotator": name, "gid": gid, **{q: a.get(q, "") for q in Q}, "note": a.get("note", ""),
                     "saved_at": data.get("saved_at", ""), "file": Path(f).name})
R = pd.DataFrame(rows)
assert not R.duplicated(["annotator", "gid"]).any(), "two files carry the same annotator name"
R.to_csv(OUT / f"{args.set}_human_answers.csv", index=False)
miss = R.assign(missing=R[Q].eq("").sum(axis=1)).groupby("annotator").agg(pairs=("gid", "size"), answers_missing=("missing", "sum"),
                                                                           saved_at=("saved_at", "max"))
print(miss.to_string())
print(f"-> {OUT / f'{args.set}_human_answers.csv'}")
