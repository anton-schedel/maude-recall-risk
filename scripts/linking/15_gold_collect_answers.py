#!/usr/bin/env python3
"""Collect gold-standard answers from the booklets the annotators send back (13: "Save" downloads the booklet with the
answers in a JSON block <script id="goldset-answers">). One row per annotator and pair: annotator, gid, q1-q4, note,
saved_at. Every answer is checked against the options of its drop-down in the same file (only labels the judges could
give); missing answers are counted per annotator.
Usage: .venv/bin/python scripts/linking/15_gold_collect_answers.py --set g2 returned/*.html
       -> data/gold/<set>/<set>_human_answers.csv (PRIVATE together with the key)
"""

import argparse
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import ROOT  # noqa: E402

type Question = tuple[str, str]  # (pair id of the booklet, "q1" .. "q4")

QUESTIONS = ["q1", "q2", "q3", "q4"]
ANSWERS_BLOCK = re.compile(r"<script type=['\"]application/json['\"] id=['\"]goldset-answers['\"]>(.*?)</script>", re.S)
# the browser re-serializes the page on Save (double quotes, selected="" attributes): match both quote styles
SELECT = re.compile(r"""<select class=["']a["'] data-gid=["'](\w+)["'] data-q=["'](q\d)["']>(.*?)</select>""", re.S)
OPTION = re.compile(r"""<option value=["']([^"']*)["']""")


def saved_answers(booklet: str, file_name: str) -> dict[str, Any]:
    """The JSON block with the answers of a returned booklet; stops if the file holds none."""
    block = ANSWERS_BLOCK.search(booklet)
    data = json.loads(block.group(1) or "{}") if block else {}
    if not data.get("answers"):
        sys.exit(f"{file_name}: no saved answers in this file (was it saved with the Save button?)")
    return data


def options_by_question(booklet: str) -> dict[Question, set[str]]:
    """The labels each drop-down of the booklet offers."""
    options: dict[Question, set[str]] = {}
    for select in SELECT.finditer(booklet):
        labels = {html.unescape(value) for value in OPTION.findall(select.group(3))} - {""}
        options[(select.group(1), select.group(2))] = labels
    return options


def answer_rows(file_name: str, pair_ids: pd.Series) -> list[dict[str, str]]:
    """One row per pair with the answers of one returned booklet; every answer must be an option of its question."""
    booklet = Path(file_name).read_text(encoding="utf-8")
    data = saved_answers(booklet, file_name)
    options = options_by_question(booklet)
    annotator = data.get("annotator") or Path(file_name).stem
    rows = []
    for gid in pair_ids:
        answers = data["answers"].get(gid, {})
        for question in QUESTIONS:
            answer = answers.get(question, "")
            assert not answer or answer in options.get((gid, question), set()), (
                f"{file_name} {gid} {question}: '{answer}' is not an option of this question"
            )
        rows.append(
            {
                "annotator": annotator,
                "gid": gid,
                **{question: answers.get(question, "") for question in QUESTIONS},
                "note": answers.get("note", ""),
                "saved_at": data.get("saved_at", ""),
                "file": Path(file_name).name,
            }
        )
    return rows


def main() -> None:
    """Read every returned booklet, write the answers table and print the missing answers per annotator."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True, choices=["g1", "g2"])
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    out_dir = ROOT / "data" / "gold" / args.set
    key = pd.read_csv(out_dir / f"{args.set}_key.csv", dtype=str, keep_default_na=False)

    rows: list[dict[str, str]] = []
    for file_name in args.files:
        rows.extend(answer_rows(file_name, key.gid))
    answers = pd.DataFrame(rows)
    assert not answers.duplicated(["annotator", "gid"]).any(), "two files carry the same annotator name"
    answers.to_csv(out_dir / f"{args.set}_human_answers.csv", index=False)
    per_annotator = (
        answers.assign(missing=answers[QUESTIONS].eq("").sum(axis=1))
        .groupby("annotator")
        .agg(pairs=("gid", "size"), answers_missing=("missing", "sum"), saved_at=("saved_at", "max"))
    )
    print(per_annotator.to_string())
    print(f"-> {out_dir / f'{args.set}_human_answers.csv'}")


if __name__ == "__main__":
    main()
