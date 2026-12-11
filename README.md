# maude-recall-risk

Code for a master thesis at the Technical University of Munich on FDA medical device recalls and the adverse event
reports that precede them.

**Status:** work in progress. Results are not final: the numbers in the READMEs and in the experiment log are intermediate.

## What the project does

The thesis asks two questions about public FDA data:

1. **Linking:** did the adverse event reports in MAUDE contain a warning before a recall happened? Candidate pairs of
   reports and recalls are built from shared device identifiers, and two LLM judges decide for each pair whether the
   report describes the same problem as the later recall.
2. **Prediction:** can these reports tell in advance which devices have an elevated recall risk? A time-correct replay
   builds a monthly risk list of devices, using only information that was public on the list date.

## Layout

| folder | what it does |
|---|---|
| `scripts/freeze` | downloads the openFDA bulk files, filters them and builds the frozen dataset and the recall label table |
| `scripts/profiling` | profiles the frozen data: volumes, field fill rates, identifiers, duplicates |
| `scripts/linking` | builds report-recall candidate pairs in tiers, runs the LLM judges, summarises coverage and samples the gold sets for human annotation |
| `scripts/prediction` | builds the report and recall streams, company keys and the monthly device panel, then the replay and the baselines |
| `scripts/prediction/exploratory` | the recall list: feature families, the two-side model, the evaluation bench and report; `EXPERIMENTS.md` lists everything that was tried |
| `tests/prediction` | tests for the replay, the time rules and the key building |
| `data/profile` | small summary statistics of the frozen data |

The folders run in this order: `freeze`, `profiling`, `linking`, `prediction`. Scripts inside a folder are numbered in
the order they run. `scripts/linking/README.md` and `scripts/prediction/README.md` describe the steps in detail.

## Data

All input data is public and comes from the FDA: MAUDE adverse event reports, device recalls and enforcement reports,
510(k) and PMA clearances (openFDA), and inspection data (FDA Data Dashboard). The raw files and all run outputs are
not part of this repository because of their size; `scripts/freeze` rebuilds the frozen dataset from the public
downloads.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12. `pyproject.toml` lists the dependencies and
`uv.lock` fixes the exact version of every package.

```bash
uv sync                  # creates .venv with the locked versions
uv run pytest tests -q   # runs the tests
```

The scripts find the project folder from their own location, so the repository can sit anywhere. They need the
frozen dataset, which `scripts/freeze` builds from the public FDA downloads.

## Not yet in this repository

- Final results and the human-labelled gold sets. They follow with the finished thesis.
- A license.
