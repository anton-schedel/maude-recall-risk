"""EXPLORATORY: cross-fitted precursor text score for every report received 2013-01 .. 2020-12 (the report stream
starts 2013-01) (text at receipt).

Two TF-IDF + LR models trained on train/precursor_cutoff2017.parquet (07 at cutoff 2017-01-01, labels known then;
rebuilt 2026-10-30 on the final judge labels, before that a 10-14 snapshot copy), split by device box (hash of
company + product code): each report is scored by the model that never saw its box, so the score can be used as a
feature in training months as well as validation months without in-sample leakage. Output: device-month features.

Since the code review of 2026-11-09 the models are trained on the text visible at receipt, the same text they score
(07 stores all text visible by the cutoff, including later follow-ups and manufacturer narratives; training on that
and scoring receipt text was inconsistent). Also writes feat_cache/text.parquet (the family the loader reads).
"""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pred_rules import FEAT_CACHE_DIR, PRED, VAL_END_MI, Day, MonthIndex, day_to_mi, mi_to_day  # noqa: E402

type Models = dict[int, tuple[TfidfVectorizer, LogisticRegression]]  # half of the boxes -> the model that scores it

START = time.time()
DEVICE_MONTH_SCORES = PRED / "exploratory" / "text_crossfit_devmonth.parquet"
BOX = ["firm_key", "product_code"]
HALVES = (0, 1)
RECEIVED_FROM: Day = mi_to_day(2012 * 12 + 6)  # reports received from 2012-07 ...
RECEIVED_TO: Day = mi_to_day(2021 * 12) - 1  # ... to the end of 2020 are scored
REPORT_FILE_YEARS = (2012, 2021)  # report and text files of these years are read
TRAINING_FILE_YEARS = (2012, 2017)  # text files that can hold a training report
HIGH_QUANTILE = 0.99  # a score is "high" if it is in the top 1% ...
HIGH_BEFORE: MonthIndex = 2016 * 12  # ... of the scores of reports received before 2016
WINDOWS = (3, 12)  # months before T over which the scores of a device are summarised
FAMILY_FROM: MonthIndex = 2013 * 12 + 6  # the family table of the loader holds the months from here to VAL_END_MI


def log(*message: object) -> None:
    """Print a message with the minutes since the start."""
    print(f"[{(time.time() - START) / 60:5.1f} min]", *message, flush=True)


def box_half(firm_key: str, product_code: str) -> int:
    """The half (0 or 1) a device box belongs to, by a hash of its company and product code."""
    return int(hashlib.md5(f"{firm_key}|{product_code}".encode()).hexdigest(), 16) % 2


def file_year(path: Path) -> int:
    """The year a report or text file belongs to (the first four characters of its name)."""
    return int(path.name[:4])


def load_reports() -> pd.DataFrame:
    """Reports with their device box and fold (the half of the device boxes a report belongs to)."""
    firm_keys = pd.read_parquet(PRED / "firm_keys.parquet")[["mfr_n", "firm_key"]]
    reports = pd.concat(
        pd.read_parquet(path, columns=["mdr_report_key", "day_received", "product_code", "mfr_n"])
        for path in sorted((PRED / "reports").glob("*.parquet"))
        if REPORT_FILE_YEARS[0] <= file_year(path) <= REPORT_FILE_YEARS[1]
    )
    in_period = (reports.day_received >= RECEIVED_FROM) & (reports.day_received <= RECEIVED_TO)
    reports = reports[in_period & (reports.product_code != "")].merge(firm_keys, on="mfr_n").drop(columns="mfr_n")
    reports["fold"] = [box_half(firm_key, code) for firm_key, code in zip(reports.firm_key, reports.product_code)]
    return reports


def text_at_receipt(texts: pd.DataFrame) -> pd.DataFrame:
    """The entries of each report that were visible when it was received, in reading order.

    `texts` holds the text entries with the receipt day of their report (column day_received).
    """
    return texts[texts.day <= texts.day_received].sort_values(["mdr_report_key", "kind", "seq"])


def load_training(reports: pd.DataFrame) -> pd.DataFrame:
    """The training set (labels known on 2017-01-01) with the text that was visible when the report was received."""
    training = pd.read_parquet(PRED / "train" / "precursor_cutoff2017.parquet").merge(
        reports[["mdr_report_key", "fold"]], on="mdr_report_key"
    )
    training_keys = set(training.mdr_report_key)
    texts: list[pd.Series] = []
    for path in sorted((PRED / "texts").glob("*.parquet")):
        if not TRAINING_FILE_YEARS[0] <= file_year(path) <= TRAINING_FILE_YEARS[1]:
            continue
        entries = pd.read_parquet(path)
        entries = entries[entries.mdr_report_key.isin(training_keys)].merge(
            reports[["mdr_report_key", "day_received"]], on="mdr_report_key"
        )
        texts.append(text_at_receipt(entries).groupby("mdr_report_key").text.apply(" ".join))
    n_before = len(training)
    training = training.drop(columns="text").merge(
        pd.concat(texts).rename("text"), left_on="mdr_report_key", right_index=True
    )
    log(f"training text at receipt: {len(training):,} of {n_before:,} training reports have text at receipt")
    return training


def fit_models(training: pd.DataFrame) -> Models:
    """Two models: the model for a fold is trained on the other fold, so it never saw the boxes it scores."""
    models: Models = {}
    for half in HALVES:
        other_half = training[training.fold != half]
        # scikit-learn's type hints reject float32 and a float C; both are documented values
        vectorizer = TfidfVectorizer(
            min_df=5,
            max_features=300000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            dtype=np.float32,  # pyright: ignore[reportArgumentType]
        )
        classifier = LogisticRegression(
            C=2.0,  # pyright: ignore[reportArgumentType]
            max_iter=3000,
        ).fit(vectorizer.fit_transform(other_half.text), other_half.label)
        models[half] = (vectorizer, classifier)
        log(f"model for fold {half}: trained on {len(other_half):,} reports of the other fold")
    return models


def score_reports(reports: pd.DataFrame, models: Models) -> pd.DataFrame:
    """Score every report by the model that never saw its box: mdr_report_key, score."""
    report_keys = reports.set_index("mdr_report_key").index
    parts = []
    for path in sorted((PRED / "texts").glob("*.parquet")):
        if not REPORT_FILE_YEARS[0] <= file_year(path) <= REPORT_FILE_YEARS[1]:
            continue
        entries = pd.read_parquet(path)
        entries = entries[entries.mdr_report_key.isin(report_keys)]
        if entries.empty:
            continue
        entries = entries.merge(reports[["mdr_report_key", "day_received", "fold"]], on="mdr_report_key")
        scored = (
            text_at_receipt(entries)
            .groupby("mdr_report_key")
            .agg(text=("text", " ".join), fold=("fold", "first"))
            .reset_index()
        )
        scored["score"] = np.nan
        for half in HALVES:
            in_half = scored.fold == half
            if in_half.any():
                vectorizer, classifier = models[half]
                scored.loc[in_half, "score"] = classifier.predict_proba(vectorizer.transform(scored.text[in_half]))[
                    :, 1
                ]
        parts.append(scored[["mdr_report_key", "score"]])
    log("scored")
    return pd.concat(parts)


def device_month_features(scores: pd.DataFrame, reports: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """(per box and month T: the scores of the reports received in the 3 and 12 months before T, the "high"
    threshold).

    Columns per window w: txt_max<w>, txt_mean<w>, txt_nhigh<w>, txt_sharehigh<w>.
    """
    scored = scores.merge(reports[["mdr_report_key", "day_received", *BOX]], on="mdr_report_key")
    scored["mi"] = [day_to_mi(day) for day in scored.day_received]
    high_threshold = float(np.quantile(scored[scored.mi < HIGH_BEFORE].score, HIGH_QUANTILE))
    scored["high"] = (scored.score >= high_threshold).astype(int)
    monthly = (
        scored.groupby([*BOX, "mi"])
        .agg(smax=("score", "max"), ssum=("score", "sum"), n=("score", "size"), nhigh=("high", "sum"))
        .reset_index()
    )
    per_window = []
    for window in WINDOWS:
        # a month counts for the following `window` months: months T-window .. T-1 (before T)
        spread = pd.concat([monthly.assign(T=monthly.mi + shift) for shift in range(1, window + 1)])
        table = (
            spread.groupby([*BOX, "T"])
            .agg(mx=("smax", "max"), sm=("ssum", "sum"), n=("n", "sum"), nh=("nhigh", "sum"))
            .reset_index()
        )
        table[f"txt_max{window}"], table[f"txt_mean{window}"] = table.mx, table.sm / table.n
        table[f"txt_nhigh{window}"], table[f"txt_sharehigh{window}"] = table.nh, table.nh / table.n
        columns = [f"txt_max{window}", f"txt_mean{window}", f"txt_nhigh{window}", f"txt_sharehigh{window}"]
        per_window.append(table[[*BOX, "T", *columns]])
    return per_window[0].merge(per_window[1], on=[*BOX, "T"], how="outer"), high_threshold


def main() -> None:
    """Fit the two models, score every report and write the device-month features."""
    reports = load_reports()
    models = fit_models(load_training(reports))
    scores = score_reports(reports, models)
    features, high_threshold = device_month_features(scores, reports)
    features.to_parquet(DEVICE_MONTH_SCORES, index=False)
    in_family = (features["T"] >= FAMILY_FROM) & (features["T"] <= VAL_END_MI)
    features[in_family].to_parquet(FEAT_CACHE_DIR / "text.parquet", index=False)
    log(f"device-month text features {len(features):,}; high threshold {high_threshold:.3f}")


if __name__ == "__main__":
    main()
