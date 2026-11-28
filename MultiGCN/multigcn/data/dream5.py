"""DREAM5 helpers."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def time_series_from_chip_features(expression_tsv, chip_features_tsv, out_csv,
                                   min_points: int = 3) -> Path:
    """
    Pull the time courses out of a DREAM5 compendium.

    The DREAM5 networks are compendia of many experiments; chip_features marks
    each sample's experiment, condition, repeat and time point. A time course
    is one experiment + condition + repeat with >= min_points distinct times;
    repeated time points within a course are averaged. (E. coli, network 3:
    49 courses from 443 of the 805 samples.)

    Writes MultiGCN's time-series format: a 'time' column, then genes; a new
    course starts where time does not increase. Courses are written in
    decreasing order of start time, which guarantees every boundary is a
    decrease even when one course starts after another ends.
    """
    expr = pd.read_csv(expression_tsv, sep="\t")
    feat = pd.read_csv(chip_features_tsv, sep="\t")
    if len(feat) != len(expr):
        raise ValueError("chip features and expression have different sample counts")
    feat = feat.copy()
    feat["Time"] = pd.to_numeric(feat["Time"], errors="coerce")
    keys = [c for c in feat.columns if c != "Time"]
    feat[keys] = feat[keys].astype(object).where(feat[keys].notna(), "NA").astype(str)
    courses = []
    for _, g in feat[feat["Time"].notna()].groupby(keys, sort=False, dropna=False):
        if g["Time"].nunique() < min_points:
            continue
        block = expr.loc[g.index].copy(); block.insert(0, "time", g["Time"].to_numpy())
        block = block.groupby("time", sort=True).mean().reset_index()
        courses.append(block)
    if not courses:
        raise ValueError("no time course with enough time points")
    courses.sort(key=lambda b: b["time"].iloc[0], reverse=True)
    ts = pd.concat(courses, ignore_index=True)
    ts = ts[["time"] + [c for c in ts.columns if c != "time"]]
    out_csv = Path(out_csv)
    ts.to_csv(out_csv, index=False)
    return out_csv
