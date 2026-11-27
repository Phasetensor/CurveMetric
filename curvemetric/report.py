"""Pointwise and integrated curve comparisons and portable reports."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .curve import Curve, vector

if TYPE_CHECKING:
    from pandas import DataFrame


def compare(reference: Curve, candidate: Curve, grid: ArrayLike) -> dict:
    from .validation import convention_checks

    checks = convention_checks(reference, candidate)
    if "FAIL" in checks.values():
        raise ValueError(f"incompatible curve conventions: {checks}")
    t = vector(grid, "grid")
    if len(t) < 2 or min(t) <= 0 or np.any(np.diff(t) <= 0):
        raise ValueError("two or more increasing positive maturities required")
    starts = np.r_[0.0, t[:-1]]
    series = {
        "discount": candidate.discount(t) - reference.discount(t),
        "zero_bp": 1e4 * (candidate.zero(t) - reference.zero(t)),
        "forward_bp": 1e4
        * (candidate.forward(starts, t) - reference.forward(starts, t)),
    }
    metrics = {}
    for name, delta in series.items():
        absolute = np.abs(delta)

        def integral(y):
            return float(np.sum(np.diff(t) * (y[1:] + y[:-1]) / 2))

        metrics[name] = {
            "mae": float(absolute.mean()),
            "rmse": float(np.sqrt(np.mean(delta**2))),
            "max_abs": float(max(absolute)),
            "l1": integral(absolute),
            "l2": integral(delta**2) ** 0.5,
        }
    rows = [
        dict(time=float(q), **{k: float(v[i]) for k, v in series.items()})
        for i, q in enumerate(t)
    ]
    return {"rows": rows, "metrics": metrics, "conventions": checks}


def write_report(report: dict, path: str | Path) -> None:
    p = Path(path)
    rows = report["rows"]
    if p.suffix == ".json":
        p.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    elif p.suffix == ".csv":
        with p.open("w", newline="", encoding="utf8") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    elif p.suffix == ".html":

        def table(records):
            keys = list(records[0])
            header = "".join(f"<th>{html.escape(k)}</th>" for k in keys)
            body = "".join(
                "<tr>"
                + "".join(f"<td>{html.escape(str(row[k]))}</td>" for k in keys)
                + "</tr>"
                for row in records
            )
            return (
                f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"
            )

        summary = [dict(series=k, **v) for k, v in report["metrics"].items()]
        p.write_text(
            "<!doctype html><meta charset=utf-8><title>Curve comparison</title><h1>Curve comparison</h1><h2>Summary</h2>"
            + table(summary)
            + "<h2>Candidate minus reference</h2>"
            + table(rows),
            encoding="utf8",
        )
    else:
        raise ValueError("expected .csv, .json or .html")


def to_frame(report: dict) -> DataFrame:
    import pandas as pd

    return pd.DataFrame.from_records(report["rows"])
