"""Median wall time and peak tracemalloc bytes for vectorized operations."""

import csv
import platform
import sys
import time
import tracemalloc
import numpy as np
import scipy
from curvemetric import Curve
from benchmarks.run import METHODS


def measure(operation, repeat=7):
    operation()
    timings = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        operation()
        timings.append((time.perf_counter_ns() - start) / 1e6)
    tracemalloc.start()
    try:
        operation()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return float(np.median(timings)), peak


if __name__ == "__main__":
    w = csv.writer(sys.stdout)
    w.writerow(
        [
            "method",
            "operation",
            "pillars",
            "grid_points",
            "median_ms",
            "peak_traced_bytes",
            "python",
            "numpy",
            "scipy",
            "architecture",
        ]
    )
    t = np.linspace(0.1, 30, 100)
    q = np.linspace(0, 30, 1000)
    for method in METHODS:

        def build():
            return Curve.from_zero_rates(t, 0.02 + 0.005 * np.sin(t), method)

        c = build()
        for name, op in (
            ("construct", build),
            ("discount", lambda: c.discount(q)),
            ("instantaneous_forward", lambda: c.instantaneous_forward(q)),
        ):
            w.writerow(
                [
                    method,
                    name,
                    len(t),
                    len(q),
                    *measure(op),
                    platform.python_version(),
                    np.__version__,
                    scipy.__version__,
                    platform.machine(),
                ]
            )
