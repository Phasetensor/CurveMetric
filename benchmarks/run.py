"""Deterministic analytical references. Run from checkout with PYTHONPATH=."""
import csv
import sys
import numpy as np
from curvemetric import Curve, present_value

METHODS = ("linear_zero","log_linear_discount","piecewise_constant_forward","cubic_spline","pchip","monotone_convex")
SHAPES = {
    "flat":lambda t: np.full_like(t,.03),
    "upward":lambda t:.01+.003*t,
    "inverted":lambda t:.05-.003*t,
    "humped":lambda t:.02+.015*np.sin(np.pi*t/10),
    "negative":lambda t:-.02+.001*t,
}


def runs():
    q = np.linspace(.05,10,200)
    payments = np.arange(.5,10.5,.5)
    amounts = np.full(20,2.); amounts[-1] += 100
    for shape, rate in SHAPES.items():
        truth = np.exp(-rate(q)*q)
        previous = np.r_[0., q[:-1]]
        forwards = (rate(q)*q-rate(previous)*previous)/(q-previous)
        exact_pv = np.exp(-rate(payments)*payments) @ amounts
        for count in (5,20):
            t = np.linspace(.5,10,count)
            for method in METHODS:
                c = Curve.from_zero_rates(t,rate(t),method,"flat_zero")
                risk = c.shocked(.01)
                yield dict(shape=shape,pillars=count,method=method,
                           df_max_abs=float(max(abs(c.discount(q)-truth))),
                           zero_rmse_bp=float(np.mean((1e4*(c.zero(q)-rate(q)))**2)**.5),
                           forward_rmse_bp=float(np.mean((1e4*(c.forward(previous,q)-forwards))**2)**.5),
                           pv_error=present_value(c,payments,amounts)-exact_pv,
                           pv_change_001bp=present_value(risk,payments,amounts)-present_value(c,payments,amounts),
                           extrapolated_df_error=float(c.discount(11)-np.exp(-11*rate(np.array(11.)))))


if __name__ == "__main__":
    rows = list(runs())
    writer = csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
