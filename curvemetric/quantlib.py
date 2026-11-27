"""Sample a QuantLib YieldTermStructure with its native year-fraction clock."""

from .curve import Curve, vector


def from_quantlib(term_structure, times, method="log_linear_discount"):
    import QuantLib as ql

    if not isinstance(term_structure, ql.YieldTermStructure):
        raise TypeError("expected QuantLib YieldTermStructure")
    t = vector(times, "times")
    return Curve(t, [term_structure.discount(float(q)) for q in t], method)
