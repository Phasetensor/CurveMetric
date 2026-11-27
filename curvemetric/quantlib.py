"""Sample a QuantLib YieldTermStructure with its native year-fraction clock."""

from __future__ import annotations

from typing import TYPE_CHECKING

from numpy.typing import ArrayLike

from .curve import Curve, vector

if TYPE_CHECKING:
    from QuantLib import YieldTermStructure


def from_quantlib(
    term_structure: YieldTermStructure,
    times: ArrayLike,
    method: str = "log_linear_discount",
) -> Curve:
    import QuantLib as ql

    if not isinstance(term_structure, ql.YieldTermStructure):
        raise TypeError("expected QuantLib YieldTermStructure")
    t = vector(times, "times")
    return Curve(t, [term_structure.discount(float(q)) for q in t], method)
