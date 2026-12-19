"""Taylor coefficients shared by all backends.

The tables contain values and the first two derivatives of the Jacobian
coefficients as polynomials in the squared rotation angle ``x = theta**2``.
"""

from fractions import Fraction
from math import factorial

# The second spatial derivatives divide cancelling terms by up to theta**9.
# Use the series through two radians. Extra terms cover user cutoffs up to
# three radians. Beyond that the trigonometric forms are well conditioned.
SERIES_ANGLE = 2.0
MAX_SERIES_ANGLE = 3.0
SHORT_ANGLE = 2.0 ** (-52.0 / 14.0)  # float64 machine epsilon to the power 1/14


_Row = tuple[Fraction, ...]
_Table = tuple[tuple[float, ...], ...]
_Tables = tuple[_Table, _Table, _Table]


def _differentiate(row: _Row) -> _Row:
    """Differentiate a polynomial with respect to the squared angle.

    Args:
        row: Exact coefficients in ascending degree order.

    Returns:
        Coefficients of the derivative in ascending degree order.
    """
    return tuple(k * value for k, value in enumerate(row) if k)


def _tables(rows: tuple[_Row, ...]) -> _Tables:
    """Round the series only after differentiating with rational arithmetic.

    Args:
        rows: One exact polynomial per scalar coefficient.

    Returns:
        Float tables for values, first derivatives and second derivatives in the squared
        angle, in the original row order.
    """
    first = tuple(map(_differentiate, rows))
    second = tuple(map(_differentiate, first))
    return tuple(
        tuple(tuple(map(float, row)) for row in block)
        for block in (rows, first, second)
    )


def _generate() -> tuple[_Tables, _Tables]:
    """Derive the spatial Jacobian series from the forward scalar functions.

    Returns:
        Two groups of tables. The first contains sinc, cosc and tanc. The second
        contains the factors of the first four adjoint powers.
    """
    forward = tuple(
        tuple(Fraction((-1) ** k, factorial(2 * k + offset)) for k in range(16))
        for offset in (1, 2, 3)
    )
    # For f = cosc or tanc the corresponding spatial pair is f - x f', -f'.
    spatial = tuple(
        tuple((1 - k) * v for k, v in enumerate(row)) for row in forward[1:]
    ) + tuple(tuple(-v for v in _differentiate(row)) for row in forward[1:])
    return _tables(forward), _tables(spatial)


(FORWARD, FORWARD_D1, FORWARD_D2), (SPATIAL, SPATIAL_D1, SPATIAL_D2) = _generate()
