"""Internal selection between Warp autodiff and analytical derivative rules."""

from enum import Enum

import warp as wp


class DerivativeMethod(Enum):
    """How a prepared Warp operation differentiates the stages that offer a choice.

    The operation itself fixes the direction of differentiation through
    ``prepare_jvp`` or ``prepare_vjp``. This selection is internal until the
    analytical rules cover the corresponding public operations.
    Only dynamics, inverse dynamics and acceleration use local motion bias.
    Inertia products, kinetic energy and recorded VJPs reject ANALYTICAL.

    Attributes:
        AUTODIFF: Differentiate every stage with Warp Jets or the recorded tape.
        ANALYTICAL: Differentiate the local motion of each rod sample with the
            analytical SE(2) or SE(3) rule. Jets carry inputs into the rule and
            propagate its outputs through the remaining stages.
    """

    AUTODIFF = "autodiff"
    ANALYTICAL = "analytical"


# A zero-initialized Warp descriptor uses the same default as the evaluator.
DERIVATIVE_METHOD_AUTODIFF = wp.constant(0)
DERIVATIVE_METHOD_ANALYTICAL = wp.constant(1)

_METHOD_CODES = {
    DerivativeMethod.AUTODIFF: DERIVATIVE_METHOD_AUTODIFF,
    DerivativeMethod.ANALYTICAL: DERIVATIVE_METHOD_ANALYTICAL,
}


def derivative_method_code(derivative_method: DerivativeMethod | str) -> int:
    """Encode the derivative method for planar and spatial Warp descriptors.

    Args:
        derivative_method: Method selected when preparing the operation.

    Returns:
        Integer code compared by the Warp kernels.
    """
    return _METHOD_CODES[DerivativeMethod(derivative_method)]
