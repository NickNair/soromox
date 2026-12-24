"""Internal selection between Warp autodiff and analytical derivative rules."""

from enum import Enum

import warp as wp


class DerivativeMethod(Enum):
    """How a prepared Warp operation differentiates the stages that offer a choice.

    The operation itself fixes the direction of differentiation through
    ``prepare_jvp`` or ``prepare_vjp``. The selected method controls which
    derivative rules the operation uses.
    Inverse dynamics supports the complete analytical inertial force JVP.
    Inertia products, kinetic energy and recorded VJPs reject ANALYTICAL.

    Attributes:
        AUTODIFF: Differentiate every stage with Warp Jets or the recorded tape.
        ANALYTICAL: For inverse dynamics, differentiate the full force recurrence
            with fixed strain bases and physical parameters. For dynamics and
            acceleration, compose analytical SE(2) or SE(3) local motion with
            Jets. Unsupported operations raise NotImplementedError.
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
