"""Internal selection between Warp autodiff and analytical derivative rules."""

from enum import Enum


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
