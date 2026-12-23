"""Native Warp operations for SoRoMoX simulations.

Use ``WarpEvaluator`` to prepare dynamics and kinematics on Warp arrays.
The ``pcs`` and ``gvs`` modules also expose kernels, launch functions and
workspace shapes for custom schedules. Importing these operations requires
the optional ``warp-lang`` package.
"""

from .outputs import DynamicsTerms, Kinematics, MaterialOperators

__all__ = [
    "DynamicsTerms",
    "Kinematics",
    "MaterialOperators",
    "RodDesignParameters",
    "RodDesignParametersBatch",
    "PreparedRodParameters",
    "WarpEvaluator",
]


def __getattr__(name):
    """Load only operations that require the optional Warp dependency.

    Args:
        name: Public attribute to resolve.

    Returns:
        The evaluator or a physical design class.
    """
    if name in (
        "RodDesignParameters",
        "RodDesignParametersBatch",
        "PreparedRodParameters",
    ):
        from . import design as source
    elif name == "WarpEvaluator":
        from . import evaluator as source
    else:
        raise AttributeError(name)

    value = getattr(source, name)
    globals()[name] = value
    return value


def __dir__():
    """Advertise native operations without importing Warp.

    Returns:
        Sorted module attributes and lazily loaded names.
    """
    return sorted(set(globals()).union(__all__))
