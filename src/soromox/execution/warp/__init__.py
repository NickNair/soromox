"""Native Warp operations for SoRoMoX simulations.

Use ``WarpEvaluator`` to prepare dynamics and kinematics on Warp arrays.
The ``pcs`` and ``gvs`` modules also expose kernels, launch functions and
workspace shapes for custom schedules. Importing these operations requires
the optional ``warp-lang`` package.
"""

__all__ = [
    "DynamicsTerms",
    "Kinematics",
    "RodDesignParameters",
    "RodDesignParametersBatch",
    "PreparedRodParameters",
    "WarpEvaluator",
]


def __getattr__(name):
    """Load the native evaluator only when requested.

    Args:
        name: Public attribute to resolve.

    Returns:
        The evaluator or one of its output types.
    """
    if name not in __all__:
        raise AttributeError(name)
    if name in (
        "RodDesignParameters",
        "RodDesignParametersBatch",
        "PreparedRodParameters",
    ):
        from . import design as source
    else:
        from . import evaluator as source

    value = getattr(source, name)
    globals()[name] = value
    return value


def __dir__():
    """Advertise native operations without importing Warp.

    Returns:
        Sorted module attributes and lazily loaded names.
    """
    return sorted(set(globals()).union(__all__))
