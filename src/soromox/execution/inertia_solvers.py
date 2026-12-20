"""Static inertia-solver policy for forward dynamics and derivatives."""

from collections.abc import Callable
from typing import Any

import jax

from soromox.execution.types import ExecutionBackend, InertiaSolver


def validate_inertia_solver(solver: InertiaSolver) -> InertiaSolver:
    """Validate a static solver name.

    Args:
        solver: Requested inertia solver.

    Returns:
        The validated solver name.

    Raises:
        ValueError: The name is not auto, dense, or spatial.
    """
    if not isinstance(solver, str) or solver not in ("auto", "dense", "spatial"):
        raise ValueError("inertia_solver must be 'auto', 'dense', or 'spatial'.")
    return solver


def select_inertia_solver(model, *, backend: ExecutionBackend | None = None):
    """Resolve static capabilities while retaining device-dependent auto routing.

    Args:
        model: Model with an optional solver preference and spatial capability.
        backend: Execution override. Derivative callers pass jax explicitly.

    Returns:
        Dense or spatial for an explicit choice. Auto means spatial on CPU and
        dense on other devices. Models can default to dense even when they
        support explicit spatial solves. Warp always resolves to dense.

    Raises:
        ValueError: Spatial was explicitly requested for an unsupported model
            or with the forward-only Warp backend.
    """
    choice = validate_inertia_solver(getattr(model, "inertia_solver", "auto"))
    requested = getattr(model, "backend", "jax") if backend is None else backend
    capability = getattr(model, "_supports_spatial_inertia_solver", None)
    supported = capability is not None and capability()
    if choice == "spatial":
        if not supported:
            raise ValueError(
                f"Spatial inertia solver is unsupported for {type(model).__name__}."
            )
        if requested not in ("auto", "jax"):
            raise ValueError(
                "The spatial inertia solver requires backend='jax' or 'auto'."
            )
        return "spatial"
    if choice == "dense" or not supported or requested not in ("auto", "jax"):
        return "dense"
    return getattr(model, "_auto_inertia_solver", "auto")


def dispatch_inertia_solver(
    model,
    dense: Callable,
    spatial: Callable,
    *args: Any,
    backend: ExecutionBackend | None = None,
):
    """Apply one solver policy to primal calls, derivative rules, and solves.

    Args:
        model: Model supplying solver preference and structural capability.
        dense: Dense implementation accepting args.
        spatial: Spatial implementation accepting args.
        *args: Operands shared by both implementations.
        backend: Execution override; derivatives use jax.

    Returns:
        The selected implementation's output pytree.
    """
    choice = select_inertia_solver(model, backend=backend)
    if choice == "dense":
        return dense(*args)
    if choice == "spatial":
        return spatial(*args)
    return jax.lax.platform_dependent(*args, cpu=spatial, default=dense)
