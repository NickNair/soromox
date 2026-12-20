"""PCS recurrence selection for shared dynamics derivative composition."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from jax import Array

from soromox.execution.inertia_solvers import dispatch_inertia_solver
from soromox.systems import _dynamics, _inertia_derivatives
from soromox.systems._dynamics import has_tangent
from soromox.systems.pcs import _spatial


def terms_jvp(primals: _dynamics.TermsPrimals, tangents: _dynamics.TermsTangents):
    """Supply the supported PCS recurrence to shared term composition.

    Args:
        primals: PCS model, configuration, and generalized velocity.
        tangents: Corresponding filtered model and state directions.

    Returns:
        Dynamics terms and their directional derivatives.
    """
    robot = primals[0]
    action = (
        robot._dynamics_terms_with_state_pushforward
        if robot._supports_analytical_inertia_derivatives()
        else None
    )
    return _dynamics.terms_jvp(primals, tangents, state_action=action)


def _select_rule(compose: Callable, primals: tuple, tangents: tuple, *, forward: bool):
    """Select the PCS recurrence for the requested inputs.

    Args:
        compose: Shared forward- or inverse-dynamics composition.
        primals: Model and arguments of the requested dynamics operation.
        tangents: Corresponding filtered directions.
        forward: Whether the request is forward dynamics.

    Returns:
        Primal output and its direction, with analytical actions for supported
        state inputs and AD for model-parameter directions.
    """
    robot = primals[0]
    parameter_active = has_tangent(tangents[0])
    if parameter_active or not robot._supports_analytical_inertia_derivatives():
        return compose(primals, tangents)
    if not forward:
        return compose(
            primals,
            tangents,
            inertial_effort_action=partial(
                _inertia_derivatives.inertial_force_pushforward, robot
            ),
        )
    if tangents[2] is not None:
        return compose(
            primals,
            tangents,
            inertial_state_action=partial(
                _dynamics.inertial_state_action,
                partial(_inertia_derivatives.inertial_state_directions, robot),
            ),
        )
    return compose(primals, tangents, terms_action=terms_jvp)


def forward_dynamics_jvp(
    primals: _dynamics.ForwardPrimals, tangents: _dynamics.ForwardTangents
) -> tuple[Array, Array]:
    """Supply PCS actions to forward-dynamics composition.

    Args:
        primals: Model, time, packed state, and optional actuation arguments.
        tangents: Corresponding directions; inactive leaves are ``None``.

    Returns:
        Packed state derivative and its direction.
    """
    if primals[0]._supports_analytical_inertia_derivatives():
        return dispatch_inertia_solver(
            primals[0],
            spatial=lambda: _spatial.jvp(primals, tangents),
            dense=lambda: _select_rule(
                _dynamics.forward_dynamics_jvp, primals, tangents, forward=True
            ),
            backend="jax",
        )
    return _select_rule(_dynamics.forward_dynamics_jvp, primals, tangents, forward=True)


def inverse_dynamics_jvp(
    primals: _dynamics.InversePrimals, tangents: _dynamics.InverseTangents
) -> tuple[Array, Array]:
    """Supply PCS actions to inverse-dynamics composition.

    Args:
        primals: Model, configuration, velocity, and acceleration.
        tangents: Corresponding directions; inactive leaves are ``None``.

    Returns:
        Required generalized effort and its direction.
    """
    return _select_rule(
        _dynamics.inverse_dynamics_jvp, primals, tangents, forward=False
    )
