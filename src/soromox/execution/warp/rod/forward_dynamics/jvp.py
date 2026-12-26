"""Implicit forward derivatives of the generalized acceleration solve."""

from ...derivative_method import DerivativeMethod
from ...design.directions import PhysicalDirections
from ..inverse_dynamics import AnalyticalInverseDynamicsJVP
from ..jets.common import InertiaAction
from .solve import _AccelerationSolve


class JetAccelerationJVP:
    """Differentiate the acceleration residual with Warp Jets."""

    def __init__(
        self, dynamics, *, directions=1, derivative_method=DerivativeMethod.AUTODIFF
    ):
        """Allocate factors per state and residual vectors per direction.

        Args:
            dynamics: Prepared dynamics evaluator for a single rod model.
            directions: Consecutive seed rows per state.
            derivative_method: Local motion rule for the acceleration residual.

        Returns:
            None. Binds the workspaces for repeated solves.
        """
        self._solve = _AccelerationSolve(dynamics, directions=directions)
        solve = self._solve
        self.directions = PhysicalDirections(dynamics.owner, directions)
        # Fixed rigid rods have no state columns to seed or project.
        if solve.value.shape[1] == 0:
            self._residual = None
            return
        action = InertiaAction()
        action.vector = solve.value
        self._residual = dynamics._prepare_jvp(
            solve.tangent.shape[0],
            False,
            derivative_method=derivative_method,
            action=action,
            primal=(solve.terms, solve.primal),
        )
        dots = self._residual.results[1]
        solve.prepare_tangent(
            dots.bias, dots.gravity if dynamics.owner.model.is_planar else None
        )

    def __call__(
        self,
        q,
        v,
        *,
        dq=None,
        dv=None,
        applied_force,
        dapplied_force=None,
        parameters=None,
        dparameters=None,
    ):
        """Evaluate acceleration and its directions outside a Warp tape.

        Args:
            q: Configurations shaped (E, Nq).
            v: Velocities shaped (E, Nv).
            dq: Configuration directions, (E * D, Nq).
            dv: Velocity directions, (E * D, Nv).
            applied_force: Actuation plus external force minus passive force, (E, Nv).
            dapplied_force: Total directions of the applied force, including
                state dependence, (E * D, Nv). Omit for a constant force.
            parameters: Previously prepared physical Jets.
            dparameters: Optional seeds for bound designs.

        Returns:
            Reusable FP64 acceleration (E, Nv) and tangent (E * D, Nv) arrays.
            Directions for each state are consecutive.
        """
        solve = self._solve
        solve.bind(q, v, applied_force, dq, dv, dapplied_force)
        params = self.directions.resolve(parameters, dparameters)
        if self._residual is not None:
            self._residual(
                q,
                v,
                self.directions.state(q, dq),
                self.directions.state(v, dv),
                parameters=params,
            )
            solve.tangent_solve.launch()
        return solve.outputs


class AnalyticalAccelerationJVP:
    """Differentiate forward dynamics with the analytical inertial force recurrence."""

    def __init__(self, dynamics, *, directions=1):
        """Prepare the primal solve, the recurrence and the directional solves.

        Args:
            dynamics: Prepared dynamics evaluator for a single rod model.
            directions: Consecutive seed rows per state.

        Returns:
            None. Binds the workspaces for repeated solves.

        Raises:
            NotImplementedError: For bound design parameters or a strain field
                the recurrence does not support.
        """
        self._inverse = AnalyticalInverseDynamicsJVP(dynamics, directions=directions)
        # The forward pipeline owns mutable operator and chain workspaces.
        # Independent prepared solves may run concurrently on different streams.
        self._dynamics = dynamics.owner.dynamics()
        self._solve = _AccelerationSolve(dynamics, directions=directions)
        self._solve.prepare_tangent(self._inverse.outputs[1])

    def __call__(
        self,
        q,
        v,
        *,
        dq=None,
        dv=None,
        applied_force,
        dapplied_force=None,
        parameters=None,
        dparameters=None,
    ):
        """Evaluate acceleration and its directions with fixed physical inputs.

        Args:
            q: Configurations shaped (E, Nq).
            v: Velocities shaped (E, Nv).
            dq: Configuration directions, (E * D, Nq), zero if omitted.
            dv: Velocity directions, (E * D, Nv), zero if omitted.
            applied_force: Actuation plus external force minus passive force, (E, Nv).
            dapplied_force: Total directions of the applied force, including
                state dependence, (E * D, Nv). Omit for a constant force.
            parameters: Unsupported physical operands.
            dparameters: Unsupported physical directions.

        Returns:
            Reusable FP64 acceleration (E, Nv) and tangent (E * D, Nv) arrays.
            Directions for each state are consecutive.
        """
        if parameters is not None or dparameters is not None:
            raise NotImplementedError(
                "The analytical acceleration JVP does not support physical parameters or directions"
            )
        solve = self._solve
        solve.bind(q, v, applied_force, dq, dv, dapplied_force)
        self._dynamics._launch_into(q, v, solve.terms)
        solve.primal.launch()
        # M da = df - DI[dq, dv, 0]. Omit da to hold the solved acceleration fixed.
        self._inverse(q, v, solve.value, dq=dq, dv=dv)
        solve.tangent_solve.launch()
        return solve.outputs


def prepare_acceleration_jvp(
    dynamics,
    *,
    directions: int = 1,
    derivative_method: DerivativeMethod = DerivativeMethod.AUTODIFF,
) -> JetAccelerationJVP | AnalyticalAccelerationJVP:
    """Select the derivative method once for a prepared forward dynamics call.

    Args:
        dynamics: Dense rod dynamics evaluator.
        directions: Consecutive seed rows per state.
        derivative_method: Use Warp Jets or the analytical inertial force JVP.

    Returns:
        A callable returning acceleration and its directions in reusable arrays.
    """
    if DerivativeMethod(derivative_method) is DerivativeMethod.ANALYTICAL:
        return AnalyticalAccelerationJVP(dynamics, directions=directions)
    return JetAccelerationJVP(dynamics, directions=directions)
