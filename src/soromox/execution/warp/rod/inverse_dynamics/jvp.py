"""Inverse dynamics JVPs for planar and spatial rods.

Both paths return inertial effort and its directional derivative. The caller
can supply passive effort and its derivative to obtain total required effort.
"""

import warp as wp

from ...common.buffers import LaunchInput, _check_array, _check_disjoint
from ...derivative_method import DerivativeMethod
from ..jets.inertia import _VectorProjection

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _assemble_effort_and_jvp(
    bias: wp.array2d[wp.float64],
    gravity_inertia: wp.array2d[wp.float64],
    passive_force: wp.array2d[wp.float64],
    dbias: wp.array2d[wp.float64],
    dgravity_inertia: wp.array2d[wp.float64],
    dpassive_force: wp.array2d[wp.float64],
    force: wp.array2d[wp.float64],
    dforce: wp.array2d[wp.float64],
):
    """Assemble generalized effort and its total variation.

    Args:
        bias: Convective force.
        gravity_inertia: Gravity plus M a.
        passive_force: Optional passive forces by state.
        dbias: Convective force variation.
        dgravity_inertia: Variation of gravity plus M a.
        dpassive_force: Optional passive force variations.
        force: Required effort per state.
        dforce: Required effort directions.

    Returns:
        None. Writes one effort per state and one variation per direction.
    """
    row, i = wp.tid()
    directions = dforce.shape[0] // force.shape[0]
    state = row // directions
    if row % directions == 0:
        value = bias[row, i] + gravity_inertia[row, i]
        if passive_force:
            value += passive_force[state, i]
        force[state, i] = value
    delta = dbias[row, i] + dgravity_inertia[row, i]
    if dpassive_force:
        delta += dpassive_force[row, i]
    dforce[row, i] = delta


class JetInverseDynamicsJVP(_VectorProjection):
    """Compute effort and its JVP using Jets for the rod projection."""

    def __init__(
        self, dynamics, *, directions=1, derivative_method=DerivativeMethod.AUTODIFF
    ):
        """Prepare the force projection with a variable acceleration.

        Args:
            dynamics: Dense rod dynamics evaluator.
            directions: Consecutive seed rows per state.
            derivative_method: Local motion rule used for velocity bias.

        Returns:
            None. Allocates reusable effort and direction buffers.
        """
        rows = dynamics._direction_rows(directions)
        super().__init__(
            dynamics, rows, action_only=False, derivative_method=derivative_method
        )
        self._value = wp.empty(self.vector_shape, dtype=wp.float64, device=self.device)
        self._tangent = wp.empty(
            self.tangent_shape, dtype=wp.float64, device=self.device
        )
        terms, dots = self.project.results
        self._assemble = wp.launch(
            _assemble_effort_and_jvp,
            self.tangent_shape,
            [
                terms.bias,
                terms.gravity,
                None,
                dots.bias,
                dots.gravity,
                None,
                self._value,
                self._tangent,
            ],
            device=self.device,
            record_cmd=True,
        )
        self._passive = LaunchInput(self._assemble, 2)
        self._dpassive = LaunchInput(self._assemble, 5)

    def __call__(
        self,
        q,
        v,
        a,
        *,
        dq=None,
        dv=None,
        da=None,
        passive_force=None,
        dpassive_force=None,
        parameters=None,
        dparameters=None,
    ):
        """Evaluate inertial effort and its JVP with optional passive terms.

        Args:
            q: Configurations shaped (E, Nq).
            v: Velocities shaped (E, Nv).
            a: Prescribed acceleration shaped (E, Nv).
            dq: Configuration directions shaped (E * D, Nq).
            dv: Velocity directions shaped (E * D, Nv).
            da: Optional acceleration directions (E * D, Nv).
            passive_force: Optional passive force shaped (E, Nv).
            dpassive_force: Total passive force directions (E * D, Nv).
                Omitted directions are zero.
            parameters: Precomputed physical Jets or ordinary operands.
            dparameters: Optional seeds for bound designs.

        Returns:
            Reusable effort (E, Nv) and derivative (E * D, Nv) arrays.
        """
        device = self._value.device
        if passive_force is not None:
            _check_array(passive_force, self._value.shape, device)
        if dpassive_force is not None:
            _check_array(dpassive_force, self._tangent.shape, device)
        if passive_force is not None or dpassive_force is not None:
            _check_disjoint(
                (self._value, self._tangent), (passive_force, dpassive_force)
            )
        parameters = self.directions.resolve(parameters, dparameters)
        dq = self.directions.state(q, dq)
        dv = self.directions.state(v, dv)
        self.bind(a, da)
        self._passive.bind(passive_force)
        self._dpassive.bind(dpassive_force)
        self.project(q, v, dq, dv, parameters=parameters)
        self._assemble.launch()
        return self._value, self._tangent


@wp.kernel
def _add_passive_force_and_jvp(
    passive: wp.array2d[wp.float64],
    dpassive: wp.array2d[wp.float64],
    force: wp.array2d[wp.float64],
    dforce: wp.array2d[wp.float64],
):
    """Add passive effort and its JVP to the inertial recurrence outputs.

    Args:
        passive: Optional effort per state.
        dpassive: Optional effort variation per direction.
        force: Inertial effort per state.
        dforce: Inertial effort variation per direction.

    Returns:
        None. Updates each output row once in place.
    """
    row, column = wp.tid()
    directions = dforce.shape[0] // force.shape[0]
    if passive and row % directions == 0:
        state = row // directions
        force[state, column] += passive[state, column]
    if dpassive:
        dforce[row, column] += dpassive[row, column]


class AnalyticalInverseDynamicsJVP:
    """Compute effort and its JVP using the analytical inertial force recurrence."""

    def __init__(self, dynamics, *, directions=1):
        """Prepare a rod recurrence and the zero seeds shared across calls.

        Args:
            dynamics: Dense rod dynamics evaluator.
            directions: Seed rows per state.

        Returns:
            None. Allocates the force and direction buffers.
        """
        rows = dynamics._direction_rows(directions)
        owner = dynamics.owner
        if owner.design_parameters is not None:
            raise NotImplementedError(
                "The analytical inverse dynamics JVP does not support bound design parameters"
            )
        self.device = owner.device
        self.launch = owner._launches.inertial_force_and_jvp(
            owner.model, owner.batch_size, owner.device, directions=directions
        )
        nq, nv = owner.model.num_coordinates, owner.model.num_velocities
        self.outputs = (
            wp.empty((owner.batch_size, nv), dtype=wp.float64, device=self.device),
            wp.empty((rows, nv), dtype=wp.float64, device=self.device),
        )
        self.zero_v = wp.zeros_like(self.outputs[1])
        self.zero_q = (
            self.zero_v
            if nq == nv
            else wp.zeros((rows, nq), dtype=wp.float64, device=self.device)
        )

    def __call__(
        self,
        q,
        v,
        a,
        *,
        dq=None,
        dv=None,
        da=None,
        passive_force=None,
        dpassive_force=None,
        parameters=None,
        dparameters=None,
    ):
        """Evaluate inertial effort and its JVP with fixed physical inputs.

        Args:
            q: Configurations, including any base pose.
            v: Velocities, including any base twist in world axes.
            a: Prescribed accelerations.
            dq: Configuration directions, zero if omitted.
            dv: Velocity directions, zero if omitted.
            da: Acceleration directions, zero if omitted.
            passive_force: Optional additional effort per state.
            dpassive_force: Total passive effort directions, zero if omitted.
            parameters: Unsupported physical operands.
            dparameters: Unsupported physical directions.

        Returns:
            Reusable force and direction arrays overwritten on the next call.
        """
        if parameters is not None or dparameters is not None:
            raise NotImplementedError(
                "The analytical inverse dynamics JVP does not support physical parameters or directions"
            )
        if passive_force is not None or dpassive_force is not None:
            for x, out in zip(
                (passive_force, dpassive_force), self.outputs, strict=True
            ):
                if x is not None:
                    _check_array(x, out.shape, self.device)
            _check_disjoint(self.outputs, (passive_force, dpassive_force))
        self.launch(
            q,
            v,
            a,
            self.zero_q if dq is None else dq,
            self.zero_v if dv is None else dv,
            self.zero_v if da is None else da,
            self.outputs,
        )
        if passive_force is not None or dpassive_force is not None:
            wp.launch(
                _add_passive_force_and_jvp,
                self.outputs[1].shape,
                inputs=[passive_force, dpassive_force],
                outputs=list(self.outputs),
                device=self.device,
            )
        return self.outputs


def prepare_inverse_dynamics_jvp(
    dynamics,
    *,
    directions: int = 1,
    derivative_method: DerivativeMethod = DerivativeMethod.AUTODIFF,
) -> JetInverseDynamicsJVP | AnalyticalInverseDynamicsJVP:
    """Select the derivative method once for a prepared inverse dynamics call.

    Args:
        dynamics: Dense rod dynamics evaluator.
        directions: Consecutive seed rows per state.
        derivative_method: Use Warp Jets or the analytical inertial force JVP.

    Returns:
        A callable returning effort and its directions in reusable arrays.
    """
    if DerivativeMethod(derivative_method) is DerivativeMethod.ANALYTICAL:
        return AnalyticalInverseDynamicsJVP(dynamics, directions=directions)
    return JetInverseDynamicsJVP(dynamics, directions=directions)
