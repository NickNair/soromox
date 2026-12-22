"""Forward derivatives that use a mass matrix only through its action."""

import warp as wp

from ...common.buffers import _check_array, _require_forward_mode
from .common import InertiaAction, LaunchInput

wp.set_module_options({"enable_backward": False})


class _VectorProjection:
    """Bind an arbitrary vector to the rod projection for repeated calls."""

    def __init__(self, dynamics, rows, *, action_only):
        """Prepare the projection and its vector inputs.

        Args:
            dynamics: Dense rod dynamics evaluator.
            rows: Total number of directions.
            action_only: Skip bias and gravity when only M x is needed.

        Returns:
            None. Records the projection and expected input shapes.
        """
        self.device = dynamics.owner.device
        self.vector_shape = dynamics._v
        self.tangent_shape = (rows, dynamics._v[1])
        self.project = dynamics._prepare_jvp(
            rows, False, action=InertiaAction(), action_only=action_only
        )

    def bind(self, vector, tangent):
        """Update the inputs shared by the projection kernels.

        Args:
            vector: Generalized vectors, one per state.
            tangent: Directions grouped by state or None to hold the vector fixed.

        Returns:
            None. Resets missing directions even after a seeded call.
        """
        _require_forward_mode()
        _check_array(vector, self.vector_shape, self.device)
        if tangent is not None:
            _check_array(tangent, self.tangent_shape, self.device)
        self.project.bind_action(vector, tangent)


class InertiaActionJVP(_VectorProjection):
    """Prepared product of generalized inertia and an arbitrary vector."""

    def __init__(self, dynamics, rows):
        """Prepare a single projection column.

        Args:
            dynamics: Dense rod dynamics evaluator.
            rows: Total number of directions.

        Returns:
            None. Allocates reusable product and direction buffers.
        """
        super().__init__(dynamics, rows, action_only=True)

    def __call__(self, q, x, dq, dx=None, *, parameters=None):
        """Evaluate M x and (dM) x + M dx.

        Args:
            q: Configurations shaped (E, Nq).
            x: Generalized vectors shaped (E, Nv).
            dq: Configuration directions shaped (E * D, Nq).
            dx: Optional vector directions shaped (E * D, Nv), defaulting to zero.
            parameters: Optional spatial rod operands as in the dynamics JVP.

        Returns:
            Reusable product (E, Nv) and derivative (E * D, Nv) arrays.
        """
        self.bind(x, dx)
        return self.project(q, None, dq, None, parameters=parameters)


@wp.kernel
def _required_force(
    bias: wp.array2d[wp.float64],
    gravity_inertia: wp.array2d[wp.float64],
    passive: wp.array2d[wp.float64],
    d_bias: wp.array2d[wp.float64],
    d_gravity_inertia: wp.array2d[wp.float64],
    d_passive: wp.array2d[wp.float64],
    force: wp.array2d[wp.float64],
    tangent: wp.array2d[wp.float64],
):
    """Assemble generalized effort and its total variation.

    Args:
        bias: Convective force.
        gravity_inertia: Gravity plus M a.
        passive: Optional passive forces by state.
        d_bias: Convective force variation.
        d_gravity_inertia: Variation of gravity plus M a.
        d_passive: Optional passive force variations.
        force: Required effort per state.
        tangent: Required effort directions.

    Returns:
        None. Writes one effort per state and one variation per direction.
    """
    row, i = wp.tid()
    directions = tangent.shape[0] // force.shape[0]
    state = row // directions
    if row % directions == 0:
        value = bias[row, i] + gravity_inertia[row, i]
        if passive:
            value += passive[state, i]
        force[state, i] = value
    delta = d_bias[row, i] + d_gravity_inertia[row, i]
    if d_passive:
        delta += d_passive[row, i]
    tangent[row, i] = delta


class InverseDynamicsJVP(_VectorProjection):
    """Prepared generalized effort for a prescribed acceleration."""

    def __init__(self, dynamics, rows):
        """Prepare the force projection with a variable acceleration.

        Args:
            dynamics: Dense rod dynamics evaluator.
            rows: Total number of directions.

        Returns:
            None. Allocates reusable effort and direction buffers.
        """
        super().__init__(dynamics, rows, action_only=False)
        self._value = wp.empty(self.vector_shape, dtype=wp.float64, device=self.device)
        self._tangent = wp.empty(
            self.tangent_shape, dtype=wp.float64, device=self.device
        )
        terms, dots = self.project.results
        self._assemble = wp.launch(
            _required_force,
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
        self._d_passive = LaunchInput(self._assemble, 5)

    def __call__(
        self,
        q,
        v,
        dq,
        dv,
        *,
        acceleration,
        d_acceleration=None,
        passive_force=None,
        d_passive_force=None,
        parameters=None,
    ):
        """Evaluate M a + bias + gravity and optionally add passive effort.

        Args:
            q: Configurations shaped (E, Nq).
            v: Velocities shaped (E, Nv).
            dq: Configuration directions shaped (E * D, Nq).
            dv: Velocity directions shaped (E * D, Nv).
            acceleration: Prescribed acceleration shaped (E, Nv).
            d_acceleration: Optional acceleration directions (E * D, Nv).
            passive_force: Optional passive force shaped (E, Nv).
            d_passive_force: Total passive force directions (E * D, Nv).
                Omitted directions are zero.
            parameters: Optional spatial rod operands as in the dynamics JVP.

        Returns:
            Reusable effort (E, Nv) and derivative (E * D, Nv) arrays.
        """
        device = self._value.device
        if passive_force is not None:
            _check_array(passive_force, self._value.shape, device)
        if d_passive_force is not None:
            _check_array(d_passive_force, self._tangent.shape, device)
        self.bind(acceleration, d_acceleration)
        self._passive.bind(passive_force)
        self._d_passive.bind(d_passive_force)
        self.project(q, v, dq, dv, parameters=parameters)
        self._assemble.launch()
        return self._value, self._tangent


@wp.kernel
def _kinetic_energy(
    v: wp.array2d[wp.float64],
    dv: wp.array2d[wp.float64],
    momentum: wp.array2d[wp.float64],
    d_momentum: wp.array2d[wp.float64],
    energy: wp.array[wp.float64],
    tangent: wp.array[wp.float64],
):
    """Differentiate half the inner product of velocity and momentum.

    Args:
        v: Velocities per state.
        dv: Velocity directions.
        momentum: Generalized momenta M v.
        d_momentum: Momentum directions including M dv.
        energy: Output energy per state.
        tangent: Output energy directions.

    Returns:
        None. Writes each scalar energy and its derivatives.
    """
    row = wp.tid()
    directions = dv.shape[0] // v.shape[0]
    state = row // directions
    value = wp.float64(0.0)
    delta = wp.float64(0.0)
    for i in range(v.shape[1]):
        if row % directions == 0:
            value += v[state, i] * momentum[state, i]
        delta += dv[row, i] * momentum[state, i] + v[state, i] * d_momentum[row, i]
    if row % directions == 0:
        energy[state] = wp.float64(0.5) * value
    tangent[row] = wp.float64(0.5) * delta


class KineticEnergyJVP:
    """Prepared kinetic energy and its directions from generalized momentum."""

    def __init__(self, dynamics, rows):
        """Prepare a momentum projection and scalar outputs.

        Args:
            dynamics: Dense rod dynamics evaluator.
            rows: Total number of directions.

        Returns:
            None. Allocates reusable energy and direction buffers.
        """
        self._momentum = InertiaActionJVP(dynamics, rows)
        device = dynamics.owner.device
        self._value = wp.empty(dynamics._v[0], dtype=wp.float64, device=device)
        self._tangent = wp.empty(rows, dtype=wp.float64, device=device)
        self._energy = wp.launch(
            _kinetic_energy,
            rows,
            [None, None, *self._momentum.project.results, self._value, self._tangent],
            device=device,
            record_cmd=True,
        )
        self._velocity = LaunchInput(self._energy, 0)
        self._d_velocity = LaunchInput(self._energy, 1)

    def __call__(self, q, v, dq, dv, *, parameters=None):
        """Evaluate kinetic energy and its variation in each direction.

        Args:
            q: Configurations shaped (E, Nq).
            v: Velocities shaped (E, Nv).
            dq: Configuration directions shaped (E * D, Nq).
            dv: Velocity directions shaped (E * D, Nv).
            parameters: Optional spatial rod operands as in the dynamics JVP.

        Returns:
            Reusable energy (E,) and derivative (E * D,) arrays.
        """
        _check_array(dv, self._momentum.tangent_shape, self._value.device)
        self._momentum(q, v, dq, dv, parameters=parameters)
        self._velocity.bind(v)
        self._d_velocity.bind(dv)
        self._energy.launch()
        return self._value, self._tangent
