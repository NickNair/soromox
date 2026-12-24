"""Forward derivatives that use a mass matrix only through its action."""

import warp as wp

from ...common.buffers import _check_array, _require_forward_mode
from ...derivative_method import DerivativeMethod
from ...design.directions import PhysicalDirections
from .common import InertiaAction, LaunchInput

wp.set_module_options({"enable_backward": False})


class _VectorProjection:
    """Bind an arbitrary vector to the rod projection for repeated calls."""

    def __init__(
        self,
        dynamics,
        rows,
        *,
        action_only,
        derivative_method=DerivativeMethod.AUTODIFF,
    ):
        """Prepare the projection and its vector inputs.

        Args:
            dynamics: Dense rod dynamics evaluator.
            rows: Total number of directions.
            action_only: Skip bias and gravity when only M x is needed.
            derivative_method: Local motion rule for inverse dynamics.

        Returns:
            None. Records the projection and expected input shapes.
        """
        self.directions = PhysicalDirections(dynamics.owner, rows // dynamics._q[0])
        self.device = dynamics.owner.device
        self.vector_shape = dynamics._v
        self.tangent_shape = (rows, dynamics._v[1])
        self.project = dynamics._prepare_jvp(
            rows,
            False,
            action=InertiaAction(),
            action_only=action_only,
            derivative_method=derivative_method,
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

    def __call__(self, q, x, *, dq=None, dx=None, parameters=None, dparameters=None):
        """Evaluate M x and (dM) x + M dx.

        Args:
            q: Configurations shaped (E, Nq).
            x: Generalized vectors shaped (E, Nv).
            dq: Configuration directions shaped (E * D, Nq).
            dx: Optional vector directions shaped (E * D, Nv), defaulting to zero.
            parameters: Precomputed physical Jets or ordinary operands.
            dparameters: Optional seeds for bound designs.

        Returns:
            Reusable product (E, Nv) and derivative (E * D, Nv) arrays.
        """
        parameters = self.directions.resolve(parameters, dparameters)
        dq = self.directions.state(q, dq)
        self.bind(x, dx)
        return self.project(q, None, dq, None, parameters=parameters)


@wp.kernel
def _required_force(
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


class InverseDynamicsJVP(_VectorProjection):
    """Prepared generalized effort for a prescribed acceleration."""

    def __init__(self, dynamics, rows, *, derivative_method):
        """Prepare the force projection with a variable acceleration.

        Args:
            dynamics: Dense rod dynamics evaluator.
            rows: Total number of directions.
            derivative_method: Local motion rule used for velocity bias.

        Returns:
            None. Allocates reusable effort and direction buffers.
        """
        super().__init__(
            dynamics, rows, action_only=False, derivative_method=derivative_method
        )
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
        """Evaluate M a + bias + gravity and optionally add passive effort.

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
def _kinetic_energy(
    v: wp.array2d[wp.float64],
    dv: wp.array2d[wp.float64],
    momentum: wp.array2d[wp.float64],
    dmomentum: wp.array2d[wp.float64],
    energy: wp.array[wp.float64],
    denergy: wp.array[wp.float64],
):
    """Differentiate half the inner product of velocity and momentum.

    Args:
        v: Velocities per state.
        dv: Velocity directions.
        momentum: Generalized momenta M v.
        dmomentum: Momentum directions including M dv.
        energy: Output energy per state.
        denergy: Output energy directions.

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
        delta += dv[row, i] * momentum[state, i] + v[state, i] * dmomentum[row, i]
    if row % directions == 0:
        energy[state] = wp.float64(0.5) * value
    denergy[row] = wp.float64(0.5) * delta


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
        self._dvelocity = LaunchInput(self._energy, 1)

    def __call__(self, q, v, *, dq=None, dv=None, parameters=None, dparameters=None):
        """Evaluate kinetic energy and its variation in each direction.

        Args:
            q: Configurations shaped (E, Nq).
            v: Velocities shaped (E, Nv).
            dq: Configuration directions shaped (E * D, Nq).
            dv: Velocity directions shaped (E * D, Nv).
            parameters: Precomputed physical Jets or ordinary operands.
            dparameters: Optional seeds for bound designs.

        Returns:
            Reusable energy (E,) and derivative (E * D,) arrays.
        """
        dv = self._momentum.directions.state(v, dv)
        _check_array(dv, self._momentum.tangent_shape, self._value.device)
        self._momentum(
            q, v, dq=dq, dx=dv, parameters=parameters, dparameters=dparameters
        )
        self._velocity.bind(v)
        self._dvelocity.bind(dv)
        self._energy.launch()
        return self._value, self._tangent
