"""Shared geometry, state seeding and prepared dynamics calls for rod Jets."""

from functools import partial
from typing import Any, NamedTuple

import warp as wp

from ...common.buffers import _check_array, _require_forward_mode
from ...common.jets import J
from ...common.recorded import recorded_descriptors
from ...design import PreparedRodParameters

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.struct
class RotationJacobianCoefficients:
    """Scalar coefficients shared by the SE(2) and SE(3) motion maps.

    Derivatives are with respect to the squared rotation angle. The derivative
    of sinc follows from cosc and tanc, so only two slopes are stored.

    Attributes:
        values: Sinc, cosc and tanc in that order.
        slopes: First derivatives of cosc and tanc.
        second_derivatives: Second derivatives of cosc and tanc, used when
            differentiating the slopes.
    """

    values: wp.vec3d
    slopes: wp.vec2d
    second_derivatives: wp.vec2d


@wp.func
def rotation_coefficient_jets(
    delta: wp.float64, coefficients: RotationJacobianCoefficients
):
    """Differentiate the coefficients of the rotational Jacobian.

    Args:
        delta: Directional change of the squared rotation angle.
        coefficients: Values and slopes at the unperturbed angle.

    Returns:
        Jets of sinc, cosc and tanc, including at zero rotation.
    """
    values = coefficients.values
    slopes = coefficients.slopes
    return (
        J.directional(values[0], wp.float64(0.5) * (values[2] - values[1]) * delta),
        J.directional(values[1], slopes[0] * delta),
        J.directional(values[2], slopes[1] * delta),
    )


@wp.func
def rotation_slope_jets(delta: wp.float64, coefficients: RotationJacobianCoefficients):
    """Differentiate the slopes used in transport and convective acceleration.

    Args:
        delta: Directional change of the squared rotation angle.
        coefficients: Slopes and second derivatives at the unperturbed angle.

    Returns:
        Jets of the cosc and tanc slopes with respect to squared angle.
    """
    slopes = coefficients.slopes
    second = coefficients.second_derivatives
    return J.directional(slopes[0], second[0] * delta), J.directional(
        slopes[1], second[1] * delta
    )


@wp.func
def as_jet(value: wp.float64):
    """Lift one constant operand into a Jet.

    Args:
        value: Fixed physical scalar.

    Returns:
        A Jet with a zero direction.
    """
    return J.constant(value)


@wp.func
def as_jet(value: J.scalar):  # noqa: F811 - Warp overload
    """Preserve an existing direction.

    Args:
        value: Physical scalar with a direction.

    Returns:
        The original Jet.
    """
    return value


@wp.func
def model_at(models: wp.array[Any], row: int):
    """Select the physical model for a state or direction row.

    Args:
        models: A table with one shared entry or one entry per row.
        row: State index or flattened state and direction index.

    Returns:
        The shared descriptor or the descriptor at the requested row.
    """
    return models[0 if models.shape[0] == 1 else row]


@wp.func
def model_at(models: Any, row: int):  # noqa: F811 - Warp overload
    """Use the shared model passed by value for state derivatives.

    Args:
        models: A single planar or spatial rod descriptor.
        row: Unused because every row shares this descriptor.

    Returns:
        The original descriptor.
    """
    return models


@wp.kernel
def seed(
    values: wp.array[wp.float64],
    directions: wp.array[wp.float64],
    output: wp.array[J.scalar],
):
    """Pack one FP64 direction with each scalar.

    Args:
        values: Flattened primal array.
        directions: Flattened direction or a null array for zero direction.
        output: Destination scalar Jets.

    Returns:
        None. Writes one Jet per input element.
    """
    i = wp.tid()
    if directions:
        output[i] = J.directional(values[i], directions[i])
    else:
        output[i] = J.constant(values[i])


@wp.struct
class InertiaAction:
    """Vector to contract with the mass matrix during force projection.

    Attributes:
        vector: One generalized vector per state, or absent for ordinary terms.
        tangent: Optional variation of the vector for each direction.
    """

    vector: wp.array2d[wp.float64]
    tangent: wp.array2d[wp.float64]


@wp.func
def action_entry(action: InertiaAction, state: int, row: int, index: int):
    """Read a component of the vector in M x with its optional direction.

    Args:
        action: Generalized vectors and their directions.
        state: State owning the vector.
        row: Direction row.
        index: Generalized velocity coordinate.

    Returns:
        Scalar Jet with a zero direction when the vector is held fixed.
    """
    value = action.vector[state, index]
    if action.tangent:
        return J.directional(value, action.tangent[row, index])
    return J.constant(value)


@wp.func
def write_projection(
    environment: int,
    row: int,
    column: int,
    value: J.scalar,
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    dinertia: wp.array3d[wp.float64],
    dbias: wp.array2d[wp.float64],
    dgravity: wp.array2d[wp.float64],
):
    """Store one matrix or force entry and its direction for either rod dimension.

    Args:
        environment: Row of the state and direction batch.
        row: Generalized velocity index.
        column: Inertia column, followed by bias and gravity.
        value: Projected force before applying the gravity sign.
        inertia: Output mass matrices, or None when omitted.
        bias: Output bias forces, absent when projecting only M x.
        gravity: Gravity, M x or their sum.
        dinertia: Directional mass matrices, or None when omitted.
        dbias: Directional velocity bias forces.
        dgravity: Directional gravity forces.

    Returns:
        None. Writes the value and its derivative to the selected output.
    """
    if not bias:
        # The single column carries -J x. Store M x once per state.
        directions = dgravity.shape[0] // gravity.shape[0]
        if environment % directions == 0:
            gravity[environment // directions, row] = -value.value
        dgravity[environment, row] = -value.grad[0]
    elif column == bias.shape[1]:
        bias[environment, row] = value.value
        if dbias:
            dbias[environment, row] = value.grad[0]
    elif column > bias.shape[1]:
        gravity[environment, row] = -value.value
        if dgravity:
            dgravity[environment, row] = -value.grad[0]
    else:
        inertia[environment, row, column] = value.value
        if dinertia:
            dinertia[environment, row, column] = value.grad[0]


@wp.kernel
def seed_rows(
    values: wp.array2d[wp.float64],
    directions: wp.array2d[wp.float64],
    output: wp.array2d[J.scalar],
):
    """Broadcast each state row over its consecutive direction rows.

    Args:
        values: Configuration or velocity rows.
        directions: One tangent per output row, grouped by state.
        output: Destination Jets with the same shape as directions.

    Returns:
        None. Pairs each tangent with its state.
    """
    row, i = wp.tid()
    output[row, i] = J.directional(
        values[row // (output.shape[0] // values.shape[0]), i], directions[row, i]
    )


class ProjectionOutputs(NamedTuple):
    """Kernel output layout shared by the planar and spatial projections.

    Attributes:
        inertia: Optional mass matrices.
        bias: Convective forces, absent for a pure inertia product.
        gravity_inertia: Gravity, M x or their sum.
        dinertia: Optional mass matrix directions.
        dbias: Optional convective force directions.
        dgravity_inertia: Optional directions of the last force column.
    """

    inertia: wp.array | None
    bias: wp.array | None
    gravity_inertia: wp.array
    dinertia: wp.array | None = None
    dbias: wp.array | None = None
    dgravity_inertia: wp.array | None = None

    @property
    def columns(self):
        """Count the columns needed for the requested terms.

        Returns:
            One for M x, two for forces or Nv + 2 for all dynamics terms.
        """
        if self.inertia is not None:
            return self.inertia.shape[2] + 2
        return 1 if self.bias is None else 2


class LaunchInput:
    """Keep the last object bound to one argument of a prepared Warp launch."""

    __slots__ = ("command", "index", "value")

    def __init__(self, command, index):
        """Track a parameter initially recorded as None.

        Args:
            command: Prepared Warp launch.
            index: Argument position in the kernel signature.

        Returns:
            None. Stores the parameter location.
        """
        self.command = command
        self.index = index
        self.value = None

    def bind(self, value):
        """Update a binding when the caller replaces or removes a buffer.

        Args:
            value: Validated array or None for an omitted argument.

        Returns:
            None. In-place updates are visible through the existing binding.
        """
        if value is not self.value:
            self.command.set_param_at_index(self.index, value)
            self.value = value


def direction_rows(parameters, worlds, directions):
    """Expand shared or per-world operands in state-major direction order.

    Args:
        parameters: A shared design, or one bundle or sequence per world.
        worlds: Number of independent state rows.
        directions: Seed rows per state.

    Returns:
        One physical bundle per direction row.
    """
    if not isinstance(parameters, (list, tuple)):
        return [parameters] * (worlds * directions)
    if len(parameters) == worlds * directions and not any(
        isinstance(p, (list, tuple)) for p in parameters
    ):
        return parameters
    if len(parameters) != worlds:
        raise ValueError("Expected one physical design per world or direction")
    rows = []
    for p in parameters:
        if isinstance(p, (list, tuple)):
            if len(p) != directions:
                raise ValueError("Expected one physical seed per direction")
            rows.extend(p)
        else:
            rows.extend([p] * directions)
    return rows


def model_rows(builder, recorder, parameters, worlds, rows):
    """Upload per-direction descriptors, retaining the referenced arrays.

    Args:
        builder: Model-specific physical operand binder.
        recorder: Model constants and device.
        parameters: Shared or independent physical operands.
        worlds: Number of states.
        rows: Number of state and direction pairs.

    Returns:
        One descriptor for a shared design or one per direction row.
    """
    bound = {}
    entries = []
    for p in direction_rows(parameters, worlds, rows // worlds):
        if id(p) not in bound:
            bound[id(p)] = builder(recorder, p)
        entries.append(bound[id(p)])
    if len(bound) == 1:
        entries = entries[:1]
    return recorded_descriptors(entries, entries[0]._cls, device=recorder.device)


def seed_states(q, dq, out):
    """Attach multiple directions to each state.

    Args:
        q: FP64 configuration rows.
        dq: One row per state and direction.
        out: Reusable configuration Jets.

    Returns:
        Jet array with the shape of dq.
    """
    wp.launch(seed_rows, dq.shape, [q, dq, out], device=q.device)
    return out


class DynamicsJVP:
    """Reusable state and dynamics buffers for one homogeneous rod batch.

    Each call overwrites the returned arrays. Use independent plans for
    overlapping calls. Physical operands supplied at call time are refreshed.
    """

    def __init__(
        self,
        recorder,
        q_shape,
        v_shape,
        results,
        *,
        action_only,
        model_data,
        schedule,
        action,
        primal,
        state_data=None,
    ):
        """Prepare one dynamics call for a fixed number of directions.

        Args:
            recorder: Rod recorder that owns the model constants.
            q_shape: Shape of the configuration array before broadcasting.
            v_shape: Shape of the velocity array before broadcasting.
            results: Pair of dynamics buffers for values and derivatives.
            action_only: Project just M x into two vector buffers.
            model_data: Bind the rod constants and optional physical parameters.
            schedule: Prepare the kernels for the selected rod geometry.
            action: Inertia product inputs, or None for ordinary terms.
            primal: Optional primal outputs and acceleration solve.
            state_data: Optional specialization for fixed physical inputs.

        Returns:
            None. Retains the launch commands and their workspaces.
        """
        self._model_data = model_data
        self.recorder = recorder
        self.results = results
        descriptor = (
            model_data(recorder, None) if state_data is None else state_data(recorder)
        )
        self.model = descriptor
        device = recorder.device
        if action_only:
            outputs = ProjectionOutputs(
                None, None, results[0], dgravity_inertia=results[1]
            )
        else:
            values, dots = results
            outputs = ProjectionOutputs(
                values.inertia,
                values.bias,
                values.gravity,
                dots.inertia,
                dots.bias,
                dots.gravity,
            )
        batch = outputs.dgravity_inertia.shape[0]
        self.inputs = []
        self._action_only = action_only
        for shape in (q_shape,) if self._action_only else (q_shape, v_shape):
            jets = wp.empty((batch, shape[1]), dtype=J.scalar, device=device)
            cmd = wp.launch(
                seed_rows,
                jets.shape,
                [None, None, jets],
                device=device,
                record_cmd=True,
            )
            self.inputs.append((shape, jets, LaunchInput(cmd, 0), LaunchInput(cmd, 1)))
        qs = self.inputs[0][1]
        # M depends on configuration alone. Give the shared motion maps
        # zero rates without launching a velocity seed kernel on each call.
        vs = (
            wp.zeros((batch, v_shape[1]), dtype=J.scalar, device=device)
            if self._action_only
            else self.inputs[1][1]
        )

        self.commands = []
        self._action = action
        self._action_inputs = []
        self._launches = []
        self._design_commands = None
        self._physical_rows = None
        self._conversion = None

        def record(kernel, dim=None, *args):
            """Retain fixed inputs and workspace storage with the launch.

            Args:
                kernel: Warp kernel or a prebound acceleration solve.
                dim: Launch dimensions, omitted for a prebound solve.
                *args: Kernel arguments following the model descriptor.

            Returns:
                None. Appends a command to the prepared call.
            """
            if dim is None:
                self.commands.append(kernel)
                self._launches.append((kernel, None, ()))
                return
            command = self._command(self.model, kernel, dim, args)
            self.commands.append(command)
            self._launches.append((kernel, dim, args))

            if action is not None:
                # The planar and spatial kernels consume the vector at different
                # positions. Argument zero is always the model.
                for index, arg in enumerate(args, start=1):
                    if arg is action:
                        self._action_inputs.append((len(self.commands) - 1, index))

        self.projection_inputs = schedule(
            record,
            self.model,
            qs,
            vs,
            outputs,
            q_shape[0],
            action=action,
            primal=primal,
        )
        self.bound = self.model

    def bind_action(self, vector, tangent):
        """Bind the same vector directly to every projection that consumes it.

        Args:
            vector: Validated generalized vector per state.
            tangent: Validated directions or None to hold the vector fixed.

        Returns:
            None. Retains the inputs until they are replaced.
        """
        if vector is self._action.vector and tangent is self._action.tangent:
            return
        action = InertiaAction()
        action.vector = vector
        if tangent is not None:
            action.tangent = tangent
        for stage, index in self._action_inputs:
            self.commands[stage].set_param_at_index(index, action)
            if self._design_commands is not None:
                self._design_commands[stage].set_param_at_index(index, action)
        self._action = action

    def _command(self, model, kernel, dim, args):
        """Bind a shared model or a table of independent physical directions.

        Args:
            model: Shared descriptor or device table.
            kernel: Dynamics stage.
            dim: Launch shape.
            args: State, workspace and output buffers.

        Returns:
            Reusable Warp command.
        """
        device = self.recorder.device
        return wp.launch(
            kernel,
            dim,
            [model, *args],
            device=device,
            record_cmd=True,
            block_dim=32 if device.is_cuda else None,
        )

    def _bind_designs(self, parameters):
        """Retain a single table of live Jet operands across evaluations.

        Args:
            parameters: One physical design or a batch in state and direction order.

        Returns:
            Commands reading updated operands. Ordinary arrays need fresh seeding.
        """
        worlds = self.inputs[0][0][0]
        rows = self.inputs[0][1].shape[0]
        ordered = tuple(direction_rows(parameters, worlds, rows // worlds))
        if self._physical_rows is None or not all(
            a is b for a, b in zip(self._physical_rows, ordered, strict=True)
        ):
            builder = self._model_data
            bindings = []
            if hasattr(self.recorder, "jet_conversion"):
                builder = partial(builder, bindings=bindings)
            model = model_rows(builder, self.recorder, ordered, worlds, rows)
            conversion = self.recorder.jet_conversion(bindings) if bindings else None
            if self._design_commands is None:
                commands = [
                    kernel if dim is None else self._command(model, kernel, dim, args)
                    for kernel, dim, args in self._launches
                ]
                for stage, index in self._action_inputs:
                    commands[stage].set_param_at_index(index, self._action)
                self._design_commands = commands
            else:
                for cmd, (_, dim, _) in zip(
                    self._design_commands, self._launches, strict=True
                ):
                    if dim is not None:
                        cmd.set_param_at_index(0, model)
            self.bound = model
            self._conversion = conversion
            # Prepared bundles are frozen. FP64 fields are copied when seeded,
            # whereas Jet views observe edits in the underlying buffers.
            self._physical_rows = (
                ordered
                if all(
                    isinstance(p, PreparedRodParameters)
                    and all(
                        getattr(p, field).dtype == J.scalar
                        for field in (
                            "segment_lengths",
                            "weighted_masses",
                            "link_basis_z1_values",
                            "link_basis_z2_values",
                        )
                    )
                    for p in ordered
                )
                else None
            )
        if self._conversion is not None:
            self._conversion.launch()
        return self._design_commands

    def __call__(self, q, v, dq, dv, *, parameters=None):
        """Evaluate directions ordered by state row and then direction index.

        Args:
            q: Configuration rows (E, Nq).
            v: Velocity rows (E, Nv).
            dq: Configuration seeds (E * directions, Nq).
            dv: Velocity seeds (E * directions, Nv).
            parameters: Shared operands or one bundle per world or direction.

        Returns:
            Reusable terms and directions, each with E * directions rows.
            For M x alone, the value has one row per state.
        """
        _require_forward_mode()
        device = self.recorder.device
        commands = self.commands
        if parameters is not None:
            commands = self._bind_designs(parameters)
        inputs = ((q, dq),) if self._action_only else ((q, dq), (v, dv))
        for (shape, jets, state, direction), (values, seeds) in zip(
            self.inputs, inputs, strict=True
        ):
            _check_array(values, shape, device)
            _check_array(seeds, jets.shape, device)
            state.bind(values)
            direction.bind(seeds)
            state.command.launch()
        for cmd in commands:
            cmd.launch()
        return self.results


def seeded(values, directions=None):
    """Pack an FP64 array with a tangent, or reuse an existing jet array.

    Args:
        values: FP64 values or an array already carrying a direction.
        directions: Matching FP64 direction, defaulting to zero.

    Returns:
        Jet array with the original shape and device.
    """
    if values.dtype == J.scalar:
        return values
    out = wp.empty(values.size, dtype=J.scalar, device=values.device)
    if values.size:
        wp.launch(
            seed,
            values.size,
            [
                values.flatten(),
                None if directions is None else directions.flatten(),
                out,
            ],
            device=values.device,
        )
    return out.reshape(values.shape)
