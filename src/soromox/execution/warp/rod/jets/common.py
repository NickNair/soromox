"""Shared geometry, state seeding and prepared dynamics calls for rod Jets."""

import warp as wp

from ...common.buffers import _check_array, _require_forward_mode

wp.set_module_options({"enable_backward": False, "max_unroll": 1})
J = wp.JetSpace(1, dtype=wp.float64)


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


@wp.func
def write_projection(
    environment: int,
    row: int,
    column: int,
    value: J.scalar,
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    d_inertia: wp.array3d[wp.float64],
    d_bias: wp.array2d[wp.float64],
    d_gravity: wp.array2d[wp.float64],
):
    """Store one matrix or force entry and its direction for either rod dimension.

    Args:
        environment: Row of the state and direction batch.
        row: Generalized velocity index.
        column: Inertia column, followed by bias and gravity.
        value: Projected force before applying the gravity sign.
        inertia: Output mass matrices, or None when omitted.
        bias: Output velocity bias forces.
        gravity: Output gravity forces.
        d_inertia: Directional mass matrices, or None when omitted.
        d_bias: Directional velocity bias forces.
        d_gravity: Directional gravity forces.

    Returns:
        None. Writes the value and its derivative to the selected output.
    """
    if column == bias.shape[1]:
        bias[environment, row] = value.value
        d_bias[environment, row] = value.grad[0]
    elif column > bias.shape[1]:
        gravity[environment, row] = -value.value
        d_gravity[environment, row] = -value.grad[0]
    else:
        inertia[environment, row, column] = value.value
        d_inertia[environment, row, column] = value.grad[0]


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


class DynamicsJVP:
    """Reusable state and dynamics buffers for one homogeneous rod batch.

    Each call overwrites the returned arrays. Use independent plans for
    overlapping calls. Physical operands supplied at call time are refreshed.
    """

    def __init__(self, recorder, q_shape, v_shape, results, *, model_data, schedule):
        """Prepare one dynamics call for a fixed number of directions.

        Args:
            recorder: Rod recorder that owns the model constants.
            q_shape: Shape of the configuration array before broadcasting.
            v_shape: Shape of the velocity array before broadcasting.
            results: Pair of dynamics buffers for values and derivatives.
            model_data: Bind the rod constants and optional physical parameters.
            schedule: Prepare the kernels for the selected rod geometry.

        Returns:
            None. Retains the launch commands and their workspaces.
        """
        self._model_data = model_data
        self.recorder = recorder
        self.results = results
        self.model = self._model_data(recorder, None)
        device = recorder.device
        batch = results[0].bias.shape[0]
        self.inputs = []
        for shape in (q_shape, v_shape):
            jets = wp.empty((batch, shape[1]), dtype=J.scalar, device=device)
            cmd = wp.launch(
                seed_rows,
                jets.shape,
                [None, None, jets],
                device=device,
                record_cmd=True,
            )
            self.inputs.append((shape, jets, cmd))
        qs, vs = (x[1] for x in self.inputs)

        self.commands = []

        def record(kernel, dim, *args):
            """Retain fixed inputs and workspace storage with the launch.

            Args:
                kernel: Warp kernel for the selected geometry.
                dim: Launch dimensions.
                *args: Kernel arguments following the model descriptor.

            Returns:
                None. Appends a command to the prepared call.
            """
            self.commands.append(
                wp.launch(
                    kernel,
                    dim,
                    [self.model, *args],
                    device=device,
                    record_cmd=True,
                    block_dim=32 if device.is_cuda else None,
                )
            )

        args = [a for t in results for a in (t.inertia, t.bias, t.gravity)]
        schedule(record, self.model, qs, vs, args, q_shape[0])
        self.bound = self.model

    def __call__(self, q, v, dq, dv, *, parameters=None):
        """Evaluate directions ordered by state row and then direction index.

        Args:
            q: Configuration rows (E, Nq).
            v: Velocity rows (E, Nv).
            dq: Configuration seeds (E * directions, Nq).
            dv: Velocity seeds (E * directions, Nv).
            parameters: Optional physical operands shared by the batch.

        Returns:
            Reusable value and tangent buffers, each with E * directions rows.
        """
        _require_forward_mode()
        device = self.recorder.device
        model = (
            self.model
            if parameters is None
            else self._model_data(self.recorder, parameters)
        )
        if model is not self.bound:
            for cmd in self.commands:
                cmd.set_param_at_index(0, model)
            self.bound = model
        for (shape, jets, cmd), values, seeds in zip(
            self.inputs, (q, v), (dq, dv), strict=True
        ):
            _check_array(values, shape, device)
            _check_array(seeds, jets.shape, device)
            cmd.set_param_at_index(0, values)
            cmd.set_param_at_index(1, seeds)
            cmd.launch()
        for cmd in self.commands:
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
