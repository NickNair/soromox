# ruff: noqa: SIM109, UP018
"""Native sectional material integration using the GVS strain sampling contract."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import warp as wp
from jax import Array

from soromox.execution.warp.common.se3 import Vec6d
from soromox.execution.warp.rod.strain import (
    RodStrainData,
    strain_column,
    strain_value,
)

from .operands import GVSStrainOperands
from .strain_parameterization import native_strain_data


class GVSMaterialOperands(eqx.Module):
    """Physical sectional operators and constant coordinate-space contributions."""

    field: GVSStrainOperands
    mapping: Array
    inverse_mapping: Array
    points: Array
    weights: Array
    lengths: Array
    elastic: Array
    viscous: Array
    constant_elastic: Array
    constant_viscous: Array

    @classmethod
    def from_model(cls, model):
        """Build the quadrature data and constant material operators for a rod.

        Args:
            model (GVS): Model with resolved strain and material parameters.

        Returns:
            result (GVSMaterialOperands): Sectional operators and joint and link matrices.
        """
        points = model.integration_points[:, 1:-1]
        k = jnp.zeros((model.num_internal_dofs, model.num_internal_dofs))
        d = jnp.zeros_like(k)
        offset = 0
        for segment in model.params.segments:
            nj, nl = (
                segment.joint.stiffness.shape[0],
                segment.strain_parameterization.num_coordinates,
            )
            k = k.at[offset : offset + nj, offset : offset + nj].set(
                segment.joint.stiffness
            )
            d = d.at[offset : offset + nj, offset : offset + nj].set(
                segment.joint.damping
            )
            offset += nj
            if segment.link.material is None:
                k = k.at[offset : offset + nl, offset : offset + nl].set(
                    segment.link.stiffness
                )
                d = d.at[offset : offset + nl, offset : offset + nl].set(
                    segment.link.damping
                )
            offset += nl
        return cls(
            GVSStrainOperands.from_model(model),
            model.link_local_to_global,
            model.link_global_to_local,
            points,
            model.inner_integration_weights,
            model.segment_lengths,
            model.sectional_elastic,
            model.sectional_viscous,
            k,
            d,
        )


@wp.struct
class GVSMaterialData:
    field: RodStrainData
    q_internal: wp.array2d[wp.float64]
    inverse_mapping: wp.array2d[wp.int32]
    points: wp.array2d[wp.float64]
    weights: wp.array2d[wp.float64]
    lengths: wp.array[wp.float64]
    elastic: wp.array4d[wp.float64]
    viscous: wp.array4d[wp.float64]
    elastic_diag: wp.array3d[wp.float64]
    viscous_diag: wp.array3d[wp.float64]
    constant_elastic: wp.array2d[wp.float64]
    constant_viscous: wp.array2d[wp.float64]
    energy: wp.array[wp.float64]
    force: wp.array2d[wp.float64]
    damping: wp.array3d[wp.float64]


@wp.func
def material_point(
    data: GVSMaterialData, environment: int, segment: int, point: int, i: int, j: int
) -> wp.vec3d:
    """Weighted vector of damping-entry, elastic-force-entry, and energy contributions.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        environment: Zero-based simulation instance in the batch.
        segment: Segment index or resolved segment parameters for this operation.
        point: Zero-based material integration-point index.
        i: Row or segment index selected by the surrounding operation.
        j: Jacobian or column index used by the local operation.

    Returns:
        Weighted vector of damping-entry, elastic-force-entry, and energy contributions.
    """
    local_i, local_j = (
        data.inverse_mapping[segment, i],
        data.inverse_mapping[segment, j],
    )
    damping = wp.float64(0.0)
    force = wp.float64(0.0)
    energy = wp.float64(0.0)
    if local_i >= 0 or (i == 0 and j == 0):
        s, length = data.points[segment, point], data.lengths[segment]
        increment = strain_value(
            data.field, segment, s, data.q_internal, environment, length
        )
        gi, gj = Vec6d(), Vec6d()
        if local_i >= 0:
            gi = strain_column(
                data.field, segment, s, data.q_internal, environment, local_i, length
            )
        if local_j >= 0:
            gj = strain_column(
                data.field, segment, s, data.q_internal, environment, local_j, length
            )
        if data.elastic_diag.shape[0] > 0 or data.elastic.shape[3] == 1:
            for a in range(6):
                elastic = wp.float64(data.elastic[segment, point, a, 0])
                viscous = wp.float64(data.viscous[segment, point, a, 0])
                if data.elastic_diag.shape[0] > 0:
                    elastic = data.elastic_diag[segment, point, a]
                    viscous = data.viscous_diag[segment, point, a]
                damping += gi[a] * viscous * gj[a]
                if j == 0:
                    force += gi[a] * elastic * increment[a]
                    if i == 0:
                        energy += (
                            wp.float64(0.5) * increment[a] * elastic * increment[a]
                        )
        else:
            for a in range(6):
                for b in range(6):
                    elastic = wp.float64(data.elastic[segment, point, a, b])
                    viscous = wp.float64(data.viscous[segment, point, a, b])
                    damping += gi[a] * viscous * gj[b]
                    if j == 0:
                        force += gi[a] * elastic * increment[b]
                        if i == 0:
                            energy += (
                                wp.float64(0.5) * increment[a] * elastic * increment[b]
                            )
    return data.weights[segment, point] * wp.vec3d(damping, force, energy)


@wp.func
def constant_material_force(
    data: GVSMaterialData, environment: int, i: int
) -> wp.float64:
    """Elastic effort from the prepared constant generalized stiffness.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        environment: Zero-based simulation instance in the batch.
        i: Row or segment index selected by the surrounding operation.

    Returns:
        Elastic effort from the prepared constant generalized stiffness.
    """
    result = wp.float64(0.0)
    for k in range(data.q_internal.shape[1]):
        result += data.constant_elastic[i, k] * data.q_internal[environment, k]
    return result


@wp.func
def write_material(
    data: GVSMaterialData, environment: int, i: int, j: int, result: wp.vec3d
):
    """Evaluate write material into caller-owned buffers.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        environment: Zero-based simulation instance in the batch.
        i: Row or segment index selected by the surrounding operation.
        j: Jacobian or column index used by the local operation.
        result: Computed damping, force, and energy contributions for the selected
            entry.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    damping_output, force_output = data.damping, data.force
    damping_output[environment, i, j] = data.constant_viscous[i, j] + result[0]
    if j == 0:
        constant = constant_material_force(data, environment, i)
        force_output[environment, i] = constant + result[1]
        energy = (
            wp.float64(0.5) * data.q_internal[environment, i] * constant + result[2]
        )
        wp.atomic_add(data.energy, environment, energy)


@wp.kernel(enable_backward=False)
def material_kernel(data: GVSMaterialData):
    """Evaluate material kernel into caller-owned buffers.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    environment, i, j = wp.tid()
    result = wp.vec3d()
    for segment in range(data.points.shape[0]):
        for point in range(data.points.shape[1]):
            result += material_point(data, environment, segment, point, i, j)
    write_material(data, environment, i, j, result)


@wp.kernel(enable_backward=True)
def recorded_material_points(data: GVSMaterialData, parts: wp.array3d[wp.vec3d]):
    """Evaluate recorded material points into caller-owned buffers.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        parts: Per-point or per-component intermediate results to combine.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    environment, station, entry = wp.tid()
    i, j = entry // data.q_internal.shape[1], entry % data.q_internal.shape[1]
    segment, point = station // data.points.shape[1], station % data.points.shape[1]
    parts[environment, station, entry] = material_point(
        data, environment, segment, point, i, j
    )


@wp.kernel(enable_backward=True)
def recorded_material_sum(data: GVSMaterialData, parts: wp.array3d[wp.vec3d]):
    """Evaluate recorded material sum into caller-owned buffers.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        parts: Per-point or per-component intermediate results to combine.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    environment, i, j = wp.tid()
    result = wp.vec3d()
    for station in range(parts.shape[1]):
        result += parts[environment, station, i * data.q_internal.shape[1] + j]
    write_material(data, environment, i, j, result)


def launch_material(
    q_internal: wp.array2d[wp.float64],
    mapping: wp.array2d[wp.int32],
    inverse_mapping: wp.array2d[wp.int32],
    kinds: wp.array2d[wp.int32],
    coordinates: wp.array3d[wp.int32],
    basis: wp.array3d[wp.int32],
    term_weights: wp.array3d[wp.float64],
    angular_scaling: int,
    points: wp.array2d[wp.float64],
    weights: wp.array2d[wp.float64],
    lengths: wp.array[wp.float64],
    elastic: wp.array4d[wp.float64],
    viscous: wp.array4d[wp.float64],
    constant_elastic: wp.array2d[wp.float64],
    constant_viscous: wp.array2d[wp.float64],
    energy: wp.array[wp.float64],
    force: wp.array2d[wp.float64],
    damping: wp.array3d[wp.float64],
):
    """Evaluate launch material into caller-owned buffers.

    Args:
        q_internal: Internal configuration in the model’s coordinate order.
        mapping: Local-to-global generalized-coordinate indices.
        inverse_mapping: Global-to-local coordinate indices, with inactive entries
            marked by the layout.
        kinds: Native strain term tags: padding, fixed basis, sigmoid, or Gaussian
            pulse.
        coordinates: Native term-to-local-coordinate index table.
        basis: Fixed-basis specification or native basis descriptors used by the
            operation.
        term_weights: Six-component strain weights for each native term.
        angular_scaling: Whether angular strain rows use inverse-link-length scaling.
        points: Normalized reference-link sampling abscissae.
        weights: Quadrature weights or strain-component weights as specified by the
            native operand layout.
        lengths: Physical length of each segment, in metres.
        elastic: Physical sectional elastic operators at material quadrature points.
        viscous: Physical sectional viscous operators at material quadrature points.
        constant_elastic: Prepared constant generalized stiffness, including joint
            contributions.
        constant_viscous: Prepared constant generalized damping, including joint
            contributions.
        energy: Caller-owned per-environment elastic-energy output.
        force: Caller-owned generalized elastic-force output.
        damping: Symmetric positive-semidefinite coordinate damping matrix.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    data = GVSMaterialData()
    data.field.kinds, data.field.coordinates = kinds, coordinates
    data.field.basis, data.field.weights = basis, term_weights
    data.field.mapping, data.field.global_coordinates, data.field.angular_scaling = (
        mapping,
        1,
        angular_scaling,
    )
    data.q_internal, data.points, data.weights, data.lengths = (
        q_internal,
        points,
        weights,
        lengths,
    )
    data.inverse_mapping = inverse_mapping
    data.elastic, data.viscous = elastic, viscous
    data.constant_elastic, data.constant_viscous = constant_elastic, constant_viscous
    data.energy, data.force, data.damping = energy, force, damping
    energy.zero_()
    wp.launch(
        material_kernel, dim=damping.shape, inputs=[data], device=q_internal.device
    )


material_response = wp.jax_callable(launch_material, num_outputs=3)


@jax.custom_batching.custom_vmap
def execute_material_response(
    operands: GVSMaterialOperands, q_internal: Array
) -> list[Array]:
    """Return energy, elastic force and damping for batched internal coordinates.

    Args:
        operands: Kernel-independent arrays and layout metadata for native execution.
        q_internal: Internal configurations, shape ``(batch, internal_coordinates)``.

    Returns:
        Batched intrinsic energy, elastic force, and damping matrix arrays.
    """
    f = operands.field
    return material_response(
        q_internal,
        operands.mapping,
        operands.inverse_mapping,
        f.kinds,
        f.coordinates,
        f.basis,
        f.weights,
        int(f.angular_scaling),
        operands.points,
        operands.weights,
        operands.lengths,
        operands.elastic,
        operands.viscous,
        operands.constant_elastic,
        operands.constant_viscous,
        output_dims={
            "energy": (q_internal.shape[0],),
            "force": q_internal.shape,
            "damping": (q_internal.shape[0], q_internal.shape[1], q_internal.shape[1]),
        },
    )[-3:]


@execute_material_response.def_vmap
def _execute_material_response_vmap(
    axis_size: int,
    in_batched: tuple[Any, bool],
    operands: GVSMaterialOperands,
    q_internal: Array,
) -> tuple[list[Array], list[bool]]:
    """Batch ``execute_material_response`` with shared material operands.

    JAX supplies the axis size and batching flags first, followed by
    ``operands, q_internal`` in the wrapped function's argument order.

    Warp's default callable batching broadcasts every operand. For this kernel,
    broadcasting the segment tables repeats the material integrals. Collapse
    only the configuration axes into the native environment dimension instead.

    Args:
        axis_size: Size of the mapped axis, already present in mapped inputs.
        in_batched: Flags identifying mapped operand leaves and configurations.
        operands: Shared material and strain data for one model.
        q_internal: Internal configurations, optionally carrying an additional batch axis.

    Returns:
        Energy, force, and damping arrays with their output batching flags.

    Raises:
        ValueError: If material operands themselves carry a mapped axis.
    """
    del axis_size
    operands_batched, q_batched = in_batched
    if any(jax.tree.leaves(operands_batched)):
        raise ValueError("Batching over GVS material operands is not supported.")
    if not q_batched:
        return execute_material_response(operands, q_internal), [False, False, False]
    batch_shape = q_internal.shape[:-1]
    values = execute_material_response(
        operands, q_internal.reshape(-1, q_internal.shape[-1])
    )
    return [value.reshape((*batch_shape, *value.shape[1:])) for value in values], [
        True,
        True,
        True,
    ]


class DifferentiableGVSMaterial:
    """Integrate the material response on a Warp tape."""

    def __init__(self, operands, *, device="cpu"):
        """Copy material and strain data to the selected Warp device.

        Args:
            operands (GVSMaterialOperands): Quadrature data and material operators.
            device (wp.DeviceLike): Warp device or alias.

        Returns:
            result (None): The evaluator owns the device arrays.
        """
        self.device = wp.get_device(device)
        self.field = native_strain_data(
            operands.field, device=self.device, requires_grad=True
        )
        self.field.mapping = wp.array(
            np.asarray(operands.mapping), dtype=wp.int32, device=self.device
        )
        self.field.global_coordinates = 1
        self.inverse_mapping = wp.array(
            np.asarray(operands.inverse_mapping), dtype=wp.int32, device=self.device
        )
        self.arrays = {
            name: wp.array(
                np.asarray(getattr(operands, name)),
                dtype=wp.float64,
                device=self.device,
                requires_grad=True,
            )
            for name in (
                "points",
                "weights",
                "lengths",
                "elastic",
                "viscous",
                "constant_elastic",
                "constant_viscous",
            )
        }

    def evaluate(self, q_internal, *, parameters=None):
        """Compute energy, elastic force and damping for each rod.

        Args:
            q_internal (wp.array): Internal coordinates of shape (E, N) in FP64.
                Exclude the floating base coordinates.
            parameters (PreparedRodParameters | None): Optional physical parameters
                for this evaluation.

        Returns:
            result (tuple[wp.array, wp.array, wp.array]): Fresh arrays for energy (E,),
                elastic force (E, N) and damping (E, N, N).
        """
        if (
            q_internal.dtype != wp.float64
            or q_internal.ndim != 2
            or q_internal.device != self.device
            or q_internal.shape[1] != self.arrays["constant_elastic"].shape[0]
        ):
            raise ValueError(
                "Expected FP64 internal configurations on the evaluator device."
            )
        data = GVSMaterialData()
        data.field, data.q_internal = self.field, q_internal
        data.inverse_mapping = self.inverse_mapping
        data.elastic_diag = wp.empty((0, 0, 0), dtype=wp.float64, device=self.device)
        data.viscous_diag = data.elastic_diag
        for name, value in self.arrays.items():
            setattr(data, name, value)
        if parameters is not None:
            data.constant_elastic = parameters.joint_stiffness
            data.constant_viscous = parameters.joint_damping
            data.lengths, data.weights = (
                parameters.segment_lengths,
                parameters.integration_weights,
            )
            data.elastic_diag, data.viscous_diag = (
                parameters.elastic_diag,
                parameters.viscous_diag,
            )
        data.energy = wp.zeros(
            q_internal.shape[0],
            dtype=wp.float64,
            device=self.device,
            requires_grad=True,
        )
        data.force = wp.empty(
            q_internal.shape, dtype=wp.float64, device=self.device, requires_grad=True
        )
        data.damping = wp.empty(
            (q_internal.shape[0], q_internal.shape[1], q_internal.shape[1]),
            dtype=wp.float64,
            device=self.device,
            requires_grad=True,
        )
        parts = wp.empty(
            (
                q_internal.shape[0],
                data.points.shape[0] * data.points.shape[1],
                q_internal.shape[1] ** 2,
            ),
            dtype=wp.vec3d,
            device=self.device,
            requires_grad=True,
        )
        wp.launch(
            recorded_material_points,
            dim=parts.shape,
            inputs=[data, parts],
            device=self.device,
        )
        wp.launch(
            recorded_material_sum,
            dim=data.damping.shape,
            inputs=[data, parts],
            device=self.device,
        )
        return data.energy, data.force, data.damping


def evaluate(model, q_internal):
    """Evaluate sectional energy, elastic force, and damping for a batch.

    Args:
        model: GVS model supplying material and strain parameters.
        q_internal: Internal configurations, shape ``(batch, internal_coordinates)``.

    Returns:
        Energy, force, and damping arrays with a leading batch dimension.
    """
    return execute_material_response(GVSMaterialOperands.from_model(model), q_internal)
