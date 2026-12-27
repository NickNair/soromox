# ruff: noqa: SIM109, UP018
"""Convert GVS strain operands and cache nodal derivatives for forward kernels."""

import numpy as np
import warp as wp

from soromox.execution.warp.rod.strain import (
    RodStrainData,
    StrainSample,
    _strain_term_motion,
)


def native_strain_data(operands, *, device, requires_grad=False):
    """Copy host descriptors once; evaluation subsequently uses native arrays only.

    Args:
        operands: Kernel-independent arrays and layout metadata for native execution.
        device: Warp device on which buffers and kernels are created.
        requires_grad: Whether native arrays participate in recorded Warp
            differentiation.

    Returns:
        Native Warp descriptor structure backed by the supplied operand arrays.
    """

    result = RodStrainData()
    if operands is not None:
        for name in ("kinds", "coordinates", "basis", "weights", "starts"):
            dtype = (
                wp.int32 if name in ("kinds", "coordinates", "basis") else wp.float64
            )
            setattr(
                result,
                name,
                wp.array(
                    np.asarray(getattr(operands, name)),
                    dtype=dtype,
                    device=device,
                    requires_grad=requires_grad and name == "weights",
                ),
            )
        result.angular_scaling = int(operands.angular_scaling)
    return result


@wp.func
def strain_sample_with_derivatives(
    data: RodStrainData,
    segment: int,
    s_normalized: wp.float64,
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    item: int,
    length: wp.float64,
    derivative_cache: wp.array3d[wp.float64],
    cell: int,
    node: int,
) -> StrainSample:
    """Sample motion and retain three derivatives per term at each Magnus node.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        segment: Segment index or resolved segment parameters for this operation.
        s_normalized: Normalized reference-link abscissa in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.
        v: Generalized velocities corresponding to the configuration.
        item: Flattened simulation/segment/cell work-item index.
        length: Physical reference link length in metres.
        derivative_cache: Caller-owned nodal strain-gradient cache, indexed by cell,
            term, and derivative slot.
        cell: Flattened cell-cache row index.
        node: Magnus node index, zero or one.

    Returns:
        Strain-motion sample; nodal term gradients are additionally written to the
        supplied cache.
    """
    result = StrainSample()
    for term in range(data.kinds.shape[1]):
        kind = data.kinds[segment, term]
        gradient = wp.vec3d()
        if kind != 0:
            motion, gradient = _strain_term_motion(
                data, segment, term, kind, s_normalized, q, v, item
            )
            for row in range(6):
                weight = data.weights[segment, term, row]
                if row < 3 and data.angular_scaling != 0:
                    weight = weight / length
                result[0, row] += weight * motion[0]
                result[1, row] += weight * motion[1]
                result[2, row] += weight * motion[2]
        for coordinate in range(3):
            derivative_cache[cell, term, 3 * node + coordinate] = gradient[coordinate]
    return result


@wp.func
def strain_columns_from_derivatives(
    data: RodStrainData,
    segment: int,
    column: int,
    length: wp.float64,
    cache: wp.array3d[wp.float64],
    cell: int,
):
    """Reconstruct both nodal Jacobian columns from current cached term gradients.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        segment: Segment index or resolved segment parameters for this operation.
        column: Local generalized-coordinate column assigned to this thread.
        length: Physical reference link length in metres.
        cache: Prepared nodal strain gradients reused by coordinate-column projection.
        cell: Flattened cell-cache row index.

    Returns:
        First and second nodal strain-Jacobian columns, each a six-vector.
    """
    first, second = wp.spatial_vectord(), wp.spatial_vectord()
    for term in range(data.kinds.shape[1]):
        kind = data.kinds[segment, term]
        ia, ib, ic = (
            data.coordinates[segment, term, 0],
            data.coordinates[segment, term, 1],
            data.coordinates[segment, term, 2],
        )
        relevant = column == ia or (kind != 1 and (column == ib or column == ic))
        if kind != 0 and relevant:
            g1, g2 = wp.float64(0.0), wp.float64(0.0)
            if column == ia:
                g1 += cache[cell, term, 0]
                g2 += cache[cell, term, 3]
            if kind != 1:
                if column == ib:
                    g1 += cache[cell, term, 1]
                    g2 += cache[cell, term, 4]
                if column == ic:
                    g1 += cache[cell, term, 2]
                    g2 += cache[cell, term, 5]
            for row in range(6):
                weight = data.weights[segment, term, row]
                if row < 3 and data.angular_scaling != 0:
                    weight = weight / length
                first[row] += weight * g1
                second[row] += weight * g2
    return first, second
