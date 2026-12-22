# ruff: noqa: SIM109, UP018
"""Evaluate spatial strain terms shared by cell integration and material sampling."""

from typing import Any

import warp as wp

from soromox.execution.warp.common.se3 import Vec6d

from .basis import _basis_slot_value


@wp.struct
class RodStrainData:
    """Spatial strain terms for a rod cell or a material sample.

    An empty descriptor selects the fixed basis stored in the parent. Otherwise
    the cell and sample operators read the same coefficients.

    Attributes:
        kinds: Term types for each segment, with zero marking padding.
        coordinates: Up to three local coordinate indices for each term.
        basis: Basis family, order and slot of each linear term.
        weights: Coefficients mapping scalar terms to six spatial components.
        starts: Normalized start coordinate of each integration cell.
        angular_scaling: Whether to divide angular components by segment length.
        mapping: Segment coordinates mapped to the internal configuration.
        global_coordinates: Whether to read through the mapping for material samples.
    """

    kinds: wp.array2d[wp.int32]
    coordinates: wp.array3d[wp.int32]
    basis: wp.array3d[wp.int32]
    weights: wp.array3d[wp.float64]
    starts: wp.array2d[wp.float64]
    angular_scaling: int
    mapping: wp.array2d[wp.int32]
    global_coordinates: int


@wp.func
def strain_coordinate(
    data: RodStrainData, q: wp.array2d[wp.float64], segment: int, item: int, local: int
) -> wp.float64:
    """One scalar coordinate selected by the native term descriptor.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        q: Configuration coordinates in the ordering expected by this operation.
        segment: Segment index or resolved segment parameters for this operation.
        item: Flattened simulation/segment/cell work-item index.
        local: Coordinate slot within one native strain term.

    Returns:
        One scalar coordinate selected by the native term descriptor.
    """
    column = local
    if data.global_coordinates != 0:
        column = data.mapping[segment, local]
    return q[item, column]


StrainSample = wp.types.matrix(shape=(3, 6), dtype=wp.float64)


@wp.func
def profile(kind: int, z: Any):
    """Scalar shape value and its first two argument derivatives.

    Args:
        kind: Requested material response or native strain-family tag, as specified by
            the caller.
        z: Dimensionless argument of the scalar shape profile.

    Returns:
        Scalar shape value and its first two argument derivatives.
    """
    f = wp.exp(-z * z)
    first = -wp.float64(2.0) * z * f
    second = (wp.float64(4.0) * z * z - wp.float64(2.0)) * f
    if kind == 2:
        if wp.value(z) >= wp.float64(0.0):
            e = wp.exp(-z)
            f = e / (wp.float64(1.0) + e)
        else:
            f = wp.float64(1.0) / (wp.float64(1.0) + wp.exp(z))
        first = -f * (wp.float64(1.0) - f)
        second = f * (wp.float64(1.0) - f) * (wp.float64(1.0) - wp.float64(2.0) * f)
    return f, first, second


@wp.func
def _strain_term_motion(
    data: RodStrainData,
    segment: int,
    term: int,
    kind: int,
    s_normalized: wp.float64,
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    item: int,
):
    """Evaluate one scalar term's motion and coordinate gradient analytically.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        segment: Segment index or resolved segment parameters for this operation.
        term: Zero-based scalar term index within a native strain descriptor.
        kind: Requested material response or native strain-family tag, as specified by
            the caller.
        s_normalized: Normalized reference-link abscissa in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.
        v: Generalized velocities corresponding to the configuration.
        item: Flattened simulation/segment/cell work-item index.

    Returns:
        Scalar value/rate/bias vector and the three local coordinate derivatives.
    """
    gradient = wp.vec3d()
    ia = data.coordinates[segment, term, 0]
    a, av = (
        strain_coordinate(data, q, segment, item, ia),
        strain_coordinate(data, v, segment, item, ia),
    )
    value, rate, bias = wp.float64(0.0), wp.float64(0.0), wp.float64(0.0)
    if kind == 1:
        basis = _basis_slot_value(
            data.basis[segment, term, 0],
            s_normalized,
            data.basis[segment, term, 1],
            data.basis[segment, term, 2],
        )
        value, rate = a * basis, av * basis
        gradient = wp.vec3d(basis, wp.float64(0.0), wp.float64(0.0))
    else:
        ib, ic = (
            data.coordinates[segment, term, 1],
            data.coordinates[segment, term, 2],
        )
        b, c = (
            strain_coordinate(data, q, segment, item, ib),
            strain_coordinate(data, q, segment, item, ic),
        )
        bv, cv = (
            strain_coordinate(data, v, segment, item, ib),
            strain_coordinate(data, v, segment, item, ic),
        )
        distance = s_normalized - c
        z, zd, zdd = (
            b * distance,
            bv * distance - b * cv,
            -wp.float64(2.0) * bv * cv,
        )
        f, first, second = profile(kind, z)
        gradient = wp.vec3d(f, a * first * distance, -a * first * b)
        value = a * f
        rate = av * f + a * first * zd
        bias = wp.float64(2.0) * av * first * zd + a * (second * zd * zd + first * zdd)
    return wp.vec3d(value, rate, bias), gradient


@wp.func
def strain_sample(
    data: RodStrainData,
    segment: int,
    s_normalized: wp.float64,
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    item: int,
    length: wp.float64,
) -> StrainSample:
    """Three six-component rows: strain increment, strain rate, and acceleration bias.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        segment: Segment index or resolved segment parameters for this operation.
        s_normalized: Normalized reference-link abscissa in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.
        v: Generalized velocities corresponding to the configuration.
        item: Flattened simulation/segment/cell work-item index.
        length: Physical reference link length in metres.

    Returns:
        Three six-component rows: strain increment, strain rate, and acceleration bias.
    """
    result = StrainSample()
    for term in range(data.kinds.shape[1]):
        kind = data.kinds[segment, term]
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
    return result


@wp.func
def strain_column(
    data: RodStrainData,
    segment: int,
    s_normalized: wp.float64,
    q: wp.array2d[wp.float64],
    item: int,
    column: int,
    length: wp.float64,
) -> Vec6d:
    """One six-component column of the physical strain-coordinate Jacobian.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        segment: Segment index or resolved segment parameters for this operation.
        s_normalized: Normalized reference-link abscissa in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.
        item: Flattened simulation/segment/cell work-item index.
        column: Local generalized-coordinate column assigned to this thread.
        length: Physical reference link length in metres.

    Returns:
        One six-component column of the physical strain-coordinate Jacobian.
    """
    result = Vec6d()
    for term in range(data.kinds.shape[1]):
        kind = data.kinds[segment, term]
        if kind != 0:
            ia = data.coordinates[segment, term, 0]
            gradient = wp.float64(0.0)
            if kind == 1:
                if column == ia:
                    gradient = _basis_slot_value(
                        data.basis[segment, term, 0],
                        s_normalized,
                        data.basis[segment, term, 1],
                        data.basis[segment, term, 2],
                    )
            else:
                ib, ic = (
                    data.coordinates[segment, term, 1],
                    data.coordinates[segment, term, 2],
                )
                a, b, c = (
                    strain_coordinate(data, q, segment, item, ia),
                    strain_coordinate(data, q, segment, item, ib),
                    strain_coordinate(data, q, segment, item, ic),
                )
                distance = s_normalized - c
                f, first, second = profile(kind, b * distance)
                if column == ia:
                    gradient += f
                if column == ib:
                    gradient += a * first * distance
                if column == ic:
                    gradient -= a * first * b
            for row in range(6):
                weight = data.weights[segment, term, row]
                if row < 3 and data.angular_scaling != 0:
                    weight = weight / length
                result[row] += weight * gradient
    return result


def sample_strain_data(strain, mapping):
    """Read strain coordinates directly from a rod's internal configuration.

    Cells use padded segment rows. Material samples share the same strain
    coefficients but need the mapping past preceding joints and segments.

    Args:
        strain: Cell strain descriptor, or None for a fixed basis.
        mapping: Segment-local to internal coordinate indices.

    Returns:
        A separate sampling descriptor sharing the cell coefficient arrays.
    """
    result = RodStrainData()
    if strain is None:
        return result
    for name, field in RodStrainData.vars.items():
        if name in ("mapping", "global_coordinates"):
            continue
        value = getattr(strain, name)
        if value is None:
            # Recorded layouts need array views even for inactive fields.
            value = wp.empty(
                (0,) * field.type.ndim, dtype=field.type.dtype, device=mapping.device
            )
        setattr(result, name, value)
    result.mapping = mapping
    result.global_coordinates = 1
    return result


@wp.func
def strain_value(
    data: RodStrainData,
    segment: int,
    s_normalized: wp.float64,
    q: wp.array2d[wp.float64],
    item: int,
    length: wp.float64,
) -> Vec6d:
    """Physical six-component strain increment, excluding reference strain.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        segment: Segment index or resolved segment parameters for this operation.
        s_normalized: Normalized reference-link abscissa in ``[0, 1]``.
        q: Configuration coordinates in the ordering expected by this operation.
        item: Flattened simulation/segment/cell work-item index.
        length: Physical reference link length in metres.

    Returns:
        Physical six-component strain increment, excluding reference strain.
    """
    result = Vec6d()
    for term in range(data.kinds.shape[1]):
        kind = data.kinds[segment, term]
        if kind != 0:
            a = strain_coordinate(
                data, q, segment, item, data.coordinates[segment, term, 0]
            )
            value = wp.float64(0.0)
            if kind == 1:
                value = a * _basis_slot_value(
                    data.basis[segment, term, 0],
                    s_normalized,
                    data.basis[segment, term, 1],
                    data.basis[segment, term, 2],
                )
            else:
                b = strain_coordinate(
                    data, q, segment, item, data.coordinates[segment, term, 1]
                )
                c = strain_coordinate(
                    data, q, segment, item, data.coordinates[segment, term, 2]
                )
                f, first, second = profile(kind, b * (s_normalized - c))
                value = a * f
            for row in range(6):
                weight = data.weights[segment, term, row]
                if row < 3 and data.angular_scaling != 0:
                    weight = weight / length
                result[row] += weight * value
    return result
