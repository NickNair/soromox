"""Threadlike execution retaining quadrature operands for a Warp Tape.

Strain, routing, and force projection use the same functions as forward execution.
Only allocation and reduction scheduling differ.
"""

import warp as wp

from soromox.execution.warp.common.recorded import (
    make_recorded_kernel,
)
from soromox.execution.warp.rod.jets import J, SpatialVectorJet, accumulate, strain_pair
from soromox.execution.warp.rod.strain import (
    RodStrainData,
    strain_column,
    strain_value,
)

from ..actuation.threadlike import (
    _gvs_local_moment,
    project_threadlike_moment,
    threadlike_strain_component,
)


@wp.struct
class _RecordedThreadlikeData:
    """Inputs, routing constants and retained force buffers for one rod.

    S, Q, L, D and A denote segments, padded quadrature points, padded local
    coordinates, internal coordinates and actuators. Floating arrays are FP64;
    coordinate maps use negative padding entries.

    Attributes:
        q: Input configuration (1, Nq).
        u: Input direct-effort commands (1, A).
        offset: Number of leading floating-base coordinates, seven or zero.
        local_mapping: Segment-local to internal-coordinate map (S, L).
        global_mapping: Internal to segment-local map (S, D).
        basis: Input scaled basis (S, Q, 6, L).
        reference: Input reference strain (S, Q, 6).
        strain: Writable retained strains (1, S, Q, 6).
        physical: Input physical arc-length positions (S, Q) [m].
        weights: Input quadrature weights (S, Q) [m].
        intercepts: Linear routing intercept vectors (A, 3) [m].
        slopes: Linear routing slope vectors (A, 3).
        starts: First active segment index per actuator.
        ends: Last active segment index per actuator, inclusive.
        scales: Per-actuator conversion from commands to routed effort.
        eps: One-element tangent-norm threshold used to handle collapsed routing.
        parts: Writable quadrature contributions (S * Q, L, A).
        force: Output internal generalized force (1, D).
    """

    field: RodStrainData
    lengths: wp.array[wp.float64]
    points: wp.array2d[wp.float64]
    q: wp.array2d[wp.float64]
    u: wp.array2d[wp.float64]
    offset: int
    local_mapping: wp.array2d[wp.int32]
    global_mapping: wp.array2d[wp.int32]
    basis: wp.array4d[wp.float64]
    reference: wp.array3d[wp.float64]
    strain: wp.array4d[wp.float64]
    physical: wp.array2d[wp.float64]
    weights: wp.array2d[wp.float64]
    intercepts: wp.array2d[wp.float64]
    slopes: wp.array2d[wp.float64]
    starts: wp.array[wp.int32]
    ends: wp.array[wp.int32]
    scales: wp.array[wp.float64]
    eps: wp.array[wp.float64]
    parts: wp.array3d[wp.float64]
    force: wp.array2d[wp.float64]


@wp.func
def _thread_strain(frame: _RecordedThreadlikeData, index: int):
    """Retain one spatial strain component at a quadrature point.

    Args:
        frame: Per-rod state, routing, geometry and retained workspace views.
        index: Flattened (segment, point, spatial row) index.

    Returns:
        result (None): Writes frame.strain.
    """
    q, offset, mapping = frame.q, frame.offset, frame.local_mapping
    basis, reference, strain = frame.basis, frame.reference, frame.strain
    segment, point, row = (
        index // (strain.shape[2] * 6),
        (index // 6) % strain.shape[2],
        index % 6,
    )
    if frame.field.kinds.shape[0] > 0:
        value = strain_value(
            frame.field,
            segment,
            frame.points[segment, point],
            q,
            0,
            frame.lengths[segment],
        )
        strain[0, segment, point, row] = reference[segment, point, row] + value[row]
    else:
        strain[0, segment, point, row] = threadlike_strain_component(
            q, mapping, basis, reference, 0, segment, point, row, offset
        )


@wp.func
def _thread_projection(frame: _RecordedThreadlikeData, index: int):
    """Project one routed quadrature wrench onto a local coordinate.

    Args:
        frame: Per-rod state, routing, geometry and retained workspace views.
        index: Flattened (quadrature item, local coordinate, path) index.

    Returns:
        result (None): Writes frame.parts, including zeros for inactive coordinates and
            paths.
    """
    strain, mapping, basis = frame.strain, frame.local_mapping, frame.basis
    points, weights, intercepts, slopes = (
        frame.physical,
        frame.weights,
        frame.intercepts,
        frame.slopes,
    )
    starts, ends, scales, eps, parts = (
        frame.starts,
        frame.ends,
        frame.scales,
        frame.eps,
        frame.parts,
    )
    item, local, path = (
        index // (parts.shape[1] * parts.shape[2]),
        (index // parts.shape[2]) % parts.shape[1],
        index % parts.shape[2],
    )
    segment = item // points.shape[1]
    point = item % points.shape[1]
    coordinate = mapping[segment, local]
    value = wp.float64(0.0)
    if coordinate >= 0 and segment >= starts[path] and segment <= ends[path]:
        moment = _gvs_local_moment(
            strain, 0, segment, point, path, points, intercepts, slopes, eps
        )
        if frame.field.kinds.shape[0] > 0:
            gradient = strain_column(
                frame.field,
                segment,
                frame.points[segment, point],
                frame.q,
                0,
                local,
                frame.lengths[segment],
            )
            value = wp.dot(gradient, moment)
        else:
            value = project_threadlike_moment(basis, segment, point, local, moment)
        value *= weights[segment, point] * scales[path]
    parts[item, local, path] = value


@wp.func
def _thread_force(frame: _RecordedThreadlikeData, index: int):
    """Reduce routed contributions into one internal generalized force.

    Args:
        frame: Per-rod state, routing, geometry and retained workspace views.
        index: Internal generalized coordinate index.

    Returns:
        result (None): Writes frame.force at the selected coordinate.
    """
    parts, u, mapping = frame.parts, frame.u, frame.global_mapping
    points, force = frame.physical.shape[1], frame.force
    coordinate = index
    value = wp.float64(0.0)
    for item in range(parts.shape[0]):
        local = mapping[item // points, coordinate]
        if local >= 0:
            for path in range(parts.shape[2]):
                value += parts[item, local, path] * u[0, path]
    force[0, coordinate] = value


_KERNELS = tuple(
    make_recorded_kernel(function, _RecordedThreadlikeData)
    for function in (_thread_strain, _thread_projection, _thread_force)
)


@wp.func
def threadlike_effort_jet(
    frame: _RecordedThreadlikeData,
    q: wp.array2d[J.scalar],
    u: wp.array2d[J.scalar],
    segment_lengths: wp.array[J.scalar],
    link_basis: wp.array4d[J.scalar],
    physical_points: wp.array2d[J.scalar],
    integration_weights: wp.array2d[J.scalar],
    environment: int,
    coordinate: int,
):
    """Project threadlike actuator forces onto one internal coordinate.

    Args:
        frame: Routing, strain and coordinate maps for a spatial rod.
        q: Internal configuration Jets.
        u: Actuator command Jets.
        segment_lengths: Physical length and direction per segment.
        link_basis: Basis values and directions at quadrature points.
        physical_points: Local quadrature distances and their directions.
        integration_weights: Quadrature weights including the physical length scale.
        environment: Row of the state and direction batch.
        coordinate: Internal generalized velocity index.

    Returns:
        Generalized actuator force and its directional derivative.
    """
    total = J.constant(wp.float64(0.0))
    for segment in range(physical_points.shape[0]):
        local = frame.global_mapping[segment, coordinate]
        if local >= 0:
            for point in range(physical_points.shape[1]):
                strain, column = SpatialVectorJet(), SpatialVectorJet()
                if frame.field.kinds.shape[0] > 0:
                    strain, column = strain_pair(
                        frame.field,
                        frame.local_mapping,
                        q,
                        segment,
                        frame.points[segment, point],
                        segment_lengths[segment],
                        coordinate,
                        environment,
                    )
                else:
                    for row in range(6):
                        column = accumulate(
                            column, row, link_basis[segment, point, row, local]
                        )
                        for slot in range(frame.local_mapping.shape[1]):
                            index = frame.local_mapping[segment, slot]
                            if index >= 0:
                                strain = accumulate(
                                    strain,
                                    row,
                                    q[environment, index]
                                    * link_basis[segment, point, row, slot],
                                )
                for row in range(6):
                    strain = accumulate(
                        strain, row, J.constant(frame.reference[segment, point, row])
                    )
                for actuator in range(frame.scales.shape[0]):
                    if (
                        segment >= frame.starts[actuator]
                        and segment <= frame.ends[actuator]
                    ):
                        slope = wp.vec3d(
                            frame.slopes[actuator, 0],
                            frame.slopes[actuator, 1],
                            frame.slopes[actuator, 2],
                        )
                        origin = wp.vec3d(
                            frame.intercepts[actuator, 0],
                            frame.intercepts[actuator, 1],
                            frame.intercepts[actuator, 2],
                        )
                        offset = origin + physical_points[segment, point] * slope
                        raw = slope + wp.cross(strain.w, offset) + strain.u
                        norm = wp.length(raw)
                        if wp.value(norm) > frame.eps[0]:
                            direction = raw / norm
                            effort = wp.dot(
                                column.w, wp.cross(offset, direction)
                            ) + wp.dot(column.u, direction)
                            total += (
                                effort
                                * integration_weights[segment, point]
                                * frame.scales[actuator]
                                * u[environment, actuator]
                            )
    return total


@wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": 1})
def _threadlike_jvp(
    frame: _RecordedThreadlikeData,
    q: wp.array2d[J.scalar],
    u: wp.array2d[J.scalar],
    segment_lengths: wp.array[J.scalar],
    link_basis: wp.array4d[J.scalar],
    physical_points: wp.array2d[J.scalar],
    integration_weights: wp.array2d[J.scalar],
    force: wp.array2d[wp.float64],
    d_force: wp.array2d[wp.float64],
):
    """Project each routed wrench on a strain column and sum its quadrature.

    Args:
        frame: Routing constants, quadrature fractions and coordinate maps.
        q: One row of internal configuration Jets without the optional base.
        u: One row of direct actuator command Jets.
        segment_lengths: Segment lengths in meters.
        link_basis: Physical strain basis at quadrature points.
        physical_points: Arc lengths of quadrature points in meters.
        integration_weights: Physical integration weights.
        force: Destination internal generalized forces.
        d_force: Destination force directions.

    Returns:
        None. Writes the value and variation for one internal coordinate.
    """
    coordinate = wp.tid()
    total = threadlike_effort_jet(
        frame,
        q,
        u,
        segment_lengths,
        link_basis,
        physical_points,
        integration_weights,
        0,
        coordinate,
    )
    force[0, coordinate] = total.value
    d_force[0, coordinate] = total.grad[0]
