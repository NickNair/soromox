"""SE(2) sectional inertia and wrench projections for rod derivatives."""

from typing import Any

import warp as wp

from ....common.planar_inertia import planar_momentum_components
from ..common import J
from ..motion.planar import PlanarMotionJet


@wp.func
def bias_wrench(velocity: J.vec3, momentum: J.vec3, inertial_force: J.vec3):
    """Combine the inertial and convective contributions in the body frame.

    Args:
        velocity: Section velocity.
        momentum: Weighted sectional momentum.
        inertial_force: Sectional inertia applied to the bias acceleration.

    Returns:
        Generalized bias wrench of the section.
    """
    moment, x, y = planar_momentum_components(velocity, momentum)
    return inertial_force + J.make_vec3(moment, x, y)


@wp.func
def apply_sectional_inertia(model: Any, item: int, x: J.vec3):
    """Apply the planar submatrix of a diagonal or full sectional inertia.

    Args:
        model: Planar descriptor with physical inputs in the authored layout.
        item: Spatial mass row, or minus one for an unloaded joint.
        x: Planar motion vector.

    Returns:
        Planar momentum in angular, x and y order.
    """
    result = J.vec3()
    if item >= 0:
        for i in range(3):
            if model.weighted_masses.shape[1] == 6:
                result[i] = model.weighted_masses[item, i + 2] * x[i]
            else:
                entry = J.scalar()
                for j in range(3):
                    entry += model.weighted_masses[item, (i + 2) * 6 + j + 2] * x[j]
                result[i] = entry
    return result


@wp.func
def point_force(
    operator: PlanarMotionJet,
    mass: Any,
    velocity: J.vec3,
    acceleration: J.vec3,
    motion: bool,
):
    """Project the wrench of one mass point.

    Args:
        operator: Local motion map.
        mass: Weighted sectional inertia.
        velocity: Body column at the point.
        acceleration: Convective acceleration at the point.
        motion: Whether to compute the bias force.

    Returns:
        Reactions at the segment entrance and in strain coordinates.
    """
    force = mass * velocity
    if motion:
        force = bias_wrench(velocity, force, mass * acceleration)
    return wp.transpose(operator.transform) * force, wp.transpose(
        operator.tangent
    ) * force


@wp.func
def segment_forces(
    parent: wp.array3d[J.vec3],
    local: wp.array3d[J.vec3],
    samples: int,
    environment: int,
    segment: int,
    slot: int,
):
    """Sum a single column of the quadrature forces for one segment.

    Args:
        parent: Forces in entrance coordinates.
        local: Forces in strain coordinates.
        samples: Number of quadrature points per segment.
        environment: Batch row.
        segment: Segment index.
        slot: Velocity or force column.

    Returns:
        Entrance and strain forces in the same order as the input arrays.
    """
    parent_force, local_force = J.vec3(), J.vec3()
    for p in range(samples):
        index = segment * samples + p
        parent_force += parent[environment, index, slot]
        local_force += local[environment, index, slot]
    return parent_force, local_force


@wp.func
def project_segment(
    tip: PlanarMotionJet,
    child: J.vec3,
    parent_force: J.vec3,
    local_force: J.vec3,
):
    """Project a downstream wrench and add the segment's own forces.

    Args:
        tip: Segment tip motion map.
        child: Wrench transmitted by downstream segments.
        parent_force: Integrated force in entrance coordinates.
        local_force: Integrated force in strain coordinates.

    Returns:
        Generalized wrench and reaction at the segment entrance.
    """
    wrench = local_force + wp.transpose(tip.tangent) * child
    reaction = parent_force + wp.transpose(tip.transform) * child
    return wrench, reaction
