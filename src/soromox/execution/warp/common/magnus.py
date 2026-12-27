"""Two-node Magnus integration and derivatives for planar and spatial rods."""

from __future__ import annotations

from typing import Any

import warp as wp

from soromox.execution.warp.common.se2 import planar_bracket_linear
from soromox.execution.warp.common.se3 import _ad_action


@wp.func
def magnus_node(start: wp.float64, width: wp.float64, node: int):
    """Locate a Gauss node of the two-point Magnus rule.

    Args:
        start: Normalized distance to the cell entrance.
        width: Cell width as a fraction of the segment length.
        node: One for the first node or two for the second.

    Returns:
        Normalized distance from the segment entrance.
    """
    offset = wp.float64(2 * node - 3) * wp.sqrt(wp.float64(3.0)) / wp.float64(6.0)
    return start + (wp.float64(0.5) + offset) * width


@wp.func
def magnus_weights(distance: Any):
    """Compute the two-point Magnus weights for an integration interval.

    Args:
        distance: Physical interval length as an FP64 scalar or Jet.

    Returns:
        Weight of each strain sample and weight of their Lie bracket.
    """
    return distance * wp.float64(0.5), wp.sqrt(
        wp.float64(3.0)
    ) * distance * distance / wp.float64(12.0)


@wp.func
def _bracket(left: wp.vec3d, right: wp.vec3d):
    """Compute the SE(2) Lie bracket.

    Args:
        left: First planar twist in angular, x, y order.
        right: Second planar twist in the same order.

    Returns:
        A planar twist with zero angular component.
    """
    x, y = planar_bracket_linear(left, right)
    return wp.vec3d(wp.float64(0.0), x, y)


@wp.func
def _bracket(left: wp.spatial_vectord, right: wp.spatial_vectord):  # noqa: F811 - Warp overload
    """Compute the SE(3) Lie bracket.

    Args:
        left: First spatial twist with angular components first.
        right: Second spatial twist in the same order.

    Returns:
        The spatial twist ``ad(left) @ right``.
    """
    return _ad_action(left, right)


@wp.func
def magnus_increment(
    xi1: Any, xi2: Any, alpha: wp.float64, commutator_coefficient: wp.float64
):
    """Integrate two SE(2) or SE(3) strain samples over one cell.

    Args:
        xi1: Strain at the first Gauss node.
        xi2: Strain at the second Gauss node.
        alpha: Half the physical length of the cell.
        commutator_coefficient: Weight of the Lie bracket from ``magnus_weights``.

    Returns:
        Integrated twist in the same representation as the samples.
    """
    return alpha * (xi1 + xi2) + commutator_coefficient * _bracket(xi1, xi2)


@wp.func
def magnus_jacobian_action(
    xi1: Any,
    xi2: Any,
    direction1: Any,
    direction2: Any,
    alpha: wp.float64,
    commutator_coefficient: wp.float64,
):
    """Apply the Jacobian of the Magnus map to strain directions at both nodes.

    The directions may come from a velocity, a perturbation or a basis column.

    Args:
        xi1: Physical strain at the first Magnus node.
        xi2: Physical strain at the second Magnus node.
        direction1: Strain direction at the first node.
        direction2: Strain direction at the second node.
        alpha: Half the physical cell length.
        commutator_coefficient: Magnus commutator coefficient.

    Returns:
        Cell-twist direction.
    """
    return alpha * (direction1 + direction2) + commutator_coefficient * (
        _bracket(direction1, xi2) + _bracket(xi1, direction2)
    )


@wp.func
def magnus_hessian_action(
    rate1: Any,
    rate2: Any,
    direction1: Any,
    direction2: Any,
    commutator_coefficient: wp.float64,
):
    """Apply the mixed second derivative of the Magnus map in its two strain samples.

    Pairs with ``magnus_jacobian_action``. Only the commutator term contributes,
    so the result is independent of the samples and symmetric in the two
    direction pairs.

    A caller differentiating the cell basis in the coordinates passes the strain
    directions along ``rate`` and ``dq``. That gives ``D(basis)[rate] @ dq``
    only for strain samples affine in the coordinates. For nonlinear samples,
    the caller must also add ``magnus_jacobian_action`` applied to the second
    variations of the samples along ``rate`` and ``dq``.

    Args:
        rate1: First strain direction at the first Magnus node.
        rate2: First strain direction at the second Magnus node.
        direction1: Second strain direction at the first Magnus node.
        direction2: Second strain direction at the second Magnus node.
        commutator_coefficient: Magnus commutator coefficient.

    Returns:
        Second-order cell-twist direction.
    """
    return commutator_coefficient * (
        _bracket(rate1, direction2) - _bracket(rate2, direction1)
    )


@wp.func
def magnus_kinematics(
    xi1: Any,
    xi2: Any,
    rate1: Any,
    rate2: Any,
    distance: wp.float64,
    constant_strain: int,
):
    """Integrate one cell and its strain rate in SE(2) or SE(3).

    Args:
        xi1: Strain at the first Gauss node.
        xi2: Strain at the second Gauss node.
        rate1: Strain rate at the first node.
        rate2: Strain rate at the second node.
        distance: Physical cell length.
        constant_strain: Nonzero if strain and rate are constant over this cell.

    Returns:
        Integrated twist, time derivative, half length and bracket weight.
        The caller can reuse the weights for accelerations and basis columns.
    """
    alpha, weight = magnus_weights(distance)
    omega = distance * xi1
    rate = distance * rate1
    if constant_strain == 0:
        omega = magnus_increment(xi1, xi2, alpha, weight)
        rate = magnus_jacobian_action(xi1, xi2, rate1, rate2, alpha, weight)
    return omega, rate, alpha, weight


@wp.func
def magnus_acceleration(
    xi1: Any,
    xi2: Any,
    rate1: Any,
    rate2: Any,
    acceleration1: Any,
    acceleration2: Any,
    alpha: wp.float64,
    commutator_coefficient: wp.float64,
):
    """Take the second time derivative of the SE(2) or SE(3) Magnus increment.

    Args:
        xi1: First strain sample.
        xi2: Second strain sample.
        rate1: Time derivative of the first strain.
        rate2: Time derivative of the second strain.
        acceleration1: Second time derivative of the first strain.
        acceleration2: Second time derivative of the second strain.
        alpha: Half the physical cell length.
        commutator_coefficient: Magnus bracket weight for this cell.

    Returns:
        Integrated twist acceleration including the quadratic strain rate term.
    """
    return magnus_jacobian_action(
        xi1, xi2, acceleration1, acceleration2, alpha, commutator_coefficient
    ) + magnus_hessian_action(rate1, rate2, rate1, rate2, commutator_coefficient)
