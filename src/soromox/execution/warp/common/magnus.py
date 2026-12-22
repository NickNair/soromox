"""Directional derivatives of the two-node Magnus map for rods with varying strain."""

from __future__ import annotations

from typing import Any

import warp as wp

from soromox.execution.warp.common.se3 import Vec6d, _ad_action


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
def magnus_jacobian_action(
    xi1: Vec6d,
    xi2: Vec6d,
    direction1: Vec6d,
    direction2: Vec6d,
    alpha: wp.float64,
    commutator_coefficient: wp.float64,
) -> Vec6d:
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
        _ad_action(direction1, xi2) + _ad_action(xi1, direction2)
    )


@wp.func
def magnus_hessian_action(
    rate1: Vec6d,
    rate2: Vec6d,
    direction1: Vec6d,
    direction2: Vec6d,
    commutator_coefficient: wp.float64,
) -> Vec6d:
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
        _ad_action(rate1, direction2) - _ad_action(rate2, direction1)
    )
