"""Directional derivatives of the two-node Magnus map for spatial rods."""

from __future__ import annotations

import warp as wp

from soromox.execution.warp.common.se3 import Vec6d, _ad_action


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
