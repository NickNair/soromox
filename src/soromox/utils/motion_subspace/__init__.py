"""Analytical SE(2) and SE(3) motion-subspace derivatives of integrated twist mappings."""

__all__ = [
    "se2",
    "se3",
    "motion_subspace_with_derivatives",
    "motion_subspace_wrench_jacobian",
]

from types import ModuleType

import jax
import jax.numpy as jnp
from jax import Array

from . import se2, se3


def _operators_for_twist(omega: Array) -> ModuleType:
    """Select planar or spatial motion operations from the twist dimension.

    Args:
        omega: Integrated twist of shape (3,) or (6,).

    Returns:
        The module implementing planar or spatial motion derivatives.

    Raises:
        ValueError: If the twist has neither three nor six components.
    """
    if omega.shape[0] == 3:
        return se2
    if omega.shape[0] == 6:
        return se3
    raise ValueError("Expected a planar or spatial twist with 3 or 6 components.")


# Keep batched basis and direction products at the precision of the inputs.
@jax.default_matmul_precision("highest")
def motion_subspace_with_derivatives(
    omega: Array,
    basis: Array,
    v: Array,
    a: Array,
    *,
    eps: float | Array,
    tangent_eps: float | Array | None = None,
    basis_dot: Array | None = None,
    basis_acceleration: Array | None = None,
    basis_curvature: Array | None = None,
    q_directions: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Evaluate a planar or spatial motion subspace and its configuration derivatives.

    The twist dimension m is three in the plane and six in space.
    General integrated twists supply the contracted third derivative through
    ``basis_curvature``. All spatial vectors use the proximal frame
    and angular-first ordering. With ``T = J_l(omega)``, the local velocity is
    ``eta = S @ v`` and acceleration is ``etad = S @ a + Sd @ v``.
    Configuration derivatives hold ``v`` and ``a`` fixed.

    Args:
        omega: Integrated twist, shape ``(m,)``, including any interval scaling.
        basis: Coordinate Jacobian ``d(omega)/dq``, shape ``(m, n)``.
            Includes the same integration scaling as ``omega``.
        v: Local coordinate velocities, shape ``(n,)``.
        a: Local coordinate accelerations, shape ``(n,)``.
        eps: Small-angle threshold for the group exponential. Also used for
            the tangent coefficients unless overridden.
        tangent_eps: Optional separate threshold for the tangent-map series.
            Defaults to ``eps`` and uses the Jacobian series limits.
        basis_dot: Contraction ``D(basis)[v]``, shape ``(m, n)``.
            Omit for a constant basis.
        basis_acceleration: Contraction ``D(basis)[a]``, shape ``(m, n)``.
            Omit for a constant basis.
        basis_curvature: Contraction ``D²(basis)[v, v]``, shape ``(m, n)``.
            This vanishes for affine and quadratic twists.
            Together with ``basis_acceleration`` this is the second time
            derivative of the basis. No dense third derivative is needed.
        q_directions: Optional configuration directions, shape ``(n, k)``.
            For a constant basis the last two outputs are evaluated directly
            along these directions.

    Returns:
        Tuple ``(g, S, Sd, deta_dq, detad_dq)``. ``g = exp(omega)`` has shape
        ``(3, 3)`` in the plane or ``(4, 4)`` in space. ``S = T @ basis`` and its
        time derivative ``Sd`` have shape ``(m, n)``.
        ``deta_dq`` and ``detad_dq`` are the configuration Jacobians
        of the local velocity and acceleration, each with shape ``(m, n)``,
        or their products with ``q_directions``, each with shape ``(m, k)``.

    Raises:
        ValueError: If the twist has neither three nor six components.
    """
    ops = _operators_for_twist(omega)
    tangent_eps = eps if tangent_eps is None else tangent_eps
    if basis_dot is None and basis_acceleration is None and basis_curvature is None:
        g, S, Sd, deta_dq, dS_a_dq, dSd_v_dq = ops.integrated_twist_derivative_blocks(
            omega,
            basis,
            basis @ v,
            basis @ a,
            basis if q_directions is None else basis @ q_directions,
            pose_eps=eps,
            tangent_eps=tangent_eps,
        )
        detad_dq = dS_a_dq + dSd_v_dq
        return g, S, Sd, deta_dq, detad_dq
    basis_dot = jnp.zeros_like(basis) if basis_dot is None else basis_dot
    basis_acceleration = (
        jnp.zeros_like(basis) if basis_acceleration is None else basis_acceleration
    )
    eye = jnp.eye(omega.shape[0], dtype=omega.dtype)
    omega_dot = basis @ v
    omega_ddot = basis @ a + basis_dot @ v
    g, T, Td, deta_domega, dT_omega_ddot_domega, dTd_omega_dot_domega = (
        ops.integrated_twist_derivative_blocks(
            omega,
            eye,
            omega_dot,
            omega_ddot,
            eye,
            pose_eps=eps,
            tangent_eps=tangent_eps,
        )
    )
    S = T @ basis
    Sd = Td @ basis + T @ basis_dot
    deta_dq = deta_domega @ basis + T @ basis_dot
    detad_dq = (
        (dT_omega_ddot_domega + dTd_omega_dot_domega) @ basis
        + (Td + deta_domega) @ basis_dot
        + T @ basis_acceleration
    )
    if basis_curvature is not None:
        detad_dq = detad_dq + T @ basis_curvature
    if q_directions is not None:
        deta_dq = deta_dq @ q_directions
        detad_dq = detad_dq @ q_directions
    return g, S, Sd, deta_dq, detad_dq


@jax.default_matmul_precision("highest")
def motion_subspace_wrench_jacobian(
    omega: Array,
    basis: Array,
    wrench: Array,
    *,
    eps: float | Array,
    hessian_factors: tuple[float | Array, Array, Array] | None = None,
    q_directions: Array | None = None,
    twist_directions: Array | None = None,
    basis_wrench_directions: Array | None = None,
) -> Array:
    """Differentiate the generalized effort ``S(q).T @ wrench``.

    The twist dimension m is three in the plane and six in space.
    Here ``S = J_l(omega) @ basis``. The wrench is held fixed in the proximal
    spatial frame. Optional directions are contracted inside the analytical
    expressions without materializing the square configuration Jacobian.

    Args:
        omega: Integrated twist, shape ``(m,)``, including any interval scaling.
        basis: Coordinate Jacobian ``d(omega)/dq``, shape ``(m, n)``.
        wrench: Proximal spatial wrench ``[moment, force]``, shape ``(m,)``.
        eps: Requested Jacobian series cutoff in radians, bounded to [2, 3].
        hessian_factors: Optional tuple ``(c, B1, B2)`` for an increment whose
            quadratic term is ``c * [xi1(q), xi2(q)]``, where the bracket is
            the Lie bracket. The twist fields ``xi1`` and ``xi2`` are
            affine in configuration, with coordinate Jacobians ``B1, B2`` of
            shape ``(m, n)``. The scalar ``c`` includes integration scaling.
            These factors supply the changing-basis contribution without forming
            a rank-three Hessian. Omit when ``basis`` is constant.
        q_directions: Optional configuration directions, shape ``(n, k)``.
        twist_directions: Optional precontracted ``basis @ q_directions``,
            shape ``(m, k)``. Mutually exclusive with ``q_directions``.
        basis_wrench_directions: General changing-basis contribution
            ``D(basis)[direction].T @ J_l(omega).T @ wrench``, shape ``(n, k)``.
            Supply this instead of quadratic ``hessian_factors`` for general
            twists. It can be contracted without constructing a Hessian.

    Returns:
        Configuration Jacobian of projected effort, shape ``(n, n)``, or its
        product with ``q_directions``, shape ``(n, k)``. Rows index generalized
        effort. Columns index configuration coordinates or directions.

    Raises:
        ValueError: If the twist dimension is unsupported, the direction inputs
            overlap, or the basis derivative inputs are incompatible.
    """
    if twist_directions is not None and q_directions is not None:
        raise ValueError("Supply coordinate directions or twist directions, not both.")
    if twist_directions is not None and hessian_factors is not None:
        raise ValueError("Quadratic factors require coordinate directions.")
    if basis_wrench_directions is not None and hessian_factors is not None:
        raise ValueError("Supply general basis actions or quadratic factors, not both.")
    ops = _operators_for_twist(omega)
    if twist_directions is None:
        twist_directions = basis if q_directions is None else basis @ q_directions
    wrench_jacobian = ops.integrated_wrench_projection_jacobian(
        omega, basis, wrench, twist_directions, eps=eps
    )
    if basis_wrench_directions is not None:
        return wrench_jacobian + basis_wrench_directions
    if hessian_factors is None:
        return wrench_jacobian
    comm_coeff, B_Z1, B_Z2 = hessian_factors
    tangent_wrench = ops.algebra.left_jacobian(omega, eps=eps).T @ wrench
    coadjoint_wrench = ops.algebra.coadjoint_bar(tangent_wrench)
    B_Z1_directions = B_Z1 if q_directions is None else B_Z1 @ q_directions
    B_Z2_directions = B_Z2 if q_directions is None else B_Z2 @ q_directions
    return wrench_jacobian + comm_coeff * (
        B_Z1.T @ coadjoint_wrench @ B_Z2_directions
        + B_Z2.T @ coadjoint_wrench.T @ B_Z1_directions
    )
