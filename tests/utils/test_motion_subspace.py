from __future__ import annotations

from functools import partial
from types import ModuleType, SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

from soromox.systems._inertia_derivatives import local_operators_pushforward
from soromox.utils.lie_algebra import se2, se3
from soromox.utils.motion_subspace import (
    motion_subspace_with_derivatives,
    motion_subspace_wrench_jacobian,
)
from soromox.utils.motion_subspace import se2 as planar
from soromox.utils.motion_subspace import se3 as spatial
from tests.lie_algebra.references import (
    matrix_series_reference,
    motion_derivative_cases,
)

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("dim,ops", [(3, planar), (6, spatial)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_motion_derivative_pullback(dim: int, ops: ModuleType, dtype: type) -> None:
    """Check differentiation through the motion and wrench derivatives.

    Args:
        dim: Number of twist components.
        ops: Planar or spatial motion subspace operations.
        dtype: Floating point type for the JAX calculation.

    Returns:
        None. Compares the derivatives and their pullbacks with a matrix series.
    """
    data, perturbation, seed, expected, expected_slope = motion_derivative_cases(dim)

    def evaluate(row: jax.Array) -> jax.Array:
        """Evaluate the four directional derivatives for one sample.

        Args:
            row: Five vectors holding the twist, rates, wrench and direction.

        Returns:
            The four directional derivatives stacked by row.
        """
        omega, v, a, w, d = row
        basis = jnp.eye(dim, dtype=row.dtype)
        *_, velocity, acceleration, bias = ops.integrated_twist_derivative_blocks(
            omega, basis, v, a, d[:, None], pose_eps=0.0, tangent_eps=0.0
        )
        projection = ops.integrated_wrench_projection_jacobian(
            omega, basis, w, d[:, None], eps=0.0
        )
        return jnp.stack((velocity, acceleration, bias, projection))[:, :, 0]

    def pullback(row: jax.Array, cotangent: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Differentiate the motion and wrench derivatives in reverse mode.

        Args:
            row: Inputs for one sample.
            cotangent: Seed array matching the four directional derivatives.

        Returns:
            Directional derivatives and the corresponding input cotangents.
        """
        result, backward = jax.vjp(evaluate, row)
        return result, backward(cotangent)[0]

    with jax.enable_x64(True):
        actual, gradient = jax.jit(jax.vmap(pullback))(
            jnp.asarray(data, dtype=dtype), jnp.asarray(seed, dtype=dtype)
        )
    tol = 3e-5 if dtype == jnp.float32 else 2e-12
    assert_allclose(actual, expected, atol=tol, rtol=tol)
    slope = (np.asarray(gradient) * perturbation).sum(axis=(1, 2))
    slope_tol = 3e-5 if dtype == jnp.float32 else 3e-12
    assert_allclose(slope, expected_slope, atol=slope_tol, rtol=slope_tol)


@pytest.mark.parametrize(
    "algebra,twist", [(se2, [1.9, 0.3, 0.2]), (se3, [1.9, 0.0, 0.0, 0.3, 0.2, 0.1])]
)
def test_pose_is_independent_of_tangent_cutoff(
    algebra: ModuleType, twist: list[float]
) -> None:
    """Compare the pose inside the Jacobian series interval with a matrix exponential.

    Args:
        algebra: Planar or spatial Lie algebra operations.
        twist: Integrated twist with a rotation of 1.9 radians.

    Returns:
        None. Checks the rotation and translation against the matrix exponential.
    """
    omega = jnp.asarray(twist, dtype=jnp.float64)
    basis = jnp.eye(len(twist), dtype=omega.dtype)
    zeros = jnp.zeros_like(omega)
    pose, *_ = motion_subspace_with_derivatives(
        omega, basis, zeros, zeros, eps=1e-8, tangent_eps=2.0
    )
    assert_allclose(pose, expm(np.asarray(algebra.hat(omega))), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("theta", [0.0, -0.0763, 1.999, 2.001])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_planar_motion_subspace(theta: float, dtype: type) -> None:
    """Compare non-square bases and directional contractions with autodiff.

    Args:
        theta: Signed reference rotation in radians.
        dtype: Floating point type for the JAX calculation.

    Returns:
        None. Compares the analytical outputs with JAX differentiation.
    """
    with jax.enable_x64(True):
        B = jnp.array([[1.0, 0.3], [0.2, -0.1], [-0.6, 0.7]], dtype=dtype)
        q = jnp.zeros(2, dtype=dtype)
        v = jnp.array([0.5, -0.1], dtype=dtype)
        a = jnp.array([-0.2, 0.6], dtype=dtype)
        wrench = jnp.array([1.0, 0.3, -0.5], dtype=dtype)
        omega = jnp.array([theta, 0.7, -0.2], dtype=dtype)
        seeds = jnp.stack([a, v, -a], axis=1)

        def subspace(position: jax.Array) -> jax.Array:
            """Evaluate the motion subspace for an affine twist.

            Args:
                position: Generalized coordinates of shape (2,).

            Returns:
                The planar Jacobian applied to the constant basis.
            """
            return se2.left_jacobian(omega + B @ position, 0.0) @ B

        def rate(position: jax.Array) -> jax.Array:
            """Differentiate the subspace along the prescribed velocity.

            Args:
                position: Generalized coordinates of shape (2,).

            Returns:
                Time derivative of the motion subspace.
            """
            return jax.jvp(subspace, (position,), (v,))[1]

        g, s, sd, dv, da = motion_subspace_with_derivatives(
            omega, B, v, a, eps=0.0, q_directions=seeds
        )
        projection = motion_subspace_wrench_jacobian(
            omega, B, wrench, eps=0.0, twist_directions=B @ seeds
        )
        expected = (
            se2.exp(omega, 0.0),
            subspace(q),
            rate(q),
            jax.jacfwd(lambda x: subspace(x) @ v)(q) @ seeds,
            jax.jacfwd(lambda x: subspace(x) @ a + rate(x) @ v)(q) @ seeds,
            jax.jacfwd(lambda x: subspace(x).T @ wrench)(q) @ seeds,
        )
        tol = 3e-6 if dtype == jnp.float32 else 1e-12
        for actual, ref in zip((g, s, sd, dv, da, projection), expected, strict=True):
            assert actual.dtype == dtype
            assert_allclose(actual, ref, rtol=tol, atol=tol)


def test_planar_changing_basis() -> None:
    """Exercise the mixed derivative and bracket contribution to effort.

    Returns:
        None. Checks acceleration and wrench derivatives for a varying basis.
    """
    with jax.enable_x64(True):
        b1 = jnp.array([[1.0, -0.3], [0.8, 0.1], [-0.5, 0.7]])
        b2 = jnp.array([[-0.2, 0.1], [0.4, -0.3], [0.9, 0.7]])
        q = jnp.array([0.3, -0.5])
        v = jnp.array([0.15, -0.4])
        a = jnp.array([0.06, 0.3])
        w = jnp.array([0.55, -0.2, 0.8])

        def twist(x: jax.Array) -> jax.Array:
            """Evaluate a quadratic planar twist.

            Args:
                x: Generalized coordinates of shape (2,).

            Returns:
                Integrated twist including the Lie bracket term.
            """
            return b1 @ x + 0.3 * se2.small_adjoint(b1 @ x) @ (b2 @ x)

        basis = jax.jacfwd(twist)

        def subspace(x: jax.Array) -> jax.Array:
            """Evaluate the subspace for the quadratic twist.

            Args:
                x: Generalized coordinates of shape (2,).

            Returns:
                The planar Jacobian applied to the varying basis.
            """
            return se2.left_jacobian(twist(x), 0.0) @ basis(x)

        def acceleration(x: jax.Array) -> jax.Array:
            """Evaluate local acceleration along the prescribed motion.

            Args:
                x: Generalized coordinates of shape (2,).

            Returns:
                The sum of direct and convective acceleration.
            """
            return subspace(x) @ a + jax.jvp(subspace, (x,), (v,))[1] @ v

        result = motion_subspace_with_derivatives(
            twist(q),
            basis(q),
            v,
            a,
            eps=0.0,
            basis_dot=jax.jvp(basis, (q,), (v,))[1],
            basis_acceleration=jax.jvp(basis, (q,), (a,))[1],
        )
        projection = motion_subspace_wrench_jacobian(
            twist(q), basis(q), w, eps=0.0, hessian_factors=(0.3, b1, b2)
        )
        assert_allclose(result[-1], jax.jacfwd(acceleration)(q), atol=1e-12, rtol=1e-12)
        assert_allclose(
            projection,
            jax.jacfwd(lambda x: subspace(x).T @ w)(q),
            atol=1e-12,
            rtol=1e-12,
        )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_constant_basis_fast_path_matches_zero_basis_rates(dtype: type) -> None:
    """Compare batched motion derivatives with explicit and implicit zero basis rates.

    Args:
        dtype: Floating point type for the motion calculations.

    Returns:
        None. Checks both motion paths and the projected wrench Jacobian.
    """
    basis = jnp.eye(6, dtype=dtype) * 0.2
    q = jnp.linspace(-0.1, 0.15, 6, dtype=dtype)
    v = jnp.linspace(0.05, -0.08, 6, dtype=dtype)
    a = jnp.linspace(-0.03, 0.02, 6, dtype=dtype)
    reference = jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=dtype)
    omega = basis @ q + reference
    eps = 1e-8
    twists = jnp.stack((reference, omega, -omega))
    evaluate = partial(motion_subspace_with_derivatives, basis=basis, v=v, a=a, eps=eps)
    zero_rates = partial(
        evaluate,
        basis_dot=jnp.zeros_like(basis),
        basis_acceleration=jnp.zeros_like(basis),
    )
    expected = jax.vmap(evaluate)(twists)
    actual = jax.vmap(zero_rates)(twists)
    rtol, atol = (3e-5, 3e-6) if dtype == jnp.float32 else (1e-12, 1e-13)
    for x, y in zip(actual, expected, strict=True):
        assert_allclose(x, y, rtol=rtol, atol=atol)
    wrench = jnp.arange(6, dtype=q.dtype) * 0.1
    # Differentiate the reference in double precision for both input types.
    rtol, atol = (3e-5, 3e-6) if dtype == jnp.float32 else (1e-10, 1e-12)
    assert_allclose(
        motion_subspace_wrench_jacobian(omega, basis, wrench, eps=eps),
        jax.jacfwd(
            lambda x: (se3.left_jacobian(basis @ x + reference, eps) @ basis).T @ wrench
        )(q.astype(jnp.float64)),
        rtol=rtol,
        atol=atol,
    )
    jax.clear_caches()


@pytest.mark.parametrize("dofs", [3, 9])
@pytest.mark.parametrize("scale", [0.0, 1e-5, 0.7])
def test_gvs_quadratic_subspace_blocks(dofs, scale):
    """Check Magnus Hessian terms against independent primal differentiation."""
    b1 = jnp.sin(jnp.arange(6 * dofs).reshape(6, dofs) + 0.4)
    b2 = jnp.cos(jnp.arange(6 * dofs).reshape(6, dofs) * 0.3)
    reference = jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    q = scale * jnp.linspace(-0.2, 0.3, dofs)
    v = jnp.linspace(0.1, -0.2, dofs)
    a = jnp.linspace(-0.15, 0.12, dofs)
    wrench = jnp.linspace(-0.3, 0.5, 6)
    coefficient = jnp.sqrt(3.0) * 0.2**2 / 12

    def increment(position):
        xi1, xi2 = b1 @ position + reference, b2 @ position + reference
        return 0.1 * (xi1 + xi2) + coefficient * se3.small_adjoint(xi1) @ xi2

    def basis(position):
        return jax.jacfwd(increment)(position)

    def subspace(position):
        return se3.left_jacobian(increment(position), eps=1e-8) @ basis(position)

    def acceleration(position):
        return subspace(position) @ a + jax.jvp(subspace, (position,), (v,))[1] @ v

    omega, z = increment(q), basis(q)
    zd = jax.jvp(basis, (q,), (v,))[1]
    zdd = jax.jvp(basis, (q,), (a,))[1]
    g, s, sd, r, acceleration_q = motion_subspace_with_derivatives(
        omega, z, v, a, eps=1e-8, basis_dot=zd, basis_acceleration=zdd
    )
    for actual, expected in (
        (g, se3.exp(omega, eps=1e-8)),
        (s, subspace(q)),
        (sd, jax.jvp(subspace, (q,), (v,))[1]),
        (r, jax.jacfwd(lambda x: subspace(x) @ v)(q)),
        (acceleration_q, jax.jacfwd(acceleration)(q)),
        (
            motion_subspace_wrench_jacobian(
                omega, z, wrench, eps=1e-8, hessian_factors=(coefficient, b1, b2)
            ),
            jax.jacfwd(lambda x: subspace(x).T @ wrench)(q),
        ),
    ):
        assert_allclose(actual, expected, rtol=1e-8, atol=2e-10)
    directions = jnp.stack((v, a), axis=1)
    contracted = motion_subspace_with_derivatives(
        omega,
        z,
        v,
        a,
        eps=1e-8,
        basis_dot=zd,
        basis_acceleration=zdd,
        q_directions=directions,
    )
    assert_allclose(contracted[3], r @ directions, rtol=1e-8, atol=2e-10)
    assert_allclose(contracted[4], acceleration_q @ directions, rtol=1e-8, atol=2e-10)
    projected = motion_subspace_wrench_jacobian(
        omega,
        z,
        wrench,
        eps=1e-8,
        hessian_factors=(coefficient, b1, b2),
        q_directions=directions,
    )
    expected = jax.jacfwd(lambda x: subspace(x).T @ wrench)(q) @ directions
    assert_allclose(projected, expected, rtol=1e-8, atol=2e-10)

    def body_motion(position, velocity):
        def body_subspace(point):
            return se3.left_jacobian(-increment(point), eps=1e-8) @ basis(point)

        body = body_subspace(position)
        return (
            se3.adjoint_inverse(se3.exp(increment(position), eps=1e-8)),
            body,
            body @ velocity,
            jax.jvp(body_subspace, (position,), (velocity,))[1] @ velocity,
        )

    velocity_direction = -0.3 * a
    actual = local_operators_pushforward(
        SimpleNamespace(global_eps=1e-8, tangent_eps=1e-8),
        omega,
        z,
        zd,
        z @ a,
        zdd,
        jax.jvp(basis, (q,), (velocity_direction,))[1],
        v,
        velocity_direction,
    )
    values, tangents = jax.jvp(body_motion, (q, v), (a, velocity_direction))
    for result, reference_value in zip(actual[::2], values, strict=True):
        assert_allclose(result, reference_value, rtol=1e-8, atol=2e-10)
    transport_direction = -se3.small_adjoint(actual[1]) @ actual[0]
    actual_tangents = (transport_direction, *actual[3::2])
    for result, reference_value in zip(actual_tangents, tangents, strict=True):
        assert_allclose(result, reference_value, rtol=1e-8, atol=2e-10)
    jax.clear_caches()


@pytest.mark.parametrize(
    "rotation, eps", [(1e-5, 1e-16), (1e-1, 1e-16), (1e-5, 0.1), (0.0, 0.1)]
)
def test_motion_subspace_derivatives_match_autodiff(
    rotation: float, eps: float
) -> None:
    """Exercise both the stable-series and closed-form derivative branches."""
    interval_length = jnp.array(1.0, dtype=jnp.float64)
    strain_basis = jnp.eye(6, dtype=jnp.float64)
    reference_strain = jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    q = jnp.array([rotation, 0.0, 0.0, 0.02, -0.01, 0.03])
    v = jnp.array([0.2, -0.3, 0.4, -0.1, 0.5, -0.2])
    a = jnp.array([-0.4, 0.1, 0.3, 0.2, -0.2, 0.6])
    wrench = jnp.array([0.3, -0.2, 0.1, -0.4, 0.6, -0.5])
    reference_eps = jnp.finfo(q.dtype).eps

    def motion_subspace(q_value: jax.Array) -> jax.Array:
        integrated_strain = interval_length * (
            strain_basis @ q_value + reference_strain
        )
        return se3.left_jacobian(integrated_strain, reference_eps) @ (
            interval_length * strain_basis
        )

    def motion_subspace_dot(q_value: jax.Array) -> jax.Array:
        return jax.jvp(motion_subspace, (q_value,), (v,))[1]

    expected_transform = se3.exp(
        interval_length * (strain_basis @ q + reference_strain),
        eps=reference_eps,
    )
    expected_subspace = motion_subspace(q)
    expected_subspace_dot = motion_subspace_dot(q)
    expected_deta_dq = jax.jacfwd(lambda value: motion_subspace(value) @ v)(q)
    expected_dS_a_dq = jax.jacfwd(lambda value: motion_subspace(value) @ a)(q)
    expected_dSd_v_dq = jax.jacfwd(lambda value: motion_subspace_dot(value) @ v)(q)
    expected_dSTF_dq = jax.jacfwd(lambda value: motion_subspace(value).T @ wrench)(q)
    q_directions = jnp.stack((v, a), axis=1)

    (
        transform,
        subspace,
        subspace_dot,
        deta_dq,
        acceleration_q,
    ) = motion_subspace_with_derivatives(
        interval_length * (strain_basis @ q + reference_strain),
        interval_length * strain_basis,
        v,
        a,
        eps=eps,
    )

    assert_allclose(transform, expected_transform, rtol=1.0e-8, atol=1.0e-10)
    assert_allclose(subspace, expected_subspace, rtol=1.0e-8, atol=1.0e-10)
    assert_allclose(subspace_dot, expected_subspace_dot, rtol=1.0e-8, atol=1.0e-10)
    assert_allclose(deta_dq, expected_deta_dq, rtol=1.0e-8, atol=1.0e-10)
    assert_allclose(
        acceleration_q, expected_dS_a_dq + expected_dSd_v_dq, rtol=1e-8, atol=1e-10
    )
    assert_allclose(
        motion_subspace_wrench_jacobian(
            interval_length * (strain_basis @ q + reference_strain),
            interval_length * strain_basis,
            wrench,
            eps=eps,
        ),
        expected_dSTF_dq,
        rtol=1.0e-8,
        atol=1.0e-10,
    )
    assert_allclose(
        motion_subspace_wrench_jacobian(
            interval_length * (strain_basis @ q + reference_strain),
            interval_length * strain_basis,
            wrench,
            eps=eps,
            q_directions=q_directions,
        ),
        expected_dSTF_dq @ q_directions,
        rtol=1.0e-8,
        atol=1.0e-10,
    )

    directional_results = motion_subspace_with_derivatives(
        interval_length * (strain_basis @ q + reference_strain),
        interval_length * strain_basis,
        v,
        a,
        eps=eps,
        q_directions=q_directions,
    )
    assert_allclose(
        directional_results[3],
        expected_deta_dq @ q_directions,
        rtol=1.0e-8,
        atol=1.0e-10,
    )
    assert_allclose(
        directional_results[4],
        (expected_dS_a_dq + expected_dSd_v_dq) @ q_directions,
        rtol=1.0e-8,
        atol=1.0e-10,
    )


@pytest.mark.parametrize(
    "dtype, x64_enabled",
    [(np.float32, False), (np.float32, True), (np.float64, True)],
)
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "jit"])
def test_motion_subspace_derivatives_preserve_precision_near_series_cutoffs(
    dtype, x64_enabled: bool, compiled: bool
) -> None:
    """Check reduced coordinates near the historical and current series cutoffs.

    Args:
        dtype: Floating point type of the motion inputs.
        x64_enabled: Whether JAX allows double precision during evaluation.
        compiled: Whether to compile the batched motion functions with JIT.

    Returns:
        None. Compares poses and derivatives with double precision autodiff.
    """
    threshold = np.finfo(dtype).eps ** (1.0 / 14.0)
    angles = np.array(
        [
            0.0,
            1e-5,
            0.0099,
            0.01,
            0.0101,
            0.02,
            0.1,
            threshold * 0.999,
            threshold * 1.001,
            1.0,
            1.999,
            2.0,
            2.001,
        ]
    )
    H = np.array(0.7, dtype=dtype)
    basis = np.eye(6, 5, dtype=dtype)
    basis[5] = [0.1, -0.2, 0.0, 0.3, -0.1]
    reference = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.03], dtype=dtype)
    velocity = np.array([0.2, -0.3, 0.4, -0.1, 0.5], dtype=dtype)
    acceleration = np.array([-0.4, 0.1, 0.3, 0.2, -0.2], dtype=dtype)
    wrench = np.array([0.3, -0.2, 0.1, -0.4, 0.6, -0.5], dtype=dtype)
    directions = np.stack([velocity, acceleration], axis=1)
    configurations = np.zeros((angles.size, 5), dtype=dtype)
    configurations[:, :3] = angles[:, None] * np.array([1, 2, -1]) / np.sqrt(6) / H
    configurations[:, 3:] = [0.02, -0.01]
    eps = 1e-8

    # Differentiate the stable primal in double precision, including for the
    # float32 cases. Round inputs first so the comparison uses the same states.
    with jax.enable_x64(True):
        h64, b64, ref64, v64, a64, f64, d64 = (
            jnp.asarray(value, dtype=jnp.float64)
            for value in (
                H,
                basis,
                reference,
                velocity,
                acceleration,
                wrench,
                directions,
            )
        )

        def motion_subspace(q):
            return se3.left_jacobian(h64 * (b64 @ q + ref64), eps) @ (h64 * b64)

        def motion_subspace_dot(q):
            return jax.jvp(motion_subspace, (q,), (v64,))[1]

        def expected_outputs(q):
            dq = jax.jacfwd(lambda x: motion_subspace(x) @ v64)(q)
            da = jax.jacfwd(lambda x: motion_subspace(x) @ a64)(q)
            dc = jax.jacfwd(lambda x: motion_subspace_dot(x) @ v64)(q)
            projection = jax.jacfwd(lambda x: motion_subspace(x).T @ f64)(q)
            return (
                se3.exp(h64 * (b64 @ q + ref64), eps),
                motion_subspace(q),
                motion_subspace_dot(q),
                dq,
                da + dc,
                projection,
                projection @ d64,
                dq @ d64,
                (da + dc) @ d64,
            )

        expected = jax.tree.map(
            np.asarray,
            jax.jit(jax.vmap(expected_outputs))(
                jnp.asarray(configurations, dtype=jnp.float64)
            ),
        )

    with jax.enable_x64(x64_enabled):
        h, b, ref, v, a, force, seeds = (
            jnp.asarray(value, dtype=dtype)
            for value in (
                H,
                basis,
                reference,
                velocity,
                acceleration,
                wrench,
                directions,
            )
        )

        def actual_outputs(q):
            full = motion_subspace_with_derivatives(
                h * (b @ q + ref), h * b, v, a, eps=eps
            )
            contracted = motion_subspace_with_derivatives(
                h * (b @ q + ref), h * b, v, a, eps=eps, q_directions=seeds
            )
            return (
                *full,
                motion_subspace_wrench_jacobian(
                    h * (b @ q + ref), h * b, force, eps=eps
                ),
                motion_subspace_wrench_jacobian(
                    h * (b @ q + ref), h * b, force, eps=eps, q_directions=seeds
                ),
                *contracted[3:],
            )

        evaluate = jax.vmap(actual_outputs)
        if compiled:
            evaluate = jax.jit(evaluate)
        actual = evaluate(jnp.asarray(configurations, dtype=dtype))
        rtol, atol = (3e-5, 3e-6) if dtype == np.float32 else (1e-8, 1e-10)
        for value, reference_value in zip(actual, expected, strict=True):
            assert value.dtype == np.dtype(dtype)
            assert_allclose(value, reference_value, rtol=rtol, atol=atol)


@pytest.mark.parametrize("num_dofs, h", [(2, 0.07), (5, 0.7), (6, 1.3)])
def test_motion_subspace_derivatives_match_independent_matrix_series(num_dofs, h):
    """Validate dense bases, nonzero reference curvature, and large rotations.

    Args:
        num_dofs: Number of generalized coordinates.
        h: Integration length.

    Returns:
        None. Compares motion and projected wrench derivatives with the matrix series.
    """
    rng = np.random.default_rng(85133 + num_dofs)
    basis = rng.normal(size=(6, num_dofs)) * 0.6
    samples, expected = [], []
    for angle in (0.0, 1e-8, 0.0099, 0.0101, 0.075, 0.077, 0.1, 0.31, 0.33, 1, 3, 6):
        q = rng.normal(size=num_dofs) * 0.1
        velocity = rng.normal(size=num_dofs) * 0.3
        acceleration = rng.normal(size=num_dofs) * 0.2
        wrench = rng.normal(size=6)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        reference = np.array([0.0, 0, 0, 1, 0.05, -0.08])
        reference[:3] = axis * angle / h - (basis @ q)[:3]
        samples.append((q, reference, velocity, acceleration, wrench))
        expected.append(
            matrix_series_reference(
                h, basis, reference, q, velocity, acceleration, wrench
            )
        )

    def evaluate(q, reference, velocity, acceleration, wrench):
        return (
            *motion_subspace_with_derivatives(
                h * (jnp.asarray(basis) @ q + reference),
                h * jnp.asarray(basis),
                velocity,
                acceleration,
                eps=1e-08,
            ),
            motion_subspace_wrench_jacobian(
                h * (jnp.asarray(basis) @ q + reference),
                h * jnp.asarray(basis),
                wrench,
                eps=1e-08,
            ),
        )

    actual = jax.jit(jax.vmap(evaluate))(
        *(jnp.asarray(np.stack(values)) for values in zip(*samples, strict=True))
    )
    for value, reference_values in zip(
        actual,
        zip(*[(*e[:4], e[4] + e[5], e[6]) for e in expected], strict=True),
        strict=True,
    ):
        assert_allclose(value, np.stack(reference_values), rtol=2e-9, atol=2e-10)


@pytest.mark.parametrize("scale", [0.0, 1e-5, 0.4])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_body_jacobian_directional_operators_match_autodiff(scale, dtype):
    """Right-Jacobian products avoid transporting left-Jacobian derivatives."""
    # Compare derivative algorithms at full float32 matmul precision on GPU.
    with jax.default_matmul_precision("highest"):
        omega = jnp.array(
            [scale, -0.3 * scale, 0.2 * scale, 0.1, -0.2, 0.3], dtype=dtype
        )
        v, dq, dv = (
            jnp.linspace(-0.04 + shift, 0.06 + shift, 6, dtype=dtype)
            for shift in (0.0, 0.01, -0.02)
        )
        eps = 1e-6

        def tangent(x):
            return se3.left_jacobian(-x, eps=eps)

        x, t, td, dt, mixed, rate = (
            se3._kinematic_operators_with_state_directional_derivatives(
                omega, v, dq, dv, eps, eps, right=True
            )
        )
        expected = (
            se3.adjoint_inverse(se3.exp(omega, eps=eps)),
            tangent(omega),
            jax.jvp(tangent, (omega,), (v,))[1],
            jax.jvp(tangent, (omega,), (dq,))[1],
            jax.jvp(lambda z: jax.jvp(tangent, (z,), (v,))[1], (omega,), (dq,))[1],
            jax.jvp(tangent, (omega,), (dv,))[1],
        )
        for actual, reference in zip(
            (x, t, td, dt, mixed, rate), expected, strict=True
        ):
            assert_allclose(
                actual,
                reference,
                rtol=2e-5,
                atol=2e-7 if dtype == jnp.float32 else 1e-10,
            )
