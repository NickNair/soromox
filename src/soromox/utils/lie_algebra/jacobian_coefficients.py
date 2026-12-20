"""Public stable scalar coefficients for Lie-group Jacobians and maps.

Forward and inverse Lie-group Jacobians contain removable singularities at zero
rotation. Their closed forms are accurate away from the origin, while Taylor
series are needed near it for accurate reverse- and higher-order derivatives.

The cutoffs are derived for second-order autodiff, with ``u`` denoting machine
epsilon for the input dtype. The closed-form Hessian of
``(theta / 2) cot(theta / 2)`` amplifies roundoff like ``O(u / theta**2)``.
The inverse series has Hessian truncation error ``O(theta**6)``. Balancing
those errors gives ``theta**8 ~= u``, hence the common cutoff ``u**(1/8)``.
This threshold is also conservative enough for the additional subtraction and
division in the ``SE(3)`` quadratic coefficient.

The standalone forward coefficients retain terms through ``theta**8``. The Hessians of
their subtraction-based closed forms amplify roundoff like ``O(u / theta**4)``,
while the series Hessian truncation is ``O(theta**8)``. Balancing the two gives
``theta**12 ~= u`` and the forward cutoff ``u**(1/12)``.

The fused Jacobian evaluators also need derivatives with respect to the
squared angle. They use longer series through two radians and allow the
requested cutoff to extend that interval to three radians.

All helpers use the same policy: select a sufficiently high-order series near
zero, sanitize the closed-form input so batched selection cannot evaluate a
singular dead branch, and restore the unsanitized quotients under
``strict_singularities_mode``.
"""

__all__ = [
    "angle_minus_sine_over_angle_cubed",
    "forward_left_jacobian_series_threshold",
    "half_angle_cotangent",
    "inverse_left_jacobian_quadratic_coefficient",
    "inverse_left_jacobian_series_threshold",
    "one_minus_cosine_over_angle_squared",
    "sine_over_angle",
]

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

from soromox.autodiff import strict_singularities_enabled
from soromox.utils._polynomials import horner

from . import _jacobian_series as series_data


def forward_left_jacobian_series_threshold(dtype: jnp.dtype) -> Array:
    """Return the dtype-aware cutoff for forward left-Jacobian coefficients.

    For an input dtype with machine epsilon ``u``, the cutoff is ``u**(1/12)``.
    The subtraction-based forward closed forms have Hessian roundoff of order
    ``O(u / theta**4)`` near zero. The series retained in this module have
    Hessian truncation error ``O(theta**8)``; balancing the two errors gives
    ``theta**12 ~= u``.

    Args:
        dtype: Real floating-point dtype for which to construct the cutoff.

    Returns:
        Scalar array of the requested dtype containing ``u**(1/12)``.

    Notes:
        Callers may request a larger cutoff through their ``eps`` argument,
        but never a smaller dtype-aware cutoff.
    """
    return jnp.asarray(jnp.finfo(dtype).eps ** (1.0 / 12.0), dtype=dtype)


def inverse_left_jacobian_series_threshold(dtype: jnp.dtype) -> Array:
    """Return the dtype-aware cutoff for inverse left-Jacobian coefficients.

    For an input dtype with machine epsilon ``u``, the cutoff is ``u**(1/8)``.
    It balances the ``O(u / theta**2)`` roundoff amplification in the
    closed-form Hessian of ``(theta / 2) cot(theta / 2)`` against the
    ``O(theta**6)`` Hessian truncation error of the retained inverse series.

    Args:
        dtype: Real floating-point dtype for which to construct the cutoff.

    Returns:
        Scalar array of the requested dtype containing ``u**(1/8)``.

    Notes:
        This is a numerical switching threshold rather than a declaration that
        the mathematical coefficient is singular. The singularity at zero is
        removable, and both branches approximate the same analytic function.
    """
    return jnp.asarray(jnp.finfo(dtype).eps ** (1.0 / 8.0), dtype=dtype)


def _adjoint_series_cutoff(eps: float | Array, dtype: jnp.dtype) -> Array:
    """Return the angle below which the adjoint exponential uses its series.

    Args:
        eps: Requested angular cutoff in radians. Its sign is ignored.
        dtype: Floating point type of the rotation.

    Returns:
        The larger of the requested magnitude and the minimum cutoff for
        the rotation type, as a scalar of that type.
    """
    requested = jnp.abs(jnp.asarray(eps, dtype=dtype))
    minimum = jnp.asarray(jnp.finfo(dtype).eps ** (1.0 / 14.0), dtype=dtype)
    return jnp.maximum(requested, minimum)


def _forward_series_cutoff(theta: Array, eps: float | Array) -> tuple[Array, Array]:
    """Prepare stable branch arguments for a forward scalar coefficient.

    The effective cutoff is
    ``max(abs(eps), forward_left_jacobian_series_threshold(theta.dtype))``.
    Values selected for the Taylor branch are replaced by one before the
    closed-form quotient is evaluated. This sanitization matters under
    ``vmap`` and other transformations that lower scalar conditionals to
    select operations and may evaluate both operands.

    Args:
        theta: Scalar rotation angle.
        eps: User-requested minimum small-angle threshold. Its sign is ignored.

    Returns:
        Tuple ``(use_series, theta_safe)``. ``use_series`` is a scalar Boolean
        array, and ``theta_safe`` equals ``theta`` outside the series region and
        one inside it.
    """
    eps_arr = jnp.abs(jnp.asarray(eps, dtype=theta.dtype))
    threshold = jnp.maximum(
        eps_arr, forward_left_jacobian_series_threshold(theta.dtype)
    )
    use_series = jnp.abs(theta) <= threshold
    theta_safe = jnp.where(use_series, jnp.ones_like(theta), theta)
    return use_series, theta_safe


def _jacobian_series_arguments(
    angle_sq: Array, eps: float | Array, strict: bool
) -> tuple[Array, Array, Array]:
    """Return safe series and trigonometric inputs for Jacobian derivatives.

    Limit user cutoffs to the interval covered by the Taylor tables. Bound
    the inactive polynomial input too, so large rotations cannot overflow
    under batched reverse mode.

    Args:
        angle_sq: Square of the rotation angle measured in radians.
        eps: Requested series cutoff in radians, bounded to [2, 3].
        strict: Whether to use the unsanitized trigonometric formulas even at zero.

    Returns:
        The squared angle for the series, the series selection mask and the squared
        angle for the trigonometric branch.
    """
    if strict:
        return jnp.zeros_like(angle_sq), jnp.zeros_like(angle_sq, dtype=bool), angle_sq
    cutoff = jnp.clip(
        jnp.abs(jnp.asarray(eps, dtype=angle_sq.dtype)),
        series_data.SERIES_ANGLE,
        series_data.MAX_SERIES_ANGLE,
    )
    use_series = angle_sq <= cutoff**2
    return (
        jnp.where(use_series, angle_sq, 0.0),
        use_series,
        jnp.where(use_series, 1.0, angle_sq),
    )


def _forward_coefficients_and_x_derivatives(
    theta: Array, eps: float | Array = 0.0
) -> tuple[tuple[Array, Array, Array], tuple[Array, Array, Array]]:
    r"""Evaluate all forward coefficients and their analytic ``x`` derivatives.

    This private fused helper is used when one caller needs all three forward
    coefficients at the same angle. With ``x = theta**2``, it returns

    .. math::

        f(x) &= \frac{\sin\theta}{\theta}, &
        g(x) &= \frac{1 - \cos\theta}{\theta^2}, &
        h(x) &= \frac{\theta - \sin\theta}{\theta^3},

    together with ``df/dx``, ``dg/dx``, and ``dh/dx``. The explicit
    derivatives let constant-strain code differentiate a signed accumulated
    rotation without invoking runtime autodiff or dividing by ``theta``.

    Args:
        theta: Scalar signed rotation angle.
        eps: Requested Taylor cutoff in radians, bounded to [2, 3].

    Returns:
        Pair ``(coefficients, derivatives)``. Each member is a three-tuple in
        ``(sinc, cosc, tanc)`` order, and each derivative is with respect to
        ``x = theta**2``.

    Notes:
        Jacobian derivatives need a wider Taylor interval than the
        standalone exponential. Use the same series for values and slopes.
    """
    return _evaluate_forward_coefficients(
        jnp.asarray(theta) ** 2, eps, strict_singularities_enabled()
    )


@partial(jax.jit, static_argnames=("strict",), inline=True)
def _evaluate_forward_coefficients(
    angle_sq: Array, eps: float | Array, strict: bool
) -> tuple[tuple[Array, Array, Array], tuple[Array, Array, Array]]:
    """Return sinc, cosc, tanc and their derivatives in the squared angle.

    Args:
        angle_sq: Square of the rotation angle measured in radians.
        eps: Requested series cutoff in radians, bounded to [2, 3].
        strict: Whether to use the unsanitized trigonometric formulas even at zero.

    Returns:
        The tuple (sinc, cosc, tanc) and its derivative with respect to the squared
        angle.
    """
    x, use_series, safe_sq = _jacobian_series_arguments(angle_sq, eps, strict)
    theta_safe = jnp.sqrt(safe_sq)
    cosc, tanc = (horner(x, row) for row in series_data.FORWARD[1:])
    series = (1.0 - x * tanc, cosc, tanc)
    # sinc_x = (tanc - cosc) / 2, including at zero.
    derivative_series = (
        (series[2] - series[1]) * 0.5,
        *(horner(x, row) for row in series_data.FORWARD_D1[1:]),
    )
    sin_theta = jnp.sin(theta_safe)
    cos_theta = jnp.cos(theta_safe)
    closed = (
        sin_theta / theta_safe,
        (1.0 - cos_theta) / theta_safe**2,
        (theta_safe - sin_theta) / theta_safe**3,
    )
    derivative_closed = (
        (theta_safe * cos_theta - sin_theta) / (2.0 * theta_safe**3),
        (theta_safe * sin_theta + 2.0 * cos_theta - 2.0) / (2.0 * theta_safe**4),
        (3.0 * sin_theta - 2.0 * theta_safe - theta_safe * cos_theta)
        / (2.0 * theta_safe**5),
    )
    coefficients = tuple(
        jnp.where(use_series, a, b) for a, b in zip(series, closed, strict=True)
    )
    derivatives = tuple(
        jnp.where(use_series, a, b)
        for a, b in zip(derivative_series, derivative_closed, strict=True)
    )
    return coefficients, derivatives


def _forward_second_derivatives(
    theta: Array, derivatives: tuple[Array, Array, Array], *, eps: float | Array
) -> tuple[Array, Array, Array]:
    """Return second derivatives of sinc, cosc and tanc in x = theta².

    Differentiate 2x cosc' = sinc - 2 cosc and 2x tanc' = cosc - 3 tanc.
    Reuse the first derivatives and avoid these quotients near the origin.

    Args:
        theta: Signed planar rotation in radians.
        derivatives: First derivatives of sinc, cosc and tanc in the squared angle.
        eps: Requested Taylor cutoff in radians, bounded to [2, 3].

    Returns:
        The three second derivatives in the same order.
    """
    x, use_series, safe_sq = _jacobian_series_arguments(
        theta**2, eps, strict_singularities_enabled()
    )
    ds, dc, dt = derivatives
    closed = ((ds - 4 * dc) / (2 * safe_sq), (dc - 5 * dt) / (2 * safe_sq))
    ddc, ddt = (
        jnp.where(use_series, horner(x, row), value)
        for row, value in zip(series_data.FORWARD_D2[1:], closed, strict=True)
    )
    return (dt - dc) * 0.5, ddc, ddt


@partial(jax.jit, static_argnames=("strict",), inline=True)
def _evaluate_spatial_coefficients(
    angle_sq: Array, eps: float | Array, strict: bool
) -> tuple[tuple[Array, ...], tuple[Array, ...], tuple[Array, ...]]:
    """Evaluate the four spatial left Jacobian factors and their first two derivatives.

    Args:
        angle_sq: Square of the rotation angle measured in radians.
        eps: Requested series cutoff in radians, bounded to [2, 3].
        strict: Whether to use the unsanitized trigonometric formulas even at zero.

    Returns:
        Three tuples for the values, first derivatives and second derivatives in the
        squared angle. Each follows the order of adjoint powers one through four.
    """
    x, use_series, safe_sq = _jacobian_series_arguments(angle_sq, eps, strict)
    theta_safe = jnp.sqrt(safe_sq)
    series = tuple(horner(x, row) for row in series_data.SPATIAL)
    # c1' = x c3' and c2' = x c4'. Only two independent series per order.
    d3, d4 = (horner(x, row) for row in series_data.SPATIAL_D1[2:])
    e3, e4 = (horner(x, row) for row in series_data.SPATIAL_D2[2:])
    derivative_series = (x * d3, x * d4, d3, d4)
    second_derivative_series = (d3 + x * e3, d4 + x * e4, e3, e4)
    sin_theta = jnp.sin(theta_safe)
    cos_theta = jnp.cos(theta_safe)
    common = -8.0 + (8.0 - theta_safe**2) * cos_theta + 5.0 * theta_safe * sin_theta
    alternate = (
        -8.0 * theta_safe
        + (15.0 - theta_safe**2) * sin_theta
        - 7.0 * theta_safe * cos_theta
    )
    common_derivative = (
        5.0 * sin_theta
        + sin_theta * (theta_safe**2 - 8.0)
        + 3.0 * theta_safe * cos_theta
    )
    alternate_derivative = (
        -8.0
        + 5.0 * theta_safe * sin_theta
        + (15.0 - theta_safe**2) * cos_theta
        - 7.0 * cos_theta
    )
    closed = (
        (4.0 - 4.0 * cos_theta - theta_safe * sin_theta) / (2.0 * theta_safe**2),
        (4.0 * theta_safe - 5.0 * sin_theta + theta_safe * cos_theta)
        / (2.0 * theta_safe**3),
        (2.0 - 2.0 * cos_theta - theta_safe * sin_theta) / (2.0 * theta_safe**4),
        (2.0 * theta_safe - 3.0 * sin_theta + theta_safe * cos_theta)
        / (2.0 * theta_safe**5),
    )
    derivative_closed = (
        common / (4.0 * theta_safe**4),
        alternate / (4.0 * theta_safe**5),
        common / (4.0 * theta_safe**6),
        alternate / (4.0 * theta_safe**7),
    )
    second_derivative_closed = (
        (theta_safe * common_derivative - 4.0 * common) / (8.0 * theta_safe**6),
        (theta_safe * alternate_derivative - 5.0 * alternate) / (8.0 * theta_safe**7),
        (theta_safe * common_derivative - 6.0 * common) / (8.0 * theta_safe**8),
        (theta_safe * alternate_derivative - 7.0 * alternate) / (8.0 * theta_safe**9),
    )
    coefficients = tuple(
        jnp.where(use_series, series_value, closed_value)
        for series_value, closed_value in zip(series, closed, strict=True)
    )
    derivatives = tuple(
        jnp.where(use_series, series_value, closed_value)
        for series_value, closed_value in zip(
            derivative_series, derivative_closed, strict=True
        )
    )
    second_derivatives = tuple(
        jnp.where(use_series, series_value, closed_value)
        for series_value, closed_value in zip(
            second_derivative_series,
            second_derivative_closed,
            strict=True,
        )
    )
    return coefficients, derivatives, second_derivatives


def sine_over_angle(theta: Array, eps: float | Array = 0.0) -> Array:
    r"""Evaluate the analytic sinc coefficient with stable derivatives.

    The coefficient is

    .. math::

        \operatorname{sinc}(\theta) = \frac{\sin\theta}{\theta}.

    Near zero it is evaluated with the even Taylor polynomial

    .. math::

        1 - \frac{\theta^2}{3!} + \frac{\theta^4}{5!}
        - \frac{\theta^6}{7!} + \frac{\theta^8}{9!}.

    Args:
        theta: Scalar rotation angle. Positive and negative values are
            supported and produce the same coefficient.
        eps: User-requested minimum series cutoff. The effective cutoff is the
            maximum of ``abs(eps)`` and the dtype-aware forward cutoff.

    Returns:
        Scalar array with the continuous value one at ``theta == 0`` in the
        default mode.

    Notes:
        In :func:`soromox.autodiff.strict_singularities_mode`, the raw quotient
        is returned and therefore produces a non-finite value at zero. Outside
        strict mode the closed-form input is sanitized before branch selection,
        keeping values, Jacobians, and Hessians finite under JAX transforms.
    """
    theta = jnp.asarray(theta)
    if strict_singularities_enabled():
        return jnp.sin(theta) / theta

    theta_sq = theta**2
    series = horner(theta_sq, series_data.FORWARD[0][:5])
    use_series, theta_safe = _forward_series_cutoff(theta, eps)
    closed = jnp.sin(theta_safe) / theta_safe
    return jnp.where(use_series, series, closed)


def one_minus_cosine_over_angle_squared(
    theta: Array, eps: float | Array = 0.0
) -> Array:
    r"""Evaluate the analytic cosc coefficient with stable derivatives.

    The coefficient is

    .. math::

        \operatorname{cosc}(\theta)
        = \frac{1 - \cos\theta}{\theta^2},

    with Taylor polynomial

    .. math::

        \frac{1}{2!} - \frac{\theta^2}{4!}
        + \frac{\theta^4}{6!} - \frac{\theta^6}{8!}
        + \frac{\theta^8}{10!}

    in the small-angle region. This coefficient multiplies the squared skew
    matrix in Rodrigues' formula and the first skew term of the ``SE(3)`` left
    Jacobian.

    Args:
        theta: Scalar rotation angle.
        eps: User-requested minimum series cutoff. The dtype-aware forward
            cutoff remains a lower bound.

    Returns:
        Scalar array with the continuous value ``1 / 2`` at zero in default
        mode.

    Notes:
        Strict-singularity mode evaluates the unsanitized quotient, exposing
        its removable ``0 / 0`` form at zero for diagnostics.
    """
    theta = jnp.asarray(theta)
    if strict_singularities_enabled():
        return (1.0 - jnp.cos(theta)) / theta**2

    theta_sq = theta**2
    series = horner(theta_sq, series_data.FORWARD[1][:5])
    use_series, theta_safe = _forward_series_cutoff(theta, eps)
    closed = (1.0 - jnp.cos(theta_safe)) / theta_safe**2
    return jnp.where(use_series, series, closed)


def angle_minus_sine_over_angle_cubed(theta: Array, eps: float | Array = 0.0) -> Array:
    r"""Evaluate the cubic forward-Jacobian coefficient stably.

    The coefficient is

    .. math::

        \operatorname{tanc}(\theta)
        = \frac{\theta - \sin\theta}{\theta^3},

    with Taylor polynomial

    .. math::

        \frac{1}{3!} - \frac{\theta^2}{5!}
        + \frac{\theta^4}{7!} - \frac{\theta^6}{9!}
        + \frac{\theta^8}{11!}.

    It is used as the quadratic-skew coefficient of the ``SE(3)`` forward left
    Jacobian.

    Args:
        theta: Scalar rotation angle.
        eps: User-requested minimum series cutoff. The dtype-aware forward
            cutoff remains a lower bound.

    Returns:
        Scalar array with the continuous value ``1 / 6`` at zero in default
        mode.

    Notes:
        Strict-singularity mode returns the raw quotient and intentionally
        exposes the removable singularity at zero.
    """
    theta = jnp.asarray(theta)
    if strict_singularities_enabled():
        return (theta - jnp.sin(theta)) / theta**3

    theta_sq = theta**2
    series = horner(theta_sq, series_data.FORWARD[2][:5])
    use_series, theta_safe = _forward_series_cutoff(theta, eps)
    closed = (theta_safe - jnp.sin(theta_safe)) / theta_safe**3
    return jnp.where(use_series, series, closed)


def half_angle_cotangent(theta: Array) -> Array:
    r"""Evaluate the inverse-Jacobian half-angle coefficient stably.

    The analytic coefficient

    .. math::

        h(\theta) = \frac{\theta}{2}\cot\!\left(\frac{\theta}{2}\right)

    is evaluated near zero as

    .. math::

        1 - \frac{\theta^2}{12} - \frac{\theta^4}{720}
        - \frac{\theta^6}{30240}.

    Args:
        theta: Scalar rotation angle.

    Returns:
        Scalar array with the continuous value one at zero in default mode.

    Notes:
        The inverse cutoff ``u**(1/8)`` differs intentionally from the forward
        cutoff because the cancellation and retained series orders differ.
        Strict-singularity mode evaluates the raw half-angle quotient.
    """
    theta = jnp.asarray(theta)
    half_theta = 0.5 * theta

    if strict_singularities_enabled():
        return half_theta / jnp.tan(half_theta)

    theta_sq = theta**2
    series = 1.0 - theta_sq / 12.0 - theta_sq**2 / 720.0 - theta_sq**3 / 30240.0
    threshold = inverse_left_jacobian_series_threshold(theta.dtype)
    use_series = jnp.abs(theta) <= threshold

    theta_safe = jnp.where(use_series, jnp.ones_like(theta), theta)
    half_theta_safe = 0.5 * theta_safe
    closed = half_theta_safe / jnp.tan(half_theta_safe)
    return jnp.where(use_series, series, closed)


def inverse_left_jacobian_quadratic_coefficient(theta: Array) -> Array:
    r"""Evaluate the quadratic coefficient of the inverse ``SE(3)`` Jacobian.

    For ``Omega = skew(omega)`` and ``theta = norm(omega)``, the inverse left
    Jacobian is

    .. math::

        J_l^{-1}(\omega) = I - \frac{1}{2}\Omega + q(\theta)\Omega^2,

    where

    .. math::

        q(\theta) =
        \frac{1 - (\theta/2)\cot(\theta/2)}{\theta^2}.

    The small-angle branch uses

    .. math::

        \frac{1}{12} + \frac{\theta^2}{720}
        + \frac{\theta^4}{30240} + \frac{\theta^6}{1209600}.

    Args:
        theta: Scalar rotation magnitude.

    Returns:
        Scalar array with the continuous value ``1 / 12`` at zero in default
        mode.

    Notes:
        The closed form contains both a cotangent quotient and an outer
        subtraction/division, so its input is sanitized before selection.
        Strict-singularity mode restores the complete raw expression.
    """
    theta = jnp.asarray(theta)
    theta_sq = theta**2
    half_theta = 0.5 * theta

    if strict_singularities_enabled():
        return (1.0 - half_theta / jnp.tan(half_theta)) / theta_sq

    series = (
        1.0 / 12.0 + theta_sq / 720.0 + theta_sq**2 / 30240.0 + theta_sq**3 / 1209600.0
    )
    threshold = inverse_left_jacobian_series_threshold(theta.dtype)
    use_series = jnp.abs(theta) <= threshold

    theta_safe = jnp.where(use_series, jnp.ones_like(theta), theta)
    half_theta_safe = 0.5 * theta_safe
    closed = (1.0 - half_theta_safe / jnp.tan(half_theta_safe)) / theta_safe**2
    return jnp.where(use_series, series, closed)
