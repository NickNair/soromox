# ruff: noqa: SIM109, UP018
"""Scalar basis functions of the normalized segment coordinate."""

import warp as wp

BASIS_FAMILY_MONOMIAL = wp.constant(0)
BASIS_FAMILY_LEGENDRE = wp.constant(1)
BASIS_FAMILY_CHEBYSHEV = wp.constant(2)
BASIS_FAMILY_FOURIER = wp.constant(3)
BASIS_FAMILY_GAUSSIAN = wp.constant(4)
BASIS_FAMILY_IMQ = wp.constant(5)


@wp.func
def _basis_slot_value(
    basis_family: int, s_normalized: wp.float64, order: int, slot: int
) -> wp.float64:
    """Evaluate one scalar basis slot at a normalized coordinate.

    Args:
        basis_family: Integer basis-family identifier.
        s_normalized: Normalized segment coordinate.
        order: Configured basis order.
        slot: Basis slot within one spatial row.

    Returns:
        Scalar basis value for polynomial, orthogonal, Fourier, Gaussian, or
        inverse-multiquadric families.
    """

    value = wp.float64(0.0)
    if basis_family == BASIS_FAMILY_MONOMIAL:
        value = wp.pow(s_normalized, wp.float64(slot))
    elif (
        basis_family == BASIS_FAMILY_LEGENDRE or basis_family == BASIS_FAMILY_CHEBYSHEV
    ):
        z = wp.float64(2.0) * s_normalized - wp.float64(1.0)
        previous = wp.float64(1.0)
        current = z
        if slot == 0:
            value = previous
        elif slot == 1:
            value = current
        else:
            n = int(1)
            while n < slot:
                next_value = wp.float64(0.0)
                if basis_family == BASIS_FAMILY_LEGENDRE:
                    nf = wp.float64(n)
                    next_value = (
                        (wp.float64(2.0) * nf + wp.float64(1.0)) * z * current
                        - nf * previous
                    ) / (nf + wp.float64(1.0))
                else:
                    next_value = wp.float64(2.0) * z * current - previous
                previous = current
                current = next_value
                n += 1
            value = current
    elif basis_family == BASIS_FAMILY_FOURIER:
        if slot == 0:
            value = wp.float64(1.0)
        else:
            mode = (slot + 1) // 2
            angle = (
                wp.float64(2.0) * wp.float64(wp.pi) * wp.float64(mode) * s_normalized
            )
            if slot % 2 == 1:
                value = wp.cos(angle)
            else:
                value = wp.sin(angle)
    elif basis_family == BASIS_FAMILY_GAUSSIAN or basis_family == BASIS_FAMILY_IMQ:
        order_safe = wp.max(order, 1)
        center = wp.float64(slot) / wp.float64(order_safe)
        delta = s_normalized - center
        if order == 0:
            if slot == 0:
                value = wp.float64(1.0)
        elif basis_family == BASIS_FAMILY_GAUSSIAN:
            c = (
                wp.float64(2.0)
                * wp.sqrt(wp.log(wp.float64(2.0)))
                * wp.float64(order_safe)
            )
            value = wp.exp(-delta * delta * c * c)
        else:
            c = wp.float64(2.0) * wp.sqrt(wp.float64(3.0)) * wp.float64(order_safe)
            value = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + delta * delta * c * c)
    return value


@wp.func
def _basis_width(
    basis_family: int,
    active_params: wp.array2d[wp.float64],
    order_params: wp.array2d[wp.float64],
    segment: int,
    row: int,
) -> int:
    """Return the padded coordinate width of one strain row.

    Args:
        basis_family: Integer basis-family identifier.
        active_params: Per-segment row activation parameters.
        order_params: Per-segment row basis orders.
        segment: Selected segment index.
        row: Selected spatial strain row.

    Returns:
        Number of local basis columns occupied by the row.
    """

    active = int(active_params[segment, row])
    order = int(order_params[segment, row])
    if basis_family == BASIS_FAMILY_FOURIER:
        return active * (2 * order + 1)
    return active * (order + 1)


@wp.func
def _unscaled_column(
    basis_type_index: wp.array[wp.int32],
    active_params: wp.array2d[wp.float64],
    order_params: wp.array2d[wp.float64],
    basis_rows: wp.array2d[wp.int32],
    segment: int,
    column: int,
    s_normalized: wp.float64,
) -> wp.float64:
    """Resolve the basis slot before applying any physical length scale.

    Args:
        basis_type_index: Basis family for each segment.
        active_params: Active strain components per segment.
        order_params: Basis orders for each strain component.
        basis_rows: Spatial component occupied by each local column.
        segment: Selected segment index.
        column: Padded local basis column.
        s_normalized: Normalized segment coordinate.

    Returns:
        Unscaled basis value or zero for a padding column.
    """
    row = basis_rows[segment, column]
    if row < 0:
        return wp.float64(0.0)
    basis_family = basis_type_index[segment]
    offset = int(0)
    previous_row = int(0)
    while previous_row < row:
        offset += _basis_width(
            basis_family, active_params, order_params, segment, previous_row
        )
        previous_row += 1
    slot = column - offset
    value = _basis_slot_value(
        basis_family, s_normalized, int(order_params[segment, row]), slot
    )
    return value
