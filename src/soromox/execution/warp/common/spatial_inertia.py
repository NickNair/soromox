"""Diagonal and full spatial inertia actions shared by SE(3) Warp kernels."""

import warp as wp

from soromox.execution.warp.common.storage import _matrix_value, _vector_value

wp.set_module_options({"enable_backward": False})

SPATIAL_DIM = 6


@wp.func
def _mass_vector_action(
    masses: wp.array2d[wp.float64],
    item: int,
    row: int,
    first: wp.array2d[wp.float64],
    second: wp.array2d[wp.float64],
    use_first: bool,
    base_row: int,
) -> wp.float64:
    """Apply diagonal or row-major full spatial inertia to a stored vector.

    Args:
        masses: Weighted inertia rows, shaped ``(items, 6)`` for diagonal
            inertia or ``(items, 36)`` for full matrices in row-major order.
        item: Inertia row for the current quadrature or link-tip contribution.
        row: Spatial component of the resulting vector, in angular-first order.
        first: First flattened spatial-vector buffer.
        second: Second flattened spatial-vector buffer.
        use_first: Whether to read from the first buffer.
        base_row: First flattened row of the stored six-component vector.

    Returns:
        The selected component of the weighted inertia-vector product.
    """
    if masses.shape[1] == SPATIAL_DIM:
        return masses[item, row] * _vector_value(
            first, second, use_first, base_row, row
        )
    value = wp.float64(0.0)
    for column in range(SPATIAL_DIM):
        value += masses[item, row * SPATIAL_DIM + column] * _vector_value(
            first, second, use_first, base_row, column
        )
    return value


@wp.func
def _mass_jacobian_action(
    masses: wp.array2d[wp.float64],
    item: int,
    row: int,
    first: wp.array2d[wp.float64],
    second: wp.array2d[wp.float64],
    use_first: bool,
    base_row: int,
    column: int,
) -> wp.float64:
    """Apply diagonal or full spatial inertia to one Jacobian column.

    Args:
        masses: Weighted inertia rows, shaped ``(items, 6)`` for diagonal
            inertia or ``(items, 36)`` for full matrices in row-major order.
        item: Inertia row for the current quadrature or link-tip contribution.
        row: Spatial row of the product, in angular-first order.
        first: First Jacobian buffer, with spatial blocks stacked by row.
        second: Second Jacobian buffer, with spatial blocks stacked by row.
        use_first: Whether to read from the first buffer.
        base_row: First row of the stored six-row Jacobian block.
        column: Generalized-velocity column of the Jacobian.

    Returns:
        The selected entry of the weighted inertia-Jacobian product.
    """
    if masses.shape[1] == SPATIAL_DIM:
        return masses[item, row] * _matrix_value(
            first, second, use_first, base_row, row, column
        )
    value = wp.float64(0.0)
    for k in range(SPATIAL_DIM):
        value += masses[item, row * SPATIAL_DIM + k] * _matrix_value(
            first, second, use_first, base_row, k, column
        )
    return value


@wp.func
def _diagonal_mass_vector_action(
    masses: wp.array2d[wp.float64],
    item: int,
    row: int,
    first: wp.array2d[wp.float64],
    second: wp.array2d[wp.float64],
    use_first: bool,
    base_row: int,
) -> wp.float64:
    """Apply a six-column diagonal inertia to one stored vector component.

    Args:
        masses: FP64 weighted diagonal inertias with shape ``(items, 6)``,
            in angular-first order. Full 36-column matrices are not supported.
        item: Inertia row for the current quadrature or link-tip contribution.
        row: Spatial component of the result, from zero through five.
        first: First FP64 vector buffer with shape ``(state_rows, 1)``.
        second: Second vector buffer with the same shape as ``first``.
        use_first: Whether to read from ``first`` rather than ``second``.
        base_row: First row of the stored six-component spatial vector.

    Returns:
        Component ``row`` of the weighted inertia-vector product. All input
        buffers are read-only.
    """
    return masses[item, row] * _vector_value(first, second, use_first, base_row, row)


@wp.func
def _diagonal_mass_jacobian_action(
    masses: wp.array2d[wp.float64],
    item: int,
    row: int,
    first: wp.array2d[wp.float64],
    second: wp.array2d[wp.float64],
    use_first: bool,
    base_row: int,
    column: int,
) -> wp.float64:
    """Apply a six-column diagonal inertia to one stored Jacobian entry.

    Args:
        masses: FP64 weighted diagonal inertias with shape ``(items, 6)``,
            in angular-first order. Full 36-column matrices are not supported.
        item: Inertia row for the current quadrature or link-tip contribution.
        row: Spatial row of the result, from zero through five.
        first: First FP64 Jacobian buffer with shape ``(state_rows, num_dofs)``.
        second: Second Jacobian buffer with the same shape as ``first``.
        use_first: Whether to read from ``first`` rather than ``second``.
        base_row: First row of the stored six-row spatial Jacobian block.
        column: Generalized-velocity column of the Jacobian.

    Returns:
        Entry ``(row, column)`` of the weighted inertia-Jacobian product. All
        input buffers are read-only.
    """
    return masses[item, row] * _matrix_value(
        first, second, use_first, base_row, row, column
    )


def make_mass_action(diagonal: bool = False):
    """Specialize a spatial-inertia action for its packed storage layout.

    Args:
        diagonal: If True, specialize for six diagonal entries. Otherwise accept six
            diagonal or 36 row-major entries at runtime.

    Returns:
        result (wp.Function): Warp function mass_action(masses, item, value) returning a
            momentum/wrench six-vector. Its docstring defines the array and vector
            arguments.
    """

    @wp.func
    def mass_action(
        masses: wp.array2d[wp.float64], item: int, value: wp.spatial_vectord
    ) -> wp.spatial_vectord:
        """Apply a weighted spatial inertia to a motion vector.

        Args:
            masses: Packed inertias with 6 diagonal or 36 row-major entries per row.
            item: Index of the inertia to apply.
            value: Six-component motion vector in angular-then-linear order.

        Returns:
            Six-component momentum or wrench produced by the inertia action.
        """
        result = wp.spatial_vectord()
        for row in range(6):
            if wp.static(diagonal):
                result[row] = masses[item, row] * value[row]
            else:
                # Packed/native generic entry points also accept diagonal storage.
                if masses.shape[1] == 6:
                    result[row] = masses[item, row] * value[row]
                else:
                    for k in range(6):
                        result[row] += masses[item, row * 6 + k] * value[k]
        return result

    return mass_action


spatial_mass_action = make_mass_action()
