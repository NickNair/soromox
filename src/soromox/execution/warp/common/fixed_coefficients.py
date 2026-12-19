"""Warp maps with fixed coefficients stored once in read-only memory.

Native constexpr tables avoid copying coefficient matrices to every CUDA
thread's local memory. Forward and reverse evaluations use bounded workspace.
"""

import numpy as np
import warp as wp

from soromox.utils._spline import uniform_cubic_basis


def _coefficient_matrix(coefficients: np.ndarray) -> np.ndarray:
    """Copy and validate a constant matrix before inserting native literals.

    Args:
        coefficients: Candidate coefficient matrix.

    Returns:
        Finite, nonempty FP64 matrix owned by the caller.

    Raises:
        ValueError: If the input is not a finite, nonempty matrix.
    """
    result = np.array(coefficients, dtype=np.float64, copy=True)
    if result.ndim != 2 or 0 in result.shape or not np.isfinite(result).all():
        raise ValueError("Coefficients must be a finite, nonempty matrix")
    return result


def polynomial_function(coefficients: tuple[float, ...]) -> wp.Function:
    """Build a scalar Warp function that evaluates a polynomial by Horner's rule.

    Args:
        coefficients: Nonempty tuple of scalar coefficients in ascending degree order.

    Returns:
        A differentiable Warp function mapping one float64 value to another.

    Raises:
        ValueError: If the coefficient tuple is empty.
    """
    if not coefficients:
        raise ValueError("A polynomial requires at least one coefficient.")
    degree = len(coefficients) - 1
    vector = wp.types.vector(length=len(coefficients), dtype=wp.float64)
    # Convert on the host to avoid evaluating literal quotients in float32.
    row = wp.constant(vector(*coefficients))

    @wp.func
    def evaluate(x: wp.float64) -> wp.float64:
        """Evaluate the fixed polynomial.

        Args:
            x: Scalar argument.

        Returns:
            Polynomial value at ``x``.
        """
        value = row[degree]
        for i in range(degree):
            value = value * x + row[degree - i - 1]
        return value

    return evaluate


def linear_function(coefficients: np.ndarray) -> wp.Function:
    """Build a differentiable linear map with a fixed coefficient matrix.

    Args:
        coefficients: Finite matrix (inputs, outputs), held fixed during differentiation.

    Returns:
        FP64 Warp function computing the row-vector product x @ coefficients.
    """
    coefficients = _coefficient_matrix(coefficients)
    rows, columns = coefficients.shape
    Input = wp.types.vector(length=rows, dtype=wp.float64)
    Output = wp.types.vector(length=columns, dtype=wp.float64)
    literals = ",".join(format(float(x), ".17g") for x in coefficients.ravel())
    declaration = f"static constexpr double c[{rows * columns}] = {{{literals}}};"
    forward = (
        declaration
        + f"""
        wp::vec_t<{columns}, wp::float64> result(0.0);
        for (int i=0; i<{rows}; ++i)
            for (int j=0; j<{columns}; ++j)
                result[j]+=x[i]*c[i*{columns}+j];
        return result;
    """
    )
    backward = (
        declaration
        + f"""
        for (int i=0; i<{rows}; ++i)
            for (int j=0; j<{columns}; ++j)
                adj_x[i]+=adj_ret[j]*c[i*{columns}+j];
    """
    )

    @wp.func_native(forward, adj_snippet=backward)
    def linear(x: Input) -> Output:
        """Apply the fixed map without per-thread copies of its coefficients.

        Args:
            x: Input vector.

        Returns:
            The vector x @ coefficients.
        """
        ...

    return linear


def cubic_spline_function(coefficients: np.ndarray, knots: np.ndarray) -> wp.Function:
    """Build a local three-dimensional cubic spline with analytic derivatives.

    Args:
        coefficients: Finite tensor of shape (n,n,n,outputs).
        knots: Nondecreasing not-a-knot spline knots for a uniform grid on [-1,1].

    Returns:
        Differentiable Warp map from three coordinates to the output vector.

    Raises:
        ValueError: If coefficient or knot dimensions are inconsistent.
    """
    c = np.array(coefficients, dtype=np.float64, copy=True)
    k = np.array(knots, dtype=np.float64, copy=True)
    if c.ndim != 4 or len(set(c.shape[:3])) != 1 or c.shape[0] < 4 or c.shape[3] < 1:
        raise ValueError("Coefficients must have shape (n,n,n,outputs), with n >= 4")
    n, size = c.shape[0], c.shape[3]
    expected = np.r_[np.full(4, -1.0), np.linspace(-1.0, 1.0, n)[2:-2], np.full(4, 1.0)]
    if (
        not np.isfinite(c).all()
        or k.shape != expected.shape
        or not np.allclose(k, expected, rtol=0, atol=1e-14)
    ):
        raise ValueError(
            "Expected finite coefficients and uniform not-a-knot knots on [-1,1]"
        )
    Vector = wp.types.vector(length=size, dtype=wp.float64)
    literals = ",".join(format(float(x), ".17g") for x in c.ravel())
    declaration = f"static constexpr double c[{c.size}]={{{literals}}};"
    starts, polynomial = uniform_cubic_basis(n)
    polynomial_literals = ",".join(format(float(x), ".17g") for x in polynomial.ravel())
    start_literals = ",".join(str(int(x)) for x in starts)
    declaration += f"static constexpr double basis[{polynomial.size}]={{{polynomial_literals}}}; static constexpr int offsets[{n - 1}]={{{start_literals}}};"
    basis = f"""
        int starts[3];
        double weights[3][4], derivatives[3][4];
        for (int axis=0; axis<3; ++axis) {{
            double coordinate=(z[axis]+1.0)*{(n - 1) / 2:.17g};
            int cell=static_cast<int>(floor(coordinate));
            cell=cell<0?0:(cell>{n - 2}?{n - 2}:cell);
            double t=coordinate-cell;
            starts[axis]=offsets[cell];
            for (int r=0; r<4; ++r) {{
                const int b=cell*16+r;
                weights[axis][r]=((basis[b+12]*t+basis[b+8])*t+basis[b+4])*t+basis[b];
                derivatives[axis][r]=((3.0*basis[b+12]*t+2.0*basis[b+8])*t+basis[b+4])*{(n - 1) / 2:.17g};
            }}
        }}
    """
    loops = f"""
        for (int i=0; i<4; ++i)
            for (int j=0; j<4; ++j)
                for (int k=0; k<4; ++k) {{
                    const int index=(((starts[0]+i)*{n}+starts[1]+j)*{n}+starts[2]+k)*{size};
    """
    forward = (
        declaration
        + basis
        + f"wp::vec_t<{size}, wp::float64> result(0.0);"
        + loops
        + f"""
                    double w=weights[0][i]*weights[1][j]*weights[2][k];
                    for (int output=0; output<{size}; ++output)
                        result[output]+=w*c[index+output];
                }}
        return result;
    """
    )
    backward = (
        declaration
        + basis
        + loops
        + f"""
                    double pullback=0.0;
                    for (int output=0; output<{size}; ++output)
                        pullback+=adj_ret[output]*c[index+output];
                    adj_z[0]+=pullback*derivatives[0][i]*weights[1][j]*weights[2][k];
                    adj_z[1]+=pullback*weights[0][i]*derivatives[1][j]*weights[2][k];
                    adj_z[2]+=pullback*weights[0][i]*weights[1][j]*derivatives[2][k];
                }}
    """
    )

    @wp.func_native(forward, adj_snippet=backward)
    def spline(z: wp.vec3d) -> Vector:
        """Evaluate the local spline from read-only coefficients.

        Args:
            z: Three coordinates within [-1,1].

        Returns:
            Interpolated output vector.
        """
        ...

    return spline
