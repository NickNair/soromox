"""Native packed indexing and cooperative solve numerical contracts."""

import os
from typing import Any

import numpy as np
import pytest
import warp as wp

from soromox.execution.warp.common.linear_solve import (
    CholeskySolveData,
    solve_cholesky_row,
)
from soromox.execution.warp.gvs.cell import (
    homogeneous_cell_terms_kernel,
    packed_cell_terms_kernel,
    packed_cooperative_cell_terms_kernel,
)
from soromox.execution.warp.rod.cells.spatial import SpatialCellTermsData


def device() -> Any:
    """Select the explicitly requested test device.

    Returns:
        CUDA device when SOROMOX_TEST_CUDA=1, otherwise CPU.
    """
    return wp.get_device(
        "cuda:0" if os.environ.get("SOROMOX_TEST_CUDA") == "1" else "cpu"
    )


def test_packed_cells() -> None:
    """Compare packed cells with independent homogeneous reference results.

    Returns:
        None. Checks both scalar and cooperative launches for each rod layout.
    """
    rng = np.random.default_rng(847)
    fields = (
        "q_link",
        "v_link",
        "basis_z1",
        "basis_z2",
        "basis_rows",
        "reference_z1",
        "reference_z2",
        "segment_lengths",
        "cell_widths",
        "num_cells",
        "link_constant_strain",
        "adjoint",
        "tangent_local",
        "link_velocity",
        "step_velocity",
        "tangent_velocity_dot",
    )
    descriptors = []
    references = []
    work = []
    for w, (segments, cells, width) in enumerate([(1, 3, 3), (2, 5, 7), (3, 4, 18)]):
        nc = segments * cells
        arrays = [
            rng.normal(0, 0.01, (segments, width)),
            rng.normal(0, 0.02, (segments, width)),
            rng.normal(0, 0.1, (nc, width)),
            rng.normal(0, 0.1, (nc, width)),
            np.broadcast_to(np.arange(width) % 6, (segments, width)).astype(np.int32),
            np.tile([0.0, 0, 0, 1, 0, 0], (nc, 1)),
            np.tile([0.0, 0, 0, 1, 0, 0], (nc, 1)),
            np.full(segments, 0.12),
            np.full(nc, 1 / cells),
            np.array([cells], np.int32),
            np.zeros(segments, np.int32),
            np.zeros((nc * 6, 6)),
            np.zeros((nc * 6, width)),
            np.zeros((nc * 6, 1)),
            np.zeros((nc * 6, 1)),
            np.zeros((nc * 6, 1)),
        ]
        arrays = [
            wp.array(
                a,
                dtype=wp.int32 if a.dtype == np.int32 else wp.float64,
                device=device(),
            )
            for a in arrays
        ]
        d = SpatialCellTermsData()
        for name, a in zip(fields, arrays, strict=True):
            setattr(d, name, a)
        wp.launch(homogeneous_cell_terms_kernel, dim=nc, inputs=[d], device=device())
        references.append([a.numpy().copy() for a in arrays[11:]])
        descriptors.append(d)
        work.extend((w, c, 0) for c in range(nc))
    ds = wp.array(descriptors, dtype=SpatialCellTermsData, device=device())
    work = wp.array(work, dtype=wp.vec3i, device=device())
    for kernel, dim in [
        (packed_cell_terms_kernel, work.size),
        (packed_cooperative_cell_terms_kernel, (work.size, 2)),
    ]:
        for d in descriptors:
            for name in fields[11:]:
                getattr(d, name).fill_(np.nan)
        wp.launch(kernel, dim=dim, inputs=[ds, work], block_dim=128, device=device())
        for d, expected in zip(descriptors, references, strict=True):
            for name, ref in zip(fields[11:], expected, strict=True):
                actual = getattr(d, name).numpy()
                if device().is_cuda and name == "tangent_velocity_dot":
                    # CUDA can round the contracted tangent derivative differently
                    # in the homogeneous and packed kernels. Keep exact zeros.
                    np.testing.assert_allclose(
                        actual,
                        ref,
                        rtol=32 * np.finfo(np.float64).eps,
                        atol=0,
                        equal_nan=False,
                    )
                else:
                    np.testing.assert_array_equal(actual, ref)


@wp.kernel(enable_backward=False)
def _solve_rows(factor: wp.array3d[wp.float64], rhs: wp.array2d[wp.float64]):
    row = wp.tid()
    directions = rhs.shape[0] // factor.shape[0]
    solve_cholesky_row(factor, row // directions, rhs, row)


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 6, 7, 8, 13, 48, 96])
def test_cholesky_rows(width, native_warp_device):
    """Check full blocks and partial blocks with multiple directions per state."""
    rng = np.random.default_rng(width)
    batch_size, directions = 3, 5
    a = rng.normal(size=(batch_size, width, width))
    matrix = a @ a.swapaxes(1, 2) + np.eye(width)
    factor = np.linalg.cholesky(matrix)
    # Only the lower triangle belongs to the factor.
    factor[:, *np.triu_indices(width, 1)] = np.nan
    rhs = rng.normal(size=(batch_size, directions, width))
    expected = np.linalg.solve(matrix, rhs.swapaxes(1, 2)).swapaxes(1, 2)
    device = native_warp_device
    result = wp.array(rhs.reshape(-1, width), device=device)
    wp.launch(
        _solve_rows,
        batch_size * directions,
        [wp.array(factor, device=device), result],
        device=device,
    )
    np.testing.assert_allclose(
        result.numpy().reshape(rhs.shape), expected, rtol=1e-12, atol=1e-13
    )


@pytest.mark.parametrize("width", [1, 8, 9, 31, 32, 33, 64, 65, 97])
def test_acceleration_solve(width, native_warp_device):
    """Check panel boundaries, partial direction groups and an isolated bad pivot.

    Args:
        width: Number of generalized velocities.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Compares both triangular solves and the factor with NumPy.
    """
    from types import SimpleNamespace

    from soromox.execution.warp.rod.forward_dynamics.solve import _AccelerationSolve

    # Three directions per state make groups of four span state boundaries.
    states, directions = 3, 3
    rng = np.random.default_rng(width)
    a = rng.normal(size=(states, width, width))
    matrix = a @ a.swapaxes(1, 2) + np.eye(width)
    force = rng.normal(size=(states, width))
    dforce = rng.normal(size=(states, directions, width))
    terms = SimpleNamespace(
        inertia=wp.array(matrix, device=native_warp_device),
        bias=wp.zeros(force.shape, dtype=wp.float64, device=native_warp_device),
        gravity=wp.zeros(force.shape, dtype=wp.float64, device=native_warp_device),
    )
    dynamics = SimpleNamespace(
        _q=force.shape,
        _direction_rows=lambda count: states * count,
        allocate_outputs=lambda: terms,
    )
    solve = _AccelerationSolve(dynamics, directions=directions)
    f = wp.array(force, device=native_warp_device)
    df = wp.array(dforce.reshape(-1, width), device=native_warp_device)
    dbias = wp.zeros_like(df)
    solve.prepare_tangent(dbias)
    solve.bind(f, f, f, None, None, df)
    solve.primal.launch()
    solve.tangent_solve.launch()

    expected = np.linalg.solve(matrix, force[..., None])[..., 0]
    tangent = np.linalg.solve(matrix, dforce.swapaxes(1, 2)).swapaxes(1, 2)
    np.testing.assert_allclose(
        np.tril(solve.factor.numpy()),
        np.linalg.cholesky(matrix),
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(solve.value.numpy(), expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        solve.tangent.numpy().reshape(dforce.shape), tangent, atol=1e-12, rtol=1e-12
    )

    # Replay with a singular last pivot in only the middle state.
    matrix[1, -1, :] = 0.0
    matrix[1, :, -1] = 0.0
    terms.inertia.assign(matrix)
    solve.primal.launch()
    solve.tangent_solve.launch()
    expected[1] = np.nan
    tangent[1] = np.nan
    np.testing.assert_allclose(solve.value.numpy(), expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        solve.tangent.numpy().reshape(dforce.shape), tangent, atol=1e-12, rtol=1e-12
    )


@pytest.mark.skipif(
    os.environ.get("SOROMOX_TEST_CUDA") != "1", reason="opt-in GPU factorization"
)
@pytest.mark.parametrize("n", [1, 8, 37, 65, 144, 288])
@pytest.mark.parametrize("column_factor", [False, True])
def test_cooperative_cholesky(n: int, column_factor: bool) -> None:
    """Check Cholesky accuracy with row-major and transposed factor storage.

    Args:
        n: Linear-system dimension.
        column_factor: Transpose the factor workspace when true.

    Returns:
        None. Asserts solution accuracy, residuals and unfloored pivots.
    """
    from soromox.execution.warp.common.linear_solve import (
        homogeneous_cooperative_cholesky_kernel,
    )

    rng = np.random.default_rng(n)
    a = rng.normal(size=(3, n, n))
    m = a @ np.swapaxes(a, 1, 2) + np.eye(n)[None] * 0.2
    b = rng.normal(size=(3, n))
    matrix = wp.array(m, dtype=wp.float64, device=device())
    rhs = wp.array(b, dtype=wp.float64, device=device())
    factor = wp.zeros_like(matrix)
    if column_factor:
        factor = factor.transpose((0, 2, 1))
    x, workspace = wp.zeros_like(rhs), wp.zeros_like(rhs)
    status = wp.zeros(3, dtype=wp.int32, device=device())
    data = CholeskySolveData()
    data.matrix = matrix
    data.rhs = rhs
    data.factor = factor
    data.workspace = workspace
    data.solution = x
    data.status = status
    wp.launch_tiled(
        homogeneous_cooperative_cholesky_kernel,
        dim=3,
        inputs=[
            data,
            wp.float64(1e-12),
        ],
        block_dim=32,
        device=device(),
    )
    np.testing.assert_allclose(
        x.numpy(), np.linalg.solve(m, b[..., None])[..., 0], rtol=2e-11, atol=2e-11
    )
    assert not status.numpy().any()
    np.testing.assert_allclose(
        m @ x.numpy()[..., None], b[..., None], rtol=3e-11, atol=3e-11
    )


@pytest.mark.skipif(
    os.environ.get("SOROMOX_TEST_CUDA") != "1", reason="opt-in packed GPU factorization"
)
def test_packed_cholesky_and_pivot_status() -> None:
    """Check different solve dimensions and report floored pivots.

    Returns:
        None. Asserts packed solve results and per-world pivot status.
    """
    from soromox.execution.warp.common.linear_solve import (
        CholeskySolveData,
        packed_cholesky_kernel,
    )

    descriptors = []
    for n, pivot in [(3, 0.2), (9, 0.4), (7, -0.1)]:
        d = CholeskySolveData()
        matrix = np.eye(n)[None] * 2.0
        matrix[0, -1, -1] = pivot
        d.matrix = wp.array(matrix, dtype=wp.float64, device=device())
        d.rhs = wp.ones((1, n), dtype=wp.float64, device=device())
        d.factor = wp.empty_like(d.matrix)
        d.workspace = wp.empty_like(d.rhs)
        d.solution = wp.empty_like(d.rhs)
        d.status = wp.zeros(1, dtype=wp.int32, device=device())
        descriptors.append(d)
    ds = wp.array(descriptors, dtype=CholeskySolveData, device=device())
    work = wp.array([(i, 0, 0) for i in range(3)], dtype=wp.vec3i, device=device())
    wp.launch_tiled(
        packed_cholesky_kernel,
        dim=3,
        inputs=[ds, work, wp.float64(1e-12)],
        block_dim=32,
        device=device(),
    )
    for i, d in enumerate(descriptors):
        assert d.status.numpy()[0] == int(i == 2)
        if i < 2:
            np.testing.assert_allclose(
                d.solution.numpy(), 1 / np.diag(d.matrix.numpy()[0])[None], rtol=3e-15
            )
        else:
            np.testing.assert_allclose(d.solution.numpy()[0, -1], 1e12, rtol=3e-15)
