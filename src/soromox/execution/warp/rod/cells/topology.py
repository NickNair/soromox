"""Host preparation of joint and cell traversals shared by dynamics and JVPs."""

import numpy as np


def coordinate_maps(operands, *, planar):
    """Check the internal column maps before either geometry applies base offsets.

    Args:
        operands: Planar or spatial segment data.
        planar: Whether the floating base contributes three velocities.

    Returns:
        Padded joint and link indices with one writer per internal coordinate.
    """
    segments, width = operands.num_segments, operands.max_dof
    internal = operands.num_internal_dofs
    if min(segments, operands.num_cells) < 1 or min(width, internal) < 0:
        raise ValueError("Invalid segment, cell or coordinate count")
    base = (3 if planar else 6) if operands.floating else 0
    if operands.num_velocities != internal + base:
        raise ValueError(
            "Velocity count does not match the base and internal coordinates"
        )
    joints = np.asarray(operands.joint_local_to_global)
    links = np.asarray(operands.link_local_to_global)
    for mapping in (joints, links):
        if mapping.shape != (segments, width) or mapping.dtype.kind not in "iu":
            raise ValueError(
                "Expected integer joint and link maps of shape (segments, max_dof)"
            )
    indices = np.stack((joints, links), axis=1)
    if (indices < -1).any() or not np.array_equal(
        np.sort(indices[indices >= 0]), np.arange(internal)
    ):
        raise ValueError(
            "Joint and link maps must cover each internal coordinate exactly once"
        )
    return joints, links


def active_nodes(operands, mass_points, *, include_tail=False):
    """Map each active joint or cell to its workspace and inertia rows.

    Args:
        operands: Planar or spatial cell data with internal joint indices.
        mass_points: Number of cell exits carrying inertia per segment.
        include_tail: Include massless terminal cells for material sampling.

    Returns:
        Ordered pairs of node and inertia indices. A negative inertia index
        denotes pure transport. Identity joints are omitted.
    """
    segments, cells = operands.num_segments, operands.num_cells
    if not 0 <= mass_points <= cells:
        raise ValueError("Inertia rows must correspond to cell exits")
    joints = (np.asarray(operands.joint_local_to_global) >= 0).any(axis=1) | (
        np.asarray(operands.joint_reference).reshape(segments, -1) != 0
    ).any(axis=1)
    nodes = []
    for segment, active in enumerate(joints):
        joint = segment * (cells + 1)
        if active:
            nodes.append((joint, -1))
        terminal = segment == segments - 1 and not include_tail
        for cell in range(mass_points if terminal else cells):
            item = segment * mass_points + cell if cell < mass_points else -1
            nodes.append((joint + cell + 1, item))
    return nodes
