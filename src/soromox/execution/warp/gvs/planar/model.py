"""Restrict an authored GVS rod to translation in XY and rotation around Z."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..operands import GVSOperandSource


@dataclass(frozen=True, eq=False)
class PlanarGVS:
    """An XY view of a GVS model with a fixed affine strain basis.

    Pass this view to WarpEvaluator. The source model owns the segment
    specifications, physical properties and quadrature. Its active link and
    joint twists must lie in the XY plane. A floating base adds (yaw, x, y)
    to both configuration and velocity. Forces are conjugate to those rates.

    Attributes:
        spatial: Original GVS model, also used for spatial reference queries.
    """

    spatial: GVSOperandSource
    is_planar = True
    _uses_fixed_strain_basis = True

    def __post_init__(self):
        if not self.spatial._uses_fixed_strain_basis:
            raise NotImplementedError("Planar GVS requires a fixed strain basis")
        if not np.allclose(
            np.asarray(self.spatial.g0)[2], [0, 0, 1, 0], atol=1e-12, rtol=0
        ):
            raise ValueError("Planar GVS requires a base pose in the XY plane")
        model = self.spatial
        rows = np.asarray(model.link_basis_rows)
        active = np.asarray(model.link_local_to_global) >= 0
        if np.any(active & ((rows < 2) | (rows > 4))):
            raise ValueError("Planar GVS link basis leaves the XY plane")
        for name, values in (
            ("joint_basis", np.asarray(model.B_joint).swapaxes(-2, -1)),
            ("joint_reference", model.xi_ref_joint),
            ("link_reference_z1", model.xi_ref_Z1),
            ("link_reference_z2", model.xi_ref_Z2),
        ):
            if not np.allclose(np.asarray(values)[..., [0, 1, 5]], 0.0, atol=1e-12):
                raise ValueError(f"Planar GVS {name} leaves the XY plane")

    @property
    def floating_base(self):
        """Whether the base moves in the XY plane."""
        return self.spatial.floating_base

    @property
    def num_coordinates(self):
        """Configuration width including the planar base."""
        return self.num_velocities

    @property
    def num_velocities(self):
        """Velocity width including the planar base."""
        return self.num_internal_dofs + 3 * int(self.floating_base)

    @property
    def num_internal_dofs(self):
        """Number of joint and link coordinates."""
        return self.spatial.num_internal_dofs

    @property
    def num_segments(self):
        """Number of joint and link pairs."""
        return self.spatial.num_segments

    @property
    def segment_lengths(self):
        """Physical link lengths in metres."""
        return self.spatial.segment_lengths

    @property
    def length(self):
        """Reference length of the complete rod in metres."""
        return self.segment_lengths.sum()
