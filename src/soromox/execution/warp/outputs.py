"""Result types that can be imported without loading Warp or its kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import warp as wp

    from .evaluator import _KinematicsHistory


@dataclass(frozen=True, slots=True)
class DynamicsTerms:
    """Generalized inertia, velocity bias and gravity, including base velocities.

    Attributes:
        inertia: Mass matrices shaped (E, Nv, Nv), or None when omitted.
        bias: Velocity bias forces shaped (E, Nv).
        gravity: Gravity terms shaped (E, Nv).
    """

    inertia: wp.array | None
    bias: wp.array
    gravity: wp.array
    _history: _KinematicsHistory | None = field(default=None, repr=False)
    _index: int = field(default=0, repr=False)


class Kinematics(NamedTuple):
    """Sample arrays in the world frame. Unrequested fields are None.

    Attributes:
        poses: Planar poses (E, S, 3) or spatial transforms (E, S, 4, 4).
        inertial_jacobians: Inertial Jacobians (E, S, 3 or 6, Nv).
    """

    poses: wp.array | None
    inertial_jacobians: wp.array | None


class MaterialOperators(NamedTuple):
    """Dynamics and passive operators or their material Jacobians.

    Each value has a leading world axis. Jacobians insert a column axis
    after it, with one block of S segments for each of density, Young's
    modulus, shear modulus and material damping, in that order.

    Attributes:
        inertia: Generalized inertia matrices, including base velocities.
        bias: Velocity bias forces.
        gravity: Signed gravity terms.
        stiffness: Constant internal stiffness, including authored joints.
        damping: Constant internal damping, including authored joints.
    """

    inertia: wp.array
    bias: wp.array
    gravity: wp.array
    stiffness: wp.array
    damping: wp.array
