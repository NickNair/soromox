"""Prepare planar and shared spatial recorders for PCS models."""

import warp as wp

from ..recording.dynamics import RecordedDynamics
from ..recording.kinematics import RecordedKinematics
from .operands import (
    point_fractions,
    recorded_dynamics_operands,
    recorded_kinematics_operands,
)
from .planar_recording import PlanarPointRecording

__all__ = ["PlanarPointRecording", "dynamics", "kinematics"]


def dynamics(model, device, *, point_operands=None) -> RecordedDynamics:
    """Prepare a spatial dynamics recorder for one rod.

    Args:
        model: Fixed or floating PlanarPCS or PCS model.
        device: Warp device or device alias for the recording.
        point_operands: Shared spatial PCS masses and gravity when available.

    Returns:
        A recorder with the model's spatial operands and strain data.
    """
    device = wp.get_device(device)
    operands = recorded_dynamics_operands(model, device)
    return RecordedDynamics(
        operands,
        device=device,
        point_operands=point_operands,
        point_fractions=point_fractions(model),
    )


def kinematics(model, material_points, dynamics) -> RecordedKinematics:
    """Bind material samples to a prepared dynamics recorder.

    Args:
        model: PlanarPCS or PCS model used to prepare the dynamics.
        material_points: Reference distances from the base in meters.
        dynamics: Recorder providing the device, strain data and node layout.

    Returns:
        A sampler using the same spatial grid as the dynamics recording.
    """
    operands = recorded_kinematics_operands(model)
    return RecordedKinematics(operands, material_points, dynamics)
