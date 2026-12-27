"""Prepare shared spatial recorders for GVS models."""

import warp as wp

from ..recording.dynamics import RecordedDynamics
from ..recording.kinematics import RecordedKinematics
from ..rod.cells.grid import SpatialCellData
from .operands import recorded_dynamics_operands, recorded_kinematics_operands
from .strain_parameterization import native_strain_data


def dynamics(model, device) -> RecordedDynamics:
    """Prepare a spatial dynamics recorder for one rod.

    Args:
        model: Fixed or floating GVS model.
        device: Warp device or device alias for the recording.

    Returns:
        A recorder with the model's spatial operands and strain data.
    """
    device = wp.get_device(device)
    operands = recorded_dynamics_operands(model, device)
    return from_cells(SpatialCellData(operands, device))


def from_cells(cells: SpatialCellData) -> RecordedDynamics:
    """Bind recording workspaces to the spatial constants used by the sampler.

    Args:
        cells: Prepared spatial arrays of the original GVS model.

    Returns:
        A recorder sharing those arrays and owning its recording workspace.
    """
    strain = native_strain_data(
        cells.operands.strain_parameterization, device=cells.device, requires_grad=True
    )
    return RecordedDynamics(cells, device=cells.device, strain=strain)


def kinematics(model, material_points, dynamics) -> RecordedKinematics:
    """Bind material samples to a prepared dynamics recorder.

    Args:
        model: GVS model used to prepare the dynamics.
        material_points: Reference distances from the base in meters.
        dynamics: Recorder providing the device, strain data and node layout.

    Returns:
        A sampler using the same spatial grid as the dynamics recording.
    """
    operands = recorded_kinematics_operands(model)
    return RecordedKinematics(operands, material_points, dynamics)
