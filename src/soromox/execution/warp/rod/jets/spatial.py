"""SE(3) descriptors shared by the point and cell recurrences."""

import warp as wp

from ...derivative_method import DerivativeMethod, derivative_method_code
from ..strain import RodStrainData
from .common import J, physical_operand, seeded


@wp.struct
class SpatialRodJetData:
    """Geometry and physical inputs for spatial point and cell sweeps.

    Attributes:
        floating: Whether the state starts with a free spatial base.
        cells: Integration cells per GVS segment, zero for PCS.
        points: Mass samples per segment, including tip inertia when present.
        joint_basis: Joint motion columns in angular, linear order.
        joint_reference: Joint reference twists.
        joint_local_to_global: Local joint columns mapped to internal coordinates.
        link_local_to_global: Local link columns mapped to internal coordinates.
        link_basis_rows: Spatial component of each sparse basis column.
        link_basis_z1_values: Scaled basis at the first Magnus node.
        link_basis_z2_values: Scaled basis at the second Magnus node.
        link_reference_z1: Reference strain at the first Magnus node.
        link_reference_z2: Reference strain at the second Magnus node.
        link_constant_strain: Segments that use one constant strain sample.
        segment_lengths: Segment lengths in meters and their directions.
        cell_widths: Normalized increments between successive GVS nodes.
        point_fractions: PCS distances from each segment entrance divided by its length.
        weighted_masses: Weighted diagonal or full spatial inertias at mass samples.
        gravity: Root gravity in spatial coordinates.
        strain: Coefficients and coordinate maps for nonlinear strain fields.
        derivative_method: Warp method code for SE(3) joint and cell motion.
    """

    floating: bool
    cells: int
    points: int
    joint_basis: wp.array2d[wp.float64]
    joint_reference: wp.array2d[wp.float64]
    joint_local_to_global: wp.array2d[wp.int32]
    link_local_to_global: wp.array2d[wp.int32]
    link_basis_rows: wp.array2d[wp.int32]
    link_basis_z1_values: wp.array2d[J.scalar]
    link_basis_z2_values: wp.array2d[J.scalar]
    link_reference_z1: wp.array2d[wp.float64]
    link_reference_z2: wp.array2d[wp.float64]
    link_constant_strain: wp.array[wp.int32]
    segment_lengths: wp.array[J.scalar]
    cell_widths: wp.array[wp.float64]
    point_fractions: wp.array2d[wp.float64]
    weighted_masses: wp.array2d[J.scalar]
    gravity: wp.array[wp.float64]
    strain: RodStrainData
    derivative_method: int


def model_data(recorder, parameters, *, derivative_method=DerivativeMethod.AUTODIFF):
    """Bind immutable topology and the current physical arrays.

    Args:
        recorder: Spatial dynamics recorder that owns the topology.
        parameters: Optional prepared physical operands.
        derivative_method: Rule for spatial velocity and acceleration bias.

    Returns:
        Rod descriptor with directions on physical operands.
    """
    m = SpatialRodJetData()
    m.floating, m.points = recorder.floating, recorder.points
    m.cells = 0 if recorder.direct_points else recorder.cells
    m.derivative_method = derivative_method_code(derivative_method)
    m.gravity, m.strain = recorder.gravity, recorder.strain
    arrays = recorder.arrays
    for name in SpatialRodJetData.vars:
        if name in arrays:
            value = arrays[name]
            if name in (
                "link_basis_z1_values",
                "link_basis_z2_values",
                "segment_lengths",
                "weighted_masses",
            ):
                value = seeded(physical_operand(parameters, name, value))
            setattr(m, name, value)
    return m
