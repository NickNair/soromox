"""Batched physical-domain checks with one device-to-host status transfer."""

import numpy as np
import warp as wp

from ..common._parameter_validation import ParameterBindings, scalar_status
from ._parameter_kernels import _DesignData, _section_values_at


@wp.kernel(enable_backward=False)
def _validate(
    data: wp.array[_DesignData],
    work: wp.array[wp.vec2i],
    status: wp.array[int],
):
    """Check every leaf value and section endpoint for one segment per thread.

    Args:
        data: Physical leaves and immutable profile/law metadata per unique object.
        work: Parameter-object and segment indices, without padded segments.
        status: Disjoint per-segment failure masks overwritten by this launch.

    Returns:
        None. Writes finite/sign, section-domain and Poisson-ratio failures.
    """
    i = wp.tid()
    item = work[i]
    d, s = data[item[0]], item[1]
    result = scalar_status(d.length[s], 0, False)
    result = result | scalar_status(d.density[s], 1, False)
    result = result | scalar_status(d.young_modulus[s], 3, False)
    result = result | scalar_status(d.shear_modulus[s], 4, False)
    result = result | scalar_status(d.material_damping[s], 5, True)
    for j in range(d.cross_section_coefficients.shape[1]):
        if not wp.isfinite(d.cross_section_coefficients[s, j]):
            result = result | (1 << 2)
    for q in range(d.sectional_inertia.shape[1]):
        for a in range(d.tip_inertia.shape[1]):
            for b in range(d.tip_inertia.shape[1]):
                if not wp.isfinite(d.sectional_inertia[s, q, a, b]):
                    result = result | (1 << 6)
    for a in range(d.tip_inertia.shape[1]):
        for b in range(d.tip_inertia.shape[1]):
            if not wp.isfinite(d.tip_inertia[s, a, b]):
                result = result | (1 << 7)
    # Constant and linear profiles attain their extrema at the endpoints.
    for endpoint in range(2):
        for dim in range(4):
            if d.profile_starts[s, dim] >= 0:
                coefficient = d.profile_starts[s, dim] + wp.min(
                    endpoint, d.profile_counts[s, dim] - 1
                )
                value = d.cross_section_coefficients[s, coefficient]
                if value <= wp.float64(0.0):
                    result = result | (1 << 16)
        if d.hollow[s] == 2:
            for dim in range(2):
                outer_index = d.profile_starts[s, dim] + wp.min(
                    endpoint, d.profile_counts[s, dim] - 1
                )
                inner_index = d.profile_starts[s, dim + 2] + wp.min(
                    endpoint, d.profile_counts[s, dim + 2] - 1
                )
                if (
                    d.cross_section_coefficients[s, inner_index]
                    >= d.cross_section_coefficients[s, outer_index]
                ):
                    result = result | (1 << 19)
        elif d.hollow[s] != 0:
            wall_index = d.profile_starts[s, 2] + wp.min(
                endpoint, d.profile_counts[s, 2] - 1
            )
            wall = d.cross_section_coefficients[s, wall_index]
            factor = wp.float64(2.0)
            if d.geometry[s] != 1:
                factor = wp.float64(1.0)
            for dim in range(2):
                if d.profile_starts[s, dim] >= 0:
                    outer_index = d.profile_starts[s, dim] + wp.min(
                        endpoint, d.profile_counts[s, dim] - 1
                    )
                    outer = d.cross_section_coefficients[s, outer_index]
                    if outer <= factor * wall:
                        result = result | (1 << 17)
    if (
        d.shear_law[s] != 0
        and d.geometry[s] != 1
        and d.shear_modulus[s] > wp.float64(0.0)
    ):
        nu = d.young_modulus[s] / (wp.float64(2.0) * d.shear_modulus[s]) - wp.float64(
            1.0
        )
        if not (nu > wp.float64(-1.0) and nu <= wp.float64(0.5)):
            result = result | (1 << 18)
    # Elliptical shear and torsion can become nonpositive even for valid axes.
    if result == 0 and d.geometry[s] == 2:
        for point in range(d.normalized_points.shape[1] + 2):
            x = wp.float64(0.0)
            if point == 1:
                x = wp.float64(1.0)
            elif point >= 2:
                x = d.normalized_points[s, point - 2]
            mass, young, shear, damping = _section_values_at(d, s, x)
            for axis in range(3):
                value = shear[0]
                if axis > 0:
                    value = shear[axis + 3]
                if not wp.isfinite(value) or value <= wp.float64(0.0):
                    result = result | (1 << 20)
    status[i] = result


class RodParameterValidation:
    """Reuse descriptors while checking current physical values on their device."""

    def __init__(self, parameters):
        """Cache immutable segment work and physical-input descriptors.

        Args:
            parameters: Nonempty sequence of unique parameter objects on one device.

        Returns:
            None. Allocates status storage without reading physical values.
        """
        self.parameters = tuple(parameters)
        self.device = self.parameters[0].device
        self.designs = []
        self.bindings = ParameterBindings(
            self.parameters,
            self.parameters[0].parameter_names,
            [p._shapes for p in self.parameters],
            self.device,
        )
        work = []
        for i, p in enumerate(self.parameters):
            design = _DesignData()
            for name in (
                *p.parameter_names,
                "profile_starts",
                "profile_counts",
                "geometry",
                "hollow",
                "shear_law",
                "torsion_law",
                "normalized_points",
            ):
                setattr(design, name, getattr(p, name))
            self.designs.append(design)
            work.extend((i, s) for s in range(p.segments))
        self.work = wp.array(work, dtype=wp.vec2i, device=self.device)
        self.status = wp.empty(len(work), dtype=wp.int32, device=self.device)
        self.descriptors = wp.array(self.designs, dtype=_DesignData, device=self.device)

    def validate(self):
        """Check contracts and all current physical values with one status readback.

        Returns:
            None. Leaves inputs unchanged and refreshes descriptors for replaced arrays.

        Raises:
            ValueError: If a leaf changes its contract or violates a physical domain.
        """
        self.bindings.update(self.designs, self.descriptors)
        wp.launch(
            _validate,
            self.work.size,
            [self.descriptors, self.work, self.status],
            device=self.device,
        )
        failures = int(np.bitwise_or.reduce(self.status.numpy(), initial=0))
        for index, name in enumerate(self.parameters[0].parameter_names):
            if failures & (1 << index):
                raise ValueError(f"{name} must be finite")
            if failures & (1 << (index + 8)):
                domain = "nonnegative" if name == "material_damping" else "positive"
                raise ValueError(f"{name} must be {domain}")
        if failures & (1 << 16):
            raise ValueError("Section dimensions and wall thickness must be positive")
        if failures & (1 << 17):
            raise ValueError("Wall thickness must leave a positive cavity")
        if failures & (1 << 18):
            raise ValueError("Cowper shear requires -1 < Poisson ratio <= 0.5")
        if failures & (1 << 19):
            raise ValueError(
                "Inner semiaxes must lie strictly inside the outer boundary"
            )
        if failures & (1 << 20):
            raise ValueError(
                "Elliptical shear areas and torsion must be finite and positive"
            )
