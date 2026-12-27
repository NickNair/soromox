"""Physical rod leaves, validation and prepared operand ownership."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np
import warp as wp

from soromox.execution.warp.common.buffers import _check_array, _require_forward_mode
from soromox.execution.warp.common.jets import J
from soromox.execution.warp.common.recorded import (
    RecordedArena,
    RecordedArray,
    RecordedGradientGroup,
    RecordedLayout,
    RecordedSchedule,
    recorded_descriptors,
    recorded_placeholder,
    recorded_view,
)
from soromox.execution.warp.gvs.planar import PlanarGVS
from soromox.execution.warp.pcs.operands import recorded_dynamics_operands

from ._parameter_kernels import (
    _KERNELS,
    _DesignData,
    _DesignJVPData,
    _geometry_jvp,
    _inertias_jvp,
    _material_sections_jvp,
    _passive_jvp,
    _PrimalField,
    _publish_primal_fields,
    _refresh_forward_inputs,
    _sections_jvp,
)
from ._parameter_validation import RodParameterValidation


@dataclass(frozen=True)
class PreparedRodParameters:
    """References to derived FP64 physical operands.

    evaluate() computes fresh derived values and shares constant bases.
    Preserve these arrays and inputs until backward completes. prepare_evaluation()
    returns a callable that reuses its output buffers. S is the segment
    count, Q the quadrature count, and N the number of internal coordinates.

    Attributes:
        segment_lengths: Physical lengths (S,) [m]. Recorded bundles alias the length input.
        link_basis_z1_values: Length-scaled sparse basis samples at first cell nodes.
        link_basis_z2_values: Length-scaled sparse basis samples at second cell nodes.
        weighted_masses: Diagonal or full sectional inertia with 3 or 9 entries
            per planar point and 6 or 36 per spatial point.
        stiffness: Projected elastic operator (N, N).
        damping: Projected viscous operator (N, N).
        link_basis: Dense quadrature strain bases in the model's canonical layout.
        physical_points: Arc-length positions (S, Q) [m].
        integration_weights: Physical quadrature weights (S, Q) [m].
        elastic_diag: Sectional stiffness diagonals at the quadrature points.
        viscous_diag: Sectional damping diagonals at the quadrature points.
        joint_stiffness: Joint stiffness in internal coordinates.
        joint_damping: Joint damping in internal coordinates.
    """

    segment_lengths: wp.array
    link_basis_z1_values: wp.array
    link_basis_z2_values: wp.array
    weighted_masses: wp.array
    stiffness: wp.array
    damping: wp.array
    link_basis: wp.array
    physical_points: wp.array
    integration_weights: wp.array
    elastic_diag: wp.array
    viscous_diag: wp.array
    joint_stiffness: wp.array
    joint_damping: wp.array

    @classmethod
    def _recorded(cls, parameter, outputs, owner):
        """Retain prepared storage and defer Python views until an operand is used.

        Args:
            parameter: Physical input object supplying length and fixed joint matrices.
            outputs: Compiled mapping from public operand names to view templates.
            owner: Fresh primal/adjoint workspace for this recording.

        Returns:
            Prepared bundle with lazy workspace views and ordinary native input aliases.
        """
        result = object.__new__(cls)
        object.__setattr__(result, "_binding", (outputs, owner, owner.grad))
        object.__setattr__(result, "segment_lengths", parameter.length)
        object.__setattr__(result, "joint_stiffness", parameter.joint_stiffness)
        object.__setattr__(result, "joint_damping", parameter.joint_damping)
        if not parameter._scale_basis:
            object.__setattr__(result, "link_basis_z1_values", parameter.raw_z1)
            object.__setattr__(result, "link_basis_z2_values", parameter.raw_z2)
            object.__setattr__(result, "link_basis", parameter.raw_basis)
        return result

    def __getattr__(self, name: str) -> wp.array:
        """Materialize and cache an accessed physical workspace operand.

        Args:
            name: Declared prepared operand name.

        Returns:
            Native Warp array sharing this recording's allocation.

        Raises:
            AttributeError: If the name is not a deferred workspace operand.
        """
        value = self.binding(name)
        if isinstance(value, RecordedArray):
            value = value.array()
        object.__setattr__(self, name, value)
        return value

    def binding(self, name: str) -> wp.array | RecordedArray:
        """Expose a prepared operand to a packed stage without unnecessary wrappers.

        Args:
            name: Canonical prepared operand name.

        Returns:
            Native Warp array if already exposed, otherwise a RecordedArray
            carrying the same data and adjoint pointers. Public attributes still return arrays.

        Raises:
            AttributeError: If name is not a prepared operand.
        """
        return self.bindings((name,))[0]

    def bindings(self, names: Sequence[str]) -> tuple[wp.array | RecordedArray, ...]:
        """Resolve several physical operands from the same recording.

        Args:
            names: Prepared operand names in the order required by a packed stage.

        Returns:
            Tuple of native arrays or buffer references. Accessed public arrays take
            precedence, preserving changes to their gradient buffers and `retain_grad` flags.

        Raises:
            AttributeError: If a name is not a prepared operand.
        """
        values = self.__dict__
        binding = values.get("_binding")
        if binding is None:
            for name in names:
                if name not in self.__dataclass_fields__:
                    raise AttributeError(name)
            return tuple(getattr(self, name) for name in names)
        cached = values.get("_references")
        if cached is None:
            cached = {}
            object.__setattr__(self, "_references", cached)
        outputs, owner, gradient = binding
        result = []
        for name in names:
            if name not in self.__dataclass_fields__:
                raise AttributeError(name)
            value = values.get(name)
            if value is None:
                value = cached.get(name)
                if value is None:
                    try:
                        offset, metadata = outputs[name]
                    except KeyError:
                        raise AttributeError(name) from None
                    value = RecordedArray(owner, gradient, offset, metadata)
                    cached[name] = value
            result.append(value)
        return tuple(result)

    def as_operands(self) -> dict[str, wp.array]:
        """Expose arrays by canonical operand names for persistent executors.

        Returns:
            result (dict[str, wp.array]): A new dictionary referencing this bundle's
                arrays. No device allocation or numerical work is performed.
        """
        return {field.name: getattr(self, field.name) for field in fields(self)}


class RodDesignParameters:
    """Physical rod parameters with native Warp gradients and reusable topology.

    PlanarPCS and PCS use circular sections of constant radius. GVS also
    supports linear profiles, hollow sections, rectangles and ellipses with
    the model's shear and torsion law.
    Profile dimensions are radius, rectangle height/width, or ellipse semi-axes,
    followed by wall thickness or the inner semiaxes of a hollow ellipse.
    Supply material constants explicitly because the projected matrices do not
    determine the original moduli. The joint matrices stay fixed. S is the
    segment count, Q the padded interior quadrature count and D the twist
    dimension of the physical data (3 for PlanarPCS, 6 for spatial rods
    and for the source rod of a PlanarGVS view).

    Attributes:
        model: Canonical rod model supplying fixed topology, basis, quadrature and
            profile layouts.
        device: Warp device owning all parameter arrays and derived operands.
        length: FP64 segment lengths (S,) [m].
        density: FP64 material densities (S,) [kg/m^3].
        cross_section_coefficients: FP64 profile coefficients (S, coefficients) [m].
            Each populated dimension has one constant value or two linear-profile
            endpoints; unused slots are zero padding.
        young_modulus: FP64 Young's moduli (S,) [Pa].
        shear_modulus: FP64 shear moduli (S,) [Pa].
        material_damping: FP64 Kelvin–Voigt viscosities (S,) [Pa s].
        has_full_inertia: Whether to store full inertia matrices and include tip entries.
        sectional_inertia: FP64 explicit sectional inertias (S, Q, D, D),
            differentiable in full layouts where the authored mask selects them.
        tip_inertia: FP64 attached tip inertias (S, D, D), differentiable in
            full layouts.
    """

    def __init__(
        self, model, *, young_modulus, shear_modulus, material_damping=0.0, device="cpu"
    ):
        """Create differentiable physical leaves and fixed preparation metadata.

        Supplied material constants replace the authored link constitutive response.
        Joint matrices stay fixed. Construct outside a Tape because model conversion
        and validation use host values.

        Args:
            model (PlanarPCS | PCS | PlanarGVS | GVS): Canonical rod model defining topology, profile layout, basis
                and quadrature.
            young_modulus (float | array_like): Young's modulus [Pa], positive scalar or one value per
                segment.
            shear_modulus (float | array_like): Shear modulus [Pa], positive scalar or one value per segment.
            material_damping (float | array_like): Kelvin–Voigt viscosity [Pa s], nonnegative scalar or one
                value per segment.
            device (str | wp.Device): Warp device or device alias for leaves and prepared operands.

        Returns:
            result (None): Copies physical leaves into gradient-enabled FP64 arrays and
                validates them.

        Raises:
            ValueError: If material values or physical geometry violate the
                preparation contract.
            NotImplementedError: If a section profile is neither constant nor linear.
        """
        self.model = model
        # Keep the public model identity for binding. Physical sections and
        # basis samples belong to the source rod, even for a planar view.
        if isinstance(model, PlanarGVS):
            model = model.spatial
        gvs = hasattr(model, "_supports_warp_strain")
        if not gvs and not hasattr(model, "active_strain_indices"):
            raise TypeError("Expected a planar or spatial PCS or GVS model")
        packed = model.params._pack(model.structure) if gvs else model.params
        self.device = wp.get_device(device)
        self.segments = int(model.num_segments)
        self.points = (
            int(model.max_num_integration_points) - 2
            if gvs
            else int(model.num_gauss_points)
        )
        self.cells = self.points + 1
        self.internal = int(model.num_internal_dofs)
        self.scale_rotations = bool(model.scale_rotational_basis_by_length)
        self.has_full_inertia = model.weighted_inertias.shape[-1] in (9, 36)

        def array(value, *, grad=False, integer=False):
            """Stage physical values or upload fixed model metadata.

            Args:
                value (array_like): Host-convertible model values.
                grad (bool): Stage a differentiable physical leaf for shared primal/adjoint storage.
                integer (bool): Whether to use INT32 metadata instead of FP64 values.

            Returns:
                Warp metadata array, or host physical values awaiting one packed upload.
            """
            if grad:
                return np.asarray(value, dtype=np.float64)
            return wp.array(
                np.asarray(value),
                dtype=wp.int32 if integer else wp.float64,
                device=self.device,
                requires_grad=grad,
            )

        self.length = array(packed.link.length, grad=True)
        self.density = array(packed.link.density, grad=True)
        self.cross_section_coefficients = array(
            packed.link.cross_section.coefficients, grad=True
        )
        for name, value in (
            ("young_modulus", young_modulus),
            ("shear_modulus", shear_modulus),
            ("material_damping", material_damping),
        ):
            setattr(
                self,
                name,
                array(np.broadcast_to(np.asarray(value), (self.segments,)), grad=True),
            )
        if gvs:
            self.normalized_points = array(model.integration_points[:, 1:-1])
            self.normalized_weights = array(model.integration_weights[:, 1:-1])
            self.raw_basis = array(model.B_Xs[:, 1:-1])
            rows = np.asarray(model.link_basis_rows)
            # Only fixed bases contribute to the constant material projection.
            # General fields project the prepared physical diagonals at run time.
            mapping = np.asarray(model.link_global_to_local).copy()
            for i, segment in enumerate(model.structure.segments):
                if segment.basis is None:
                    mapping[i] = -1
            self.mapping = array(mapping, integer=True)
            raw = []
            for values in (model.scaled_B_Z1_values, model.scaled_B_Z2_values):
                values = np.asarray(values).copy()
                if self.scale_rotations:
                    for s in range(self.segments):
                        for j, row in enumerate(rows[s]):
                            if 0 <= row < 3:
                                values[s, :, j] *= np.asarray(model.segment_lengths)[s]
                raw.append(array(values.reshape(self.segments * self.cells, -1)))
            self.raw_z1, self.raw_z2 = raw
            starts = np.full((self.segments, 4), -1, dtype=np.int32)
            counts = np.zeros_like(starts)
            geometries, hollows, shears, torsions = [], [], [], []
            for s, segment in enumerate(model.structure.segments):
                link = segment.link
                geometry = int(link.cross_section_geometry)
                geometries.append(geometry)
                explicit_inner = (
                    geometry == 2
                    and link.hollow
                    and len(link.cross_section_profile_types) == 4
                )
                hollows.append(2 if explicit_inner else int(link.hollow))
                shears.append(
                    int(
                        link.constitutive_law.transverse_shear.value == "effective_area"
                    )
                )
                torsions.append(
                    int(link.constitutive_law.torsion.value == "saint_venant")
                )
                offset = 0
                for dim, (kind, count) in enumerate(
                    zip(
                        link.cross_section_profile_types,
                        link.cross_section_profile_parameter_counts,
                        strict=True,
                    )
                ):
                    if kind not in ("constant", "linear") or count != (
                        1 if kind == "constant" else 2
                    ):
                        raise NotImplementedError(
                            "Design gradients require constant or linear section profiles"
                        )
                    target = (
                        2 if link.hollow and dim == (1 if geometry == 0 else 2) else dim
                    )
                    starts[s, target], counts[s, target] = offset, count
                    offset += count
        else:
            # Constant strain has one unit basis column per active component.
            # Use the same local column order as the spatial recorder.
            op = recorded_dynamics_operands(model, self.device)
            rows = op.link_basis_rows
            self.mapping = array(op.link_global_to_local, integer=True)
            grid = (self.segments, self.points)
            self.normalized_points = array(
                np.broadcast_to(np.asarray(model.integration_points)[1:-1], grid)
            )
            self.normalized_weights = array(
                np.broadcast_to(np.asarray(model.integration_weights)[1:-1], grid)
            )
            basis = np.zeros((*grid, 6, rows.shape[1]))
            segment, local = np.nonzero(rows >= 0)
            basis[segment, :, rows[segment, local], local] = 1.0
            self.raw_basis = array(basis)
            samples = np.repeat((rows >= 0)[:, None, :], self.cells, axis=1)
            self.raw_z1, self.raw_z2 = (
                array(samples.reshape(-1, rows.shape[1])) for _ in range(2)
            )
            starts = np.full((self.segments, 4), -1, dtype=np.int32)
            counts = np.zeros_like(starts)
            starts[:, 0], counts[:, 0] = 0, 1
            geometries, hollows, shears, torsions = (
                [0] * self.segments for _ in range(4)
            )
        self.rows = array(rows, integer=True)
        self.profile_starts, self.profile_counts = (
            array(starts, integer=True),
            array(counts, integer=True),
        )
        self.geometry, self.hollow, self.shear_law, self.torsion_law = [
            array(x, integer=True) for x in (geometries, hollows, shears, torsions)
        ]
        self._profile_layout = starts, counts, geometries, hollows
        self._effective_ellipse = any(
            g == 2 and law for g, law in zip(geometries, shears, strict=True)
        )
        # Joint contributions are independent of link geometry and material.
        jk, jd = (
            np.zeros((self.internal, self.internal)),
            np.zeros((self.internal, self.internal)),
        )
        if gvs:
            jm = np.asarray(model.joint_local_to_global)
            for s in range(self.segments):
                for a, i in enumerate(jm[s]):
                    for b, j in enumerate(jm[s]):
                        if i >= 0 and j >= 0:
                            jk[i, j] += np.asarray(packed.joint.stiffness)[s, a, b]
                            jd[i, j] += np.asarray(packed.joint.damping)[s, a, b]
        self.joint_stiffness, self.joint_damping = array(jk), array(jd)
        custom = packed.link.sectional_inertia
        dim = 3 if model.is_planar else 6
        shape = (self.segments, self.points, dim, dim)
        mask = np.zeros(self.segments, dtype=np.int32)
        if custom is not None:
            custom = np.asarray(custom)
            if custom.ndim == 3:
                custom = custom[:, None]
            custom = np.broadcast_to(custom, shape).copy()
            mask[:] = (
                1
                if packed.link.sectional_inertia_mask is None
                else np.asarray(packed.link.sectional_inertia_mask)
            )
        else:
            custom = np.zeros(shape)
        tip = packed.link.tip_inertia
        self.sectional_inertia = array(custom, grad=self.has_full_inertia)
        self.inertia_mask = array(mask, integer=True)
        self.tip_inertia = array(
            np.zeros((self.segments, dim, dim)) if tip is None else tip,
            grad=self.has_full_inertia,
        )
        # One owner per physical object lets Tape.reset clear all native leaf
        # adjoints together while each named leaf keeps its own disjoint values.
        names = (
            self.parameter_names if self.has_full_inertia else self.parameter_names[:6]
        )
        shapes = [getattr(self, name).shape for name in names]
        packed = np.concatenate([getattr(self, name).reshape(-1) for name in names])
        self._leaf_storage = wp.array(
            packed, dtype=wp.float64, device=self.device, requires_grad=True
        )
        offset = 0
        for name, shape in zip(names, shapes, strict=True):
            setattr(self, name, recorded_view(self._leaf_storage, offset, shape))
            offset += math.prod(shape)
        self._packed_gradient = self._leaf_storage.grad
        self._packed_leaves = tuple(
            (
                name,
                getattr(self, name),
                getattr(self, name).grad,
                getattr(self, name).shape,
                getattr(self, name).strides,
                getattr(self, name).ptr,
            )
            for name in names
        )
        self._shapes = {
            name: getattr(self, name).shape for name in self.parameter_names
        }
        self._validation = None
        self.validate()
        self.workspace_shapes = {
            "mass_diag": (self.segments, self.points, 6),
            "elastic_diag": (self.segments, self.points, 6),
            "damping_diag": (self.segments, self.points, 6),
            "z1": self.raw_z1.shape,
            "z2": self.raw_z2.shape,
            "basis": self.raw_basis.shape,
            "physical": self.normalized_points.shape,
            "integration_weights": self.normalized_points.shape,
            "masses": (
                self.segments * (self.points + int(self.has_full_inertia)),
                dim**2 if self.has_full_inertia else dim,
            ),
            "stiffness": (self.internal, self.internal),
            "damping_matrix": (self.internal, self.internal),
        }
        # Basis samples depend on the design only when an angular column
        # is scaled by length. Otherwise the read-only outputs can alias
        # their original arrays, just as segment_lengths aliases length.
        self._scale_basis = self.scale_rotations and bool(
            np.any((rows >= 0) & (rows < 3))
        )
        if not self._scale_basis:
            for name in ("z1", "z2", "basis"):
                del self.workspace_shapes[name]
        self._batch = None

    @property
    def parameter_names(self):
        """List the supported differentiable physical array attributes.

        Returns:
            result (tuple[str, ...]): Tuple of names: length, density,
                cross_section_coefficients, young_modulus, shear_modulus,
                material_damping, sectional_inertia and tip_inertia. Explicit inertia
                gradients apply to full storage layouts.
        """
        return (
            "length",
            "density",
            "cross_section_coefficients",
            "young_modulus",
            "shear_modulus",
            "material_damping",
            "sectional_inertia",
            "tip_inertia",
        )

    def _packed_inputs(self, validated=None):
        """Use one physical owner when every leaf still has its original view contract.

        Args:
            validated: Optional leaf tuple whose shape, precision and device were just
                checked by this query's RodParameterValidation. Adjoint, alias, stride
                and `retain_grad` checks still run. None checks every contract here.

        Returns:
            Packed owner and any inactive inertia arrays, or None when a leaf, adjoint
            or contract was replaced. The general binding path handles replacements.
        """
        if self._leaf_storage.grad is not self._packed_gradient:
            return None
        for i, (name, original, gradient, shape, strides, pointer) in enumerate(
            self._packed_leaves
        ):
            value = getattr(self, name) if validated is None else validated[i]
            if (
                value is not original
                or value.grad is not gradient
                or value.strides != strides
                or (
                    validated is None
                    and (
                        value.shape != shape
                        or value.dtype != wp.float64
                        or (
                            value.device is not self.device
                            and value.device != self.device
                        )
                    )
                )
                or value.ptr != pointer
                or value.retain_grad
            ):
                return None
        return (
            (self._leaf_storage,)
            if self.has_full_inertia
            else (self._leaf_storage, self.sectional_inertia, self.tip_inertia)
        )

    def validate(self):
        """Validate leaf contracts and physical domains with one status readback.

        Call this outside the tape after editing values. Reading the validation
        result synchronizes once without transferring the parameter arrays.

        Returns:
            result (None): Leaves all parameter arrays unchanged.

        Raises:
            ValueError: If a leaf changes shape, precision or device, contains nonfinite
                values, or violates positive material/dimension and cavity constraints.
        """
        if self._validation is None:
            self._validation = RodParameterValidation([self])
        self._validation.validate()

    def jvp(
        self,
        *,
        dparameters: dict[str, wp.array] | Sequence[dict[str, wp.array]] | None = None,
        **seeds: wp.array,
    ) -> PreparedRodParameters | list[PreparedRodParameters]:
        """Prepare one or more physical directions for the same design.

        Args:
            dparameters: A field mapping or a sequence of mappings in direction order.
            **seeds: Named FP64 leaf directions for a single seed when
                dparameters is omitted.

        Returns:
            A prepared bundle for one mapping or a list for a sequence.
            Omitted leaves have zero derivative.
        """
        _require_forward_mode()
        if dparameters is None:
            dparameters = seeds
        elif seeds:
            raise ValueError("Supply either dparameters or named seeds")
        self.validate()
        if isinstance(dparameters, dict):
            return _prepare_design_jvps([(self, dparameters)])[0]
        if not dparameters:
            raise ValueError("Supply a nonempty sequence of directions")
        return _prepare_design_jvps([(self, seed) for seed in dparameters])

    def prepare_jvp(self, *, directions=1):
        """Allocate independent storage for repeated physical directions.

        Args:
            directions (int): Number of simultaneous directions.

        Returns:
            result (DesignJVP): A callable accepting named seeds or a sequence of mappings.
        """
        return DesignJVP(
            RodDesignParametersBatch([self]), directions, return_unbatched=True
        )

    def prepare_evaluation(self):
        """Allocate a reusable physical evaluation.

        Returns:
            result (DesignEvaluation): Each call overwrites the derived values.
        """
        return DesignEvaluation([self], return_unbatched=True)

    def evaluate(self):
        """Validate and compute fresh physical operands, including on a tape.

        Returns:
            result (PreparedRodParameters): A bundle with its own derived arrays.
        """
        if self._batch is None:
            self._batch = RodDesignParametersBatch([self])
        return self._batch.evaluate()[0]

    def record(self):
        """Prepare fresh physical operands with native Warp differentiation.

        Record this call inside the Tape when physical gradients are required.
        The length leaf and basis samples independent of the design are
        shared. Each call allocates fresh design-dependent arrays.
        No host validation is performed here. Preserve inputs until
        backward completes.

        Returns:
            result (PreparedRodParameters): Physical operands for this evaluation.
        """
        if self._batch is None:
            self._batch = RodDesignParametersBatch([self])
        return self._batch.record()[0]

    def _design_data(self, arena, leaves):
        """Build prototype physical bindings and derived workspace views.

        Args:
            arena (RecordedArena): Workspace for the current recording or persistent
                forward buffers, sized for the design-dependent outputs.
            leaves (dict[str, wp.array]): Physical leaves or distinct placeholders for their bindings.

        Returns:
            result (_DesignData): _DesignData descriptor referencing physical leaves, fixed
                metadata and writable workspace views. Numerical preparation has not yet run.

        Raises:
            ValueError: If the arena lacks sufficient capacity.
        """
        data = _DesignData()
        for name in data._cls.vars:
            if name in self.workspace_shapes:
                value = arena.empty(self.workspace_shapes[name])
            elif name in ("z1", "z2", "basis"):
                value = getattr(self, "raw_" + name)
            elif name in leaves:
                value = leaves[name]
            else:
                value = getattr(self, name)
            setattr(data, name, value)
        return data


def _prepare_design_jvps(requests):
    """Prepare physical values and directional derivatives for a batch of rods.

    Args:
        requests: Pairs of validated designs and dictionaries of physical seeds.

    Returns:
        One Jet bundle per request in the supplied order.
    """
    if not requests:
        return []
    workspace = _DesignJVPWorkspace([design for design, _ in requests])
    return workspace.evaluate([seeds for _, seeds in requests])


def _allocate_design_jvp(design, device):
    """Allocate the Jet fields for one physical input row.

    Args:
        design: Rod design supplying the fixed topology and initial physical leaves.
        device: Warp device shared by the batch.

    Returns:
        Kernel data and the public views of its Jet outputs.
    """
    if not hasattr(design, "_zero_seeds"):
        design._zero_seeds = {
            k: wp.zeros_like(getattr(design, k), requires_grad=False)
            for k in design.parameter_names
        }
    data = _DesignJVPData()
    primal, seed = _DesignData(), _DesignData()
    for name in _DesignData.vars:
        if hasattr(design, name):
            x = getattr(design, name)
            setattr(primal, name, x)
            if name in design._zero_seeds:
                x = design._zero_seeds[name]
            setattr(seed, name, x)
    data.primal, data.seed = primal, seed
    shapes = {
        "segment_lengths": design.length.shape,
        "z1": design.raw_z1.shape,
        "z2": design.raw_z2.shape,
        "basis": design.raw_basis.shape,
        "physical_points": design.normalized_points.shape,
        "integration_weights": design.normalized_points.shape,
        "masses": design.workspace_shapes["masses"],
        "mass_diag": design.workspace_shapes["mass_diag"],
        "elastic_diag": design.workspace_shapes["elastic_diag"],
        "viscous_diag": design.workspace_shapes["damping_diag"],
        "stiffness": design.joint_stiffness.shape,
        "damping": design.joint_damping.shape,
    }
    for name, shape in shapes.items():
        setattr(data, name, wp.empty(shape, dtype=J.scalar, device=device))
    return data, PreparedRodParameters(
        data.segment_lengths,
        data.z1,
        data.z2,
        data.masses,
        data.stiffness,
        data.damping,
        data.basis,
        data.physical_points,
        data.integration_weights,
        data.elastic_diag,
        data.viscous_diag,
        primal.joint_stiffness,
        primal.joint_damping,
    )


class _DesignJVPWorkspace:
    """Own reusable Jet outputs and the input bindings for a fixed set of rows."""

    def __init__(self, designs):
        """Precompute the launch dimensions and allocate views once.

        Args:
            designs: Nonempty sequence of physical inputs, one per direction row.

        Returns:
            None. Retains input and output arrays for all kernel launches.
        """
        self.designs = designs
        self.device = designs[0].device
        self.rows, outputs = zip(
            *(_allocate_design_jvp(d, self.device) for d in designs), strict=True
        )
        self.outputs = list(outputs)
        self.descriptors = None
        self.primal_fields = None
        segments = max(d.segments for d in designs)
        points = max(d.points for d in designs)
        width = max(d.internal for d in designs)
        masses = tuple(
            map(max, zip(*(row.masses.shape for row in self.rows), strict=True))
        )
        self._general_section = any(d._effective_ellipse for d in designs)
        self._samples = (len(designs), segments, points)
        self.launches = (
            (_inertias_jvp, masses),
            (_passive_jvp, (width, width)),
        )

    def evaluate(self, directions, *, project_passive=True):
        """Refresh changed references and evaluate the current values and tangents.

        Args:
            directions: One dictionary of physical directions per row.
            project_passive: Skip the summed matrices for per-segment projection.

        Returns:
            Persistent Jet bundles in row order. Omitted seeds are zero.
        """
        for design, seeds in zip(self.designs, directions, strict=True):
            names = (
                design.parameter_names
                if design.has_full_inertia
                else design.parameter_names[:6]
            )
            if not isinstance(seeds, dict) or set(seeds).difference(names):
                raise ValueError("Unknown or inactive physical parameter direction")
            for key, value in seeds.items():
                _check_array(value, design._shapes[key], self.device)
        changed = False
        for design, row, seeds in zip(self.designs, self.rows, directions, strict=True):
            for name, zero in design._zero_seeds.items():
                primal = getattr(design, name)
                seed = seeds.get(name, zero)
                if getattr(row.primal, name) is not primal:
                    setattr(row.primal, name, primal)
                    changed = True
                if getattr(row.seed, name) is not seed:
                    setattr(row.seed, name, seed)
                    changed = True
        if changed or self.descriptors is None:
            self.descriptors = recorded_descriptors(
                self.rows, _DesignJVPData, device=self.device
            )
        rows = self.descriptors
        if self._general_section or any(
            "cross_section_coefficients" in seeds for seeds in directions
        ):
            wp.launch(_sections_jvp, (*self._samples, 18), [rows], device=self.device)
        else:
            wp.launch(_material_sections_jvp, self._samples, [rows], device=self.device)
        vary_length = any("length" in seeds for seeds in directions)
        wp.launch(
            _geometry_jvp, self._samples[:2], [rows, vary_length], device=self.device
        )
        for kernel, shape in self.launches:
            if not project_passive and kernel is _passive_jvp:
                continue
            wp.launch(
                kernel, (len(self.rows), *shape), [self.descriptors], device=self.device
            )
        return self.outputs

    def publish(self, forward):
        """Extract the primal fields into persistent simulation buffers.

        Args:
            forward: Ordinary output descriptors in unique design order.

        Returns:
            None. Writes the same buffers as batch refresh in a single launch.
        """
        if self.primal_fields is None:
            fields = []
            names = {
                "length": "segment_lengths",
                "physical": "physical_points",
                "damping_diag": "viscous_diag",
                "damping_matrix": "damping",
            }
            for design, row, target in zip(
                self.designs, self.rows, forward, strict=True
            ):
                # Unscaled bases already alias the constants on the forward side.
                for name in ("length", *design.workspace_shapes):
                    field = _PrimalField()
                    field.source = getattr(row, names.get(name, name)).flatten()
                    field.target = getattr(target, name).flatten()
                    fields.append(field)
            self.primal_fields = recorded_descriptors(
                fields, _PrimalField, device=self.device
            )
        wp.launch(
            _publish_primal_fields,
            (self.primal_fields.size, 128),
            [self.primal_fields],
            device=self.device,
        )


_PREPARED_FIELDS = (
    "length",
    "z1",
    "z2",
    "masses",
    "stiffness",
    "damping_matrix",
    "basis",
    "physical",
    "integration_weights",
    "elastic_diag",
    "damping_diag",
)


def _prepared_layout(designs, inputs, arena):
    """Compile physical descriptors and direct named output bindings together.

    Args:
        designs: Prototype physical descriptors, one per unique parameter object.
        inputs: Placeholder leaves or packed owners referenced by the descriptors.
        arena: Prototype workspace owning all derived physical operands.

    Returns:
        Pair of the RecordedLayout and per-object dictionaries mapping public
        operand names to immutable view templates and scalar offsets.

    Raises:
        ValueError: If a derived operand does not belong to the preparation workspace.
    """
    layout = RecordedLayout(designs, inputs, arena, _PREPARED_FIELDS[1:])
    names = tuple(
        field.name for field in fields(PreparedRodParameters)[1 : len(_PREPARED_FIELDS)]
    )
    outputs = []
    for row in layout.outputs:
        bindings = {}
        for name, (kind, index) in zip(names, row, strict=True):
            if kind == "input" and name in (
                "link_basis_z1_values",
                "link_basis_z2_values",
                "link_basis",
            ):
                continue
            if kind != "workspace":
                raise ValueError(
                    "Derived physical operands require preparation workspace"
                )
            bindings[name] = layout.views.entries[index]
        outputs.append(bindings)
    return layout, tuple(outputs)


class RodDesignParametersBatch:
    """Prepare shared and independent physical parameters in heterogeneous launches.

    Repeated parameter objects are prepared once and their gradients accumulate;
    distinct objects have independent arrays even when their models match.
    Entries may be None to preserve a rod's original authored operands.
    """

    def __init__(self, parameters):
        """Cache a packed preparation schedule with shared-object deduplication.

        Args:
            parameters (Sequence[RodDesignParameters | None]): Ordered sequence of RodDesignParameters or None entries. Non-
                None objects must share a device; their topology and values may differ.

        Returns:
            result (None): Stores unique parameter objects and immutable per-stage work
                maps.

        Raises:
            ValueError: If non-None parameter objects use different devices.
        """
        self.parameters = tuple(parameters)
        self.unique = tuple(
            {id(p): p for p in self.parameters if p is not None}.values()
        )
        if not self.unique:
            return
        self.device = self.unique[0].device
        if any(p.device != self.device for p in self.unique):
            raise ValueError("All design parameters must use the same device")
        counts = [
            (
                p.segments * p.points,
                2 * p.raw_z1.size if p._scale_basis else 0,
                p.raw_basis.size if p._scale_basis else 0,
                p.normalized_points.size,
                math.prod(p.workspace_shapes["masses"]),
                p.internal**2,
            )
            for p in self.unique
        ]
        self.schedule = RecordedSchedule(
            _DesignData,
            _KERNELS,
            counts,
            [p.workspace_shapes.values() for p in self.unique],
            device=self.device,
        )

        # Expose unscaled bases as input aliases in both binding layouts.
        self._constant_bases = tuple(
            basis
            for p in self.unique
            if not p._scale_basis
            for basis in (p.raw_z1, p.raw_z2, p.raw_basis)
        )
        self.layout = None
        self.packed_layout = None
        self._gradient_group = None
        self._gradient_owners = ()

    def jvp(
        self,
        dparameters: dict[RodDesignParameters, dict[str, wp.array]]
        | Sequence[dict[str, wp.array] | Sequence[dict[str, wp.array]] | None],
    ) -> list[PreparedRodParameters | list[PreparedRodParameters] | None]:
        """Prepare independent physical directions in world order.

        Args:
            dparameters: A mapping by design or one dictionary or sequence of dictionaries per world.
                Use None for authored rods without a design.

        Returns:
            One prepared bundle or list of bundles per world. A shared design
            can receive different directions in each world.
        """
        _require_forward_mode()
        if isinstance(dparameters, dict):
            return self.prepare_jvp()(dparameters)
        self.validate()
        requests, layout = [], []
        for design, seeds in zip(self.parameters, dparameters, strict=True):
            if design is None:
                if seeds is not None:
                    raise ValueError("A physical direction requires a design")
                layout.append(None)
            elif isinstance(seeds, dict):
                layout.append(len(requests))
                requests.append((design, seeds))
            elif seeds:
                layout.append(slice(len(requests), len(requests) + len(seeds)))
                requests.extend((design, seed) for seed in seeds)
            else:
                raise ValueError("Supply at least one direction per design")
        bundles = _prepare_design_jvps(requests)
        return [None if index is None else bundles[index] for index in layout]

    def prepare_jvp(self, *, directions=1):
        """Allocate a workspace shared by repeated instances of each design.

        Args:
            directions (int): Number of independent directions per design.

        Returns:
            result (DesignJVP): A callable accepting a mapping keyed by design or one
                mapping per direction.
        """
        return DesignJVP(self, directions)

    def prepare_evaluation(self):
        """Prepare persistent forward buffers for repeated evaluation.

        Returns:
            result (DesignEvaluation): A callable with its own physical output arrays.
        """
        return DesignEvaluation(self.parameters)

    def evaluate(self):
        """Validate inputs outside the tape and return fresh physical operands.

        Returns:
            result (list[PreparedRodParameters | None]): One entry per world.
                Shared designs reuse a bundle, and unmodified rows contain None.
        """
        runtime = wp._src.context.runtime
        tape = runtime.tape
        runtime.tape = None
        try:
            self.validate()
        finally:
            runtime.tape = tape
        return self.record()

    def _compile_general(self):
        """Compile independent physical inputs when packed leaf views are unavailable.

        Returns:
            Compiled layout and named output templates accepting all physical arrays,
            including replacements.

        Raises:
            ValueError: If an input changes its authored shape, precision or device.
        """
        arena = self.schedule.arena()
        designs, inputs = [], []
        for p in self.unique:
            leaves = {
                name: recorded_placeholder(getattr(p, name))
                for name in p.parameter_names
            }
            for name, value in leaves.items():
                if (
                    value.shape != p._shapes[name]
                    or value.dtype != wp.float64
                    or value.device != self.device
                ):
                    raise ValueError(f"{name} must preserve its FP64 shape and device")
            inputs.extend(leaves.values())
            designs.append(p._design_data(arena, leaves))
        inputs.extend(self._constant_bases)
        return _prepared_layout(designs, inputs, arena)

    def _compile_packed(self):
        """Compile physical leaf views relative to one input owner per object.

        Returns:
            Compiled layout and named output templates binding physical families through
            their shared owner.
            Inactive explicit inertia arrays remain separate checked inputs.
        """
        arena = self.schedule.arena()
        designs, inputs = [], []
        for p in self.unique:
            owner = recorded_placeholder(p._leaf_storage)
            inputs.append(owner)
            leaves = {}
            for name, _, _, shape, _, pointer in p._packed_leaves:
                leaves[name] = recorded_view(
                    owner, (pointer - p._leaf_storage.ptr) // 8, shape
                )
            for name in p.parameter_names[len(p._packed_leaves) :]:
                leaves[name] = recorded_placeholder(getattr(p, name))
                inputs.append(leaves[name])
            designs.append(p._design_data(arena, leaves))
        inputs.extend(self._constant_bases)
        return _prepared_layout(designs, inputs, arena)

    def validate(self):
        """Validate unique physical objects in one launch and one status readback.

        Returns:
            result (None): Validation leaves the parameter arrays unchanged.

        Raises:
            ValueError: If any leaf violates its shape/device or physical-domain contract.
        """
        if self.unique:
            if not hasattr(self, "_validation"):
                self._validation = RodParameterValidation(self.unique)
            self._validation.validate()

    def _refresh(self):
        """Validate and prepare persistent forward operands in shared launches.

        Call outside a Tape/capture after changing physical values. Repeated calls
        overwrite the same output buffers, including lengths when a leaf array is
        replaced. Recorded derivatives must use evaluate() and its independent storage.

        Returns:
            result (list[PreparedRodParameters | None]): Persistent bundles in input order.
                Shared objects and None entries keep their positions.

        Raises:
            RuntimeError: If called inside a Tape or CUDA capture.
            ValueError: If current physical leaves violate their contracts.
        """
        if not self.unique:
            return [None] * len(self.parameters)
        if wp._src.context.runtime.tape is not None or self.device.is_capturing:
            raise RuntimeError(
                "Refresh design parameters outside a Warp Tape and CUDA capture"
            )
        self.validate()
        self._ensure_forward()
        self._refresh_forward_inputs()
        self.schedule.launch_descriptors(self._forward_descriptors)
        return self._forward_bundles

    def _ensure_forward(self):
        """Allocate stable forward views in the same packed order as recorded operands.

        Returns:
            None. Initializes persistent primal-only workspace and descriptors once.
        """
        if hasattr(self, "_forward_designs"):
            return
        self._forward_arena = RecordedArena(
            self.schedule.size, device=self.device, requires_grad=False
        )
        self._forward_designs = []
        for p in self.unique:
            leaves = {name: getattr(p, name) for name in p.parameter_names}
            leaves["length"] = wp.empty_like(p.length, requires_grad=False)
            self._forward_designs.append(p._design_data(self._forward_arena, leaves))
        self._forward_descriptors = wp.array(
            self._forward_designs, dtype=_DesignData, device=self.device
        )
        rows = [
            tuple(getattr(design, name) for name in _PREPARED_FIELDS)
            for design in self._forward_designs
        ]
        self._forward_bundles = self._bundles(rows)

    def _refresh_forward_inputs(self):
        """Bind the latest validated leaves without per-array host descriptor updates.

        Returns:
            None. Updates input metadata and persistent lengths in one untaped launch.
        """
        wp.launch(
            _refresh_forward_inputs,
            len(self.unique),
            [self._validation.descriptors, self._forward_descriptors],
            device=self.device,
        )

    def _record_and_publish(self):
        """Record physical preparation once and publish its values to forward buffers.

        Call inside a Tape when the same query needs both differentiable operands and
        an ordinary forward solve. Validation and the bulk forward copy run outside
        recording. Preparation uses native Warp adjoints and independent storage.

        Returns:
            recorded (list[PreparedRodParameters | None]): Bundles for this recording.
            forward (list[PreparedRodParameters | None]): Reusable forward bundles
                in the same order.

        Raises:
            RuntimeError: If called during CUDA capture.
            ValueError: If current physical leaves violate their contracts or domains.
        """
        if not self.unique:
            empty = [None] * len(self.parameters)
            return empty, list(empty)
        if self.device.is_capturing:
            raise RuntimeError("Refresh design parameters outside CUDA capture")
        runtime = wp._src.context.runtime
        tape = runtime.tape
        runtime.tape = None
        try:
            self.validate()
            self._ensure_forward()
        finally:
            runtime.tape = tape
        groups = [
            p._packed_inputs(leaves)
            for p, leaves in zip(
                self.unique, self._validation.bindings.arrays, strict=True
            )
        ]
        recorded = self._prepare(groups)
        owner = next(bundle for bundle in recorded if bundle is not None)._binding[1]
        runtime.tape = None
        try:
            self._refresh_forward_inputs()
            wp.copy(self._forward_arena.values, owner)
        finally:
            runtime.tape = tape
        return recorded, self._forward_bundles

    def _bundles(self, rows):
        """Expose prepared native fields in caller order with shared ownership.

        Args:
            rows: Arrays in _PREPARED_FIELDS order for each unique parameter object.

        Returns:
            Prepared bundles with repeated objects aliased and None entries preserved.
        """
        shared = {
            id(p): PreparedRodParameters(
                *row, joint_stiffness=p.joint_stiffness, joint_damping=p.joint_damping
            )
            for p, row in zip(self.unique, rows, strict=True)
        }
        return [None if p is None else shared[id(p)] for p in self.parameters]

    def record(self):
        """Prepare heterogeneous physical operands in shared launches.

        Each call allocates fresh design-dependent buffers and reuses constant
        bases. Record inside the Tape for physical gradients and validate edits
        separately outside it. Empty or all-None inputs
        require no launches.

        Returns:
            result (list[PreparedRodParameters | None]): List of prepared bundles in input
                order, with None entries preserved. Repeated parameter objects return
                the same bundle, so their gradients accumulate into shared leaves.
        """
        if not self.unique:
            return [None] * len(self.parameters)
        return self._prepare([p._packed_inputs() for p in self.unique])

    def _prepare(self, groups):
        """Bind checked physical leaves and evaluate fresh operands.

        Args:
            groups: Packed input bindings or None for each unique parameter object.
                None selects the general layout, preserving replaced leaves/adjoints.

        Returns:
            Prepared bundles in caller order with independent intermediate storage.
        """
        owners = tuple(
            p._leaf_storage
            for p, group in zip(self.unique, groups, strict=True)
            if group is not None
        )
        if len(owners) > 1:
            if owners != self._gradient_owners:
                self._gradient_group = RecordedGradientGroup(owners)
                self._gradient_owners = owners
            self._gradient_group.register()
        if all(group is not None for group in groups):
            if self.packed_layout is None:
                self.packed_layout = self._compile_packed()
            layout, outputs = self.packed_layout
            inputs = [value for group in groups for value in group]
        else:
            if self.layout is None:
                self.layout = self._compile_general()
            layout, outputs = self.layout
            inputs = [
                getattr(p, name) for p in self.unique for name in p.parameter_names
            ]
        arena = self.schedule.arena()
        inputs.extend(self._constant_bases)
        descriptors, _ = layout.bind(inputs, arena=arena, materialize_outputs=False)
        self.schedule.launch_descriptors(descriptors)
        shared = {
            id(p): PreparedRodParameters._recorded(p, outputs[i], arena.values)
            for i, p in enumerate(self.unique)
        }
        return [None if p is None else shared[id(p)] for p in self.parameters]


class DesignEvaluation:
    """Persistent physical values for one consumer of a design or batch."""

    def __init__(self, parameters, *, return_unbatched=False):
        """Prepare one physical evaluation per distinct design.

        Args:
            parameters: Designs in world order, with None for authored values.
            return_unbatched: Omit the batch list for one rod.
        """
        self.batch = RodDesignParametersBatch(parameters)
        self.return_unbatched = return_unbatched

    def __call__(self):
        """Refresh the reusable output arrays outside a tape.

        Returns:
            A single bundle or one bundle per world in batch order.
        """
        values = self.batch._refresh()
        return values[0] if self.return_unbatched else values

    def record(self):
        """Record once and publish the same values for an ordinary solver.

        Returns:
            Fresh tape operands and the corresponding reusable forward operands.
        """
        recorded, forward = self.batch._record_and_publish()
        if self.return_unbatched:
            return recorded[0], forward[0]
        return recorded, forward


class DesignJVP:
    """One reusable Jet workspace per independent consumer of physical inputs."""

    def __init__(self, batch, directions, *, return_unbatched=False):
        """Allocate reusable physical directions for a batch of designs.

        Args:
            batch: Prepared design batch with duplicate designs grouped together.
            directions: Positive number of directions for each distinct design.
            return_unbatched: Omit the batch list for one rod, retaining all directions.
        """
        if type(directions) is not int or directions < 1:
            raise ValueError("Expected a positive direction count")
        self.batch = batch
        self.directions = directions
        self.return_unbatched = return_unbatched
        designs = [p for p in batch.unique for _ in range(directions)]
        self.work = _DesignJVPWorkspace(designs) if designs else None
        self.by_design = {}
        for i, p in enumerate(batch.unique):
            values = self.work.outputs[i * directions : (i + 1) * directions]
            self.by_design[p] = values[0] if directions == 1 else values
        self.outputs = [self.by_design.get(p) for p in batch.parameters]
        self._destination = None

    def __call__(self, dparameters=None, *, forward=None, **seeds):
        """Refresh Jets, optionally publishing the same physical values for a solver.

        Args:
            dparameters: Mapping keyed by design, or a sequence in direction order.
                One mapping broadcasts across directions. A shared design accepts named fields.
            forward: Optional DesignEvaluation for the same batch and a single direction.
            **seeds: Named parameter directions for one design.

        Returns:
            Reusable physical Jets. With forward supplied, returns Jets and values.
        """
        _require_forward_mode()
        batch = self.batch
        if forward is not None and (
            self.directions != 1 or forward.batch.parameters != batch.parameters
        ):
            raise ValueError(
                "Forward destination requires the same batch and one direction"
            )
        if seeds:
            if dparameters is not None or len(batch.unique) != 1:
                raise ValueError("Named seeds require a single design")
            dparameters = seeds
        rows = (
            dparameters
            if isinstance(dparameters, (list, tuple))
            else [dparameters] * self.directions
        )
        if len(rows) != self.directions:
            raise ValueError("Supply one mapping per direction")
        mappings = []
        for row in rows:
            if row is None:
                row = {}
            if not isinstance(row, dict):
                raise ValueError("Expected a physical direction mapping")
            if row and len(batch.unique) == 1 and all(isinstance(k, str) for k in row):
                row = {batch.unique[0]: row}
            if not row.keys() <= self.by_design.keys():
                raise ValueError(
                    "Design directions must refer to this batch's parameter objects"
                )
            mappings.append(row)
        jets = self.outputs[0] if self.return_unbatched else self.outputs
        if self.work is None:
            return jets if forward is None else (jets, list(jets))
        if batch.device.is_capturing:
            raise RuntimeError("Evaluate design directions outside CUDA capture")
        batch.validate()
        self.work.evaluate([row.get(p, {}) for p in batch.unique for row in mappings])
        if forward is None:
            return jets
        destination = forward.batch
        destination._ensure_forward()
        if self._destination is not destination:
            self.work.primal_fields = None
            self._destination = destination
        self.work.publish(destination._forward_designs)
        values = destination._forward_bundles
        return jets, values[0] if forward.return_unbatched else values
