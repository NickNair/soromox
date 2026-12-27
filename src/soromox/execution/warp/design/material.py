"""Elastic energy, elastic force and viscous damping in internal coordinates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from ..common.buffers import _check_array, _require_forward_mode, array
from ..common.recorded import recorded_descriptors
from ..gvs.material import GVSMaterialData, constant_material_force, material_point
from ..rod.jets import J, component, seeded, strain_pair
from ..rod.jets.bindings import direction_rows
from ..rod.jets.common import model_at, seed_states
from ..rod.strain import RodStrainData, sample_strain_data
from .directions import ConfigurationJVP, direction_count
from .parameters import PreparedRodParameters

if TYPE_CHECKING:
    from ..evaluator import WarpEvaluator, _DesignParameters, _Rows

    _Response = tuple[wp.array, wp.array, wp.array]
    _Results = _Response | list[_Response]


@wp.kernel(module="unique")
def _response(models: wp.array[GVSMaterialData]):
    """Project the material response for each pair of internal coordinates.

    Args:
        models: Per-world physical operands and shared state and output arrays.

    Returns:
        None. Writes damping, elastic force and energy for each world.
    """
    e, i, j = wp.tid()
    data = model_at(models, e)
    result = wp.vec3d()
    for s in range(data.points.shape[0]):
        for p in range(data.points.shape[1]):
            result += material_point(data, e, s, p, i, j)
    data.damping[e, i, j] = data.constant_viscous[i, j] + result[0]
    if j == 0:
        constant = constant_material_force(data, e, i)
        data.force[e, i] = constant + result[1]
        energy = wp.float64(0.5) * data.q_internal[e, i] * constant + result[2]
        wp.atomic_add(data.energy, e, energy)


@wp.struct
class _MaterialJVPData:
    """Material operators for one state and design direction.

    Attributes:
        stiffness: Projected stiffness, or joint stiffness for a variable basis.
        damping: Projected damping, or joint damping for a variable basis.
        lengths: Segment lengths for evaluating the strain basis.
        elastic: Section stiffness at quadrature points.
        viscous: Section damping at quadrature points.
        weights: Physical quadrature weights.
    """

    stiffness: wp.array2d[J.scalar]
    damping: wp.array2d[J.scalar]
    lengths: wp.array[J.scalar]
    elastic: wp.array3d[J.scalar]
    viscous: wp.array3d[J.scalar]
    weights: wp.array2d[J.scalar]


@wp.kernel(module="unique", enable_backward=False, module_options={"max_unroll": 1})
def _response_jvp(
    models: wp.array[_MaterialJVPData],
    field: RodStrainData,
    points: wp.array2d[wp.float64],
    q: wp.array2d[J.scalar],
    energy: wp.array[wp.float64],
    force: wp.array2d[wp.float64],
    damping: wp.array3d[wp.float64],
    denergy: wp.array[wp.float64],
    dforce: wp.array2d[wp.float64],
    ddamping: wp.array3d[wp.float64],
):
    """Differentiate fixed and configuration-dependent strain projections.

    Args:
        models: Projected matrices or joint and sectional operators by direction.
        field: GVS strain field with the internal coordinate mapping.
        points: Normalized quadrature points, empty for fixed bases.
        q: Internal coordinates and their directions.
        energy: Elastic energies.
        force: Generalized elastic forces.
        damping: Viscous matrices.
        denergy: Energy variations.
        dforce: Force variations.
        ddamping: Damping variations.

    Returns:
        None. Writes values and directions in state-major order.
    """
    e, i, j = wp.tid()
    data = model_at(models, e)
    d = data.damping[i, j]
    f, u = J.scalar(), J.scalar()
    if j == 0:
        for k in range(q.shape[1]):
            f += data.stiffness[i, k] * q[e, k]
        u = wp.float64(0.5) * f * q[e, i]
    for s in range(points.shape[0]):
        for p in range(points.shape[1]):
            x, a = strain_pair(
                field, field.mapping, q, s, points[s, p], data.lengths[s], i, e
            )
            _, b = strain_pair(
                field, field.mapping, q, s, points[s, p], data.lengths[s], j, e
            )
            w = data.weights[s, p]
            for k in range(6):
                d += w * component(a, k) * data.viscous[s, p, k] * component(b, k)
                if j == 0:
                    stress = w * data.elastic[s, p, k] * component(x, k)
                    f += stress * component(a, k)
                    if i == 0:
                        u += wp.float64(0.5) * stress * component(x, k)
    damping[e, i, j] = d.value
    ddamping[e, i, j] = d.grad[0]
    if j == 0:
        force[e, i] = f.value
        dforce[e, i] = f.grad[0]
        wp.atomic_add(energy, e, u.value)
        wp.atomic_add(denergy, e, u.grad[0])


class MaterialResponseEvaluator:
    """Prepared material response for a fixed topology or an ordered group."""

    def __init__(self, owner: WarpEvaluator) -> None:
        """Prepare strain metadata for material response.

        Args:
            owner: Warp evaluator defining the models, batch and device.

        Returns:
            None. Caches the quadrature and coordinate mapping.
        """
        self.owner = owner
        self.device = owner.device
        if owner._rods:
            self._children = [MaterialResponseEvaluator(r) for r in owner._rods]
            return
        model = owner.model
        self.n = model.num_internal_dofs
        self.has_variable_strain_basis = (
            owner._is_gvs and not model._uses_fixed_strain_basis
        )
        self.field = RodStrainData()
        self.points = wp.empty((0, 0), dtype=wp.float64, device=self.device)
        if self.has_variable_strain_basis:
            recorder = owner._recorders[0]
            self.field = sample_strain_data(
                recorder.strain, recorder.arrays["link_local_to_global"]
            )
            self.inverse = recorder.arrays["link_global_to_local"]
            self.points = array(
                np.asarray(model.integration_points)[:, 1:-1], self.device
            )
            self.elastic = array(model.sectional_elastic, self.device)
            self.viscous = array(model.sectional_viscous, self.device)

    def _outputs(self, rows, grad):
        """Allocate response buffers for internal coordinates only.

        Args:
            rows: State or direction count.
            grad: Allocate adjoints for recording.

        Returns:
            Zeroed energy, force and damping buffers.
        """
        return tuple(
            wp.zeros(shape, device=self.device, dtype=wp.float64, requires_grad=grad)
            for shape in ((rows,), (rows, self.n), (rows, self.n, self.n))
        )

    def _models(self, parameters, rows, jets, q, outputs):
        """Bind shared or independent material operands.

        Args:
            parameters: Physical values or directions in world order.
            rows: Total number of output rows.
            jets: Select forward derivatives.
            q: Internal configuration rows.
            outputs: Response arrays for recording.

        Returns:
            Native descriptors retaining all physical inputs.
        """
        data = []
        bindings = direction_rows(
            parameters, self.owner.batch_size, rows // self.owner.batch_size
        )
        if all(b is bindings[0] for b in bindings):
            bindings = bindings[:1]
        for p in bindings:
            if not isinstance(p, PreparedRodParameters):
                raise ValueError("Material response requires prepared rod parameters")
            k, d = (
                (p.joint_stiffness, p.joint_damping)
                if self.has_variable_strain_basis
                else (p.stiffness, p.damping)
            )
            if (
                k.shape != (self.n, self.n)
                or k.device != self.device
                or p.segment_lengths.shape != (self.owner.model.num_segments,)
                or (
                    self.has_variable_strain_basis
                    and (
                        p.integration_weights.shape != self.points.shape
                        or p.elastic_diag.shape != (*self.points.shape, 6)
                    )
                )
            ):
                raise ValueError("Incompatible material parameters")
            if jets:
                m = _MaterialJVPData()
                m.stiffness, m.damping = seeded(k), seeded(d)
                if self.has_variable_strain_basis:
                    m.lengths, m.weights = (
                        seeded(p.segment_lengths),
                        seeded(p.integration_weights),
                    )
                    m.elastic, m.viscous = (
                        seeded(p.elastic_diag),
                        seeded(p.viscous_diag),
                    )
            else:
                if p.segment_lengths.dtype != wp.float64:
                    raise ValueError("Use evaluate() for material values")
                m = GVSMaterialData()
                m.field, m.points, m.q_internal = self.field, self.points, q
                m.constant_elastic, m.constant_viscous = k, d
                m.energy, m.force, m.damping = outputs
                if self.has_variable_strain_basis:
                    m.inverse_mapping = self.inverse
                    m.elastic, m.viscous = self.elastic, self.viscous
                    m.lengths, m.weights = p.segment_lengths, p.integration_weights
                    m.elastic_diag, m.viscous_diag = p.elastic_diag, p.viscous_diag
            data.append(m)
        return recorded_descriptors(
            data, _MaterialJVPData if jets else GVSMaterialData, device=self.device
        )

    def evaluate(
        self, q: _Rows, *, parameters: _DesignParameters = None, outputs=None
    ) -> _Results:
        """Evaluate material response, optionally on an active Warp tape.

        Args:
            q: Internal coordinates excluding the floating base, shaped (E, N).
            parameters: Shared physical values or one prepared bundle per world.
            outputs: Optional energy, force and damping destinations outside a tape.

        Returns:
            Energy (E,), elastic force (E, N) and damping (E, N, N), or a
            list of these tuples for a heterogeneous group.
        """
        parameters = self.owner._parameters(parameters)
        if self.owner._rods:
            if isinstance(parameters, PreparedRodParameters) or parameters is None:
                parameters = [parameters] * len(self._children)
            destinations = [None] * len(self._children) if outputs is None else outputs
            return [
                op.evaluate(x, parameters=p, outputs=out)
                for op, x, p, out in zip(
                    self._children, q, parameters, destinations, strict=True
                )
            ]
        rows = self.owner.batch_size
        _check_array(q, (rows, self.n), self.device)
        recording = wp._src.context.runtime.tape is not None
        if outputs is None:
            outputs = self._outputs(rows, recording)
        else:
            _require_forward_mode()
            for out, shape in zip(
                outputs, ((rows,), (rows, self.n), (rows, self.n, self.n)), strict=True
            ):
                _check_array(out, shape, self.device)
            outputs[0].zero_()
        data = self._models(parameters, rows, False, q, outputs)
        wp.launch(_response, outputs[2].shape, [data], device=self.device)
        return outputs

    def prepare_jvp(self, *, directions=1):
        """Prepare repeated elastic and viscous derivatives.

        Args:
            directions: Direction count per world.

        Returns:
            A callable with reusable input and output arrays.
        """
        return ConfigurationJVP(self, directions)

    def jvp(self, q, *, dq=None, parameters=None, dparameters=None):
        """Differentiate elastic energy, force and damping.

        Args:
            q: Internal configurations.
            dq: Optional configuration directions.
            parameters: Previously prepared physical Jets.
            dparameters: Design directions for the bound inputs.

        Returns:
            Fresh values and directions in world order.
        """
        return self.prepare_jvp(directions=direction_count(q, dq, dparameters))(
            q, dq=dq, parameters=parameters, dparameters=dparameters
        )

    def _jvp_workspace(self, rows):
        """Allocate buffers for a fixed number of directional rows.

        Args:
            rows: Number of worlds times the number of directions.

        Returns:
            Values, derivatives, Jet state and any sampling workspace.
        """
        return (
            self._outputs(rows, False),
            self._outputs(rows, False),
            wp.empty((rows, self.n), dtype=J.scalar, device=self.device),
        )

    def _jvp(self, q, dq, parameters, workspace):
        """Apply the directions to the current configuration.

        Args:
            q: Configuration rows.
            dq: Configuration directions grouped by world.
            parameters: Optional physical Jets.
            workspace: Storage allocated by the prepared call.

        Returns:
            Values and derivatives in reusable buffers.
        """
        values, dots, state = workspace
        _check_array(q, (self.owner.batch_size, self.n), self.device)
        _check_array(dq, state.shape, self.device)
        data = self._models(parameters, state.shape[0], True, q, values)
        values[0].zero_()
        dots[0].zero_()
        wp.launch(
            _response_jvp,
            values[2].shape,
            [data, self.field, self.points, seed_states(q, dq, state), *values, *dots],
            device=self.device,
        )
        return values, dots
