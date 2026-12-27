"""Bind physical Jet arrays for dynamics and fixed material samples."""

from functools import partial

from ...common.jets import J
from ...common.recorded import recorded_descriptors
from ...design import PreparedRodParameters


def direction_rows(parameters, worlds, directions):
    """Expand shared or per-world operands in state-major direction order.

    Args:
        parameters: A shared design, or one bundle or sequence per world.
        worlds: Number of independent state rows.
        directions: Seed rows per state.

    Returns:
        One physical bundle per direction row.
    """
    if not isinstance(parameters, (list, tuple)):
        return [parameters] * (worlds * directions)
    if len(parameters) == worlds * directions and not any(
        isinstance(p, (list, tuple)) for p in parameters
    ):
        return parameters
    if len(parameters) != worlds:
        raise ValueError("Expected one physical design per world or direction")
    rows = []
    for p in parameters:
        if isinstance(p, (list, tuple)):
            if len(p) != directions:
                raise ValueError("Expected one physical seed per direction")
            rows.extend(p)
        else:
            rows.extend([p] * directions)
    return rows


def reusable_rows(ordered):
    """Identify prepared descriptors that read live Jets without copying.

    Args:
        ordered: Tuple of physical designs in state and direction order.

    Returns:
        The same tuple for live Jet views and immutable model defaults.
        Return None for mutable FP64 arrays that require a fresh copy.
    """
    return (
        ordered
        if all(
            p is None
            or isinstance(p, PreparedRodParameters)
            and all(
                getattr(p, field).dtype == J.scalar
                for field in (
                    "segment_lengths",
                    "weighted_masses",
                    "link_basis_z1_values",
                    "link_basis_z2_values",
                )
            )
            for p in ordered
        )
        else None
    )


def _model_rows(builder, recorder, ordered):
    """Upload per-direction descriptors, retaining the referenced arrays.

    Args:
        builder: Model-specific physical operand binder.
        recorder: Model constants and device.
        ordered: Physical operands in state and direction order.

    Returns:
        One descriptor for a shared design or one per direction row.
    """
    bound = {}
    entries = []
    for p in ordered:
        if id(p) not in bound:
            bound[id(p)] = builder(recorder, p)
        entries.append(bound[id(p)])
    if len(bound) == 1:
        entries = entries[:1]
    return recorded_descriptors(entries, entries[0]._cls, device=recorder.device)


class JetBindings:
    """Keep a descriptor table and any conversion workspace alive across replays."""

    def __init__(self, builder, recorder):
        """Retain the descriptor builder and its immutable rod data.

        Args:
            builder: Build one descriptor from a recorder and physical operands.
            recorder: Geometry and defaults for the prepared operation.
        """
        self.builder = builder
        self.recorder = recorder
        self.rows = None
        self.table = None
        self.conversion = None

    def resolve(self, parameters, worlds, rows):
        """Bind new inputs outside capture and refresh converted values on each call.

        Args:
            parameters: Prepared physical Jets, with None for authored worlds.
            worlds: Number of configurations.
            rows: Total number of direction rows.

        Returns:
            Device table referencing persistent model inputs and workspaces.
        """
        ordered = tuple(direction_rows(parameters, worlds, rows // worlds))
        if self.rows is None or not all(
            a is b for a, b in zip(self.rows, ordered, strict=True)
        ):
            if self.recorder.device.is_capturing:
                raise RuntimeError(
                    "Bind prepared Jet designs before CUDA graph capture"
                )
            conversions = []
            builder = self.builder
            if hasattr(self.recorder, "jet_conversion"):
                builder = partial(builder, bindings=conversions)
            table = _model_rows(builder, self.recorder, ordered)
            self.conversion = (
                self.recorder.jet_conversion(conversions) if conversions else None
            )
            self.table = table
            self.rows = reusable_rows(ordered)
        if self.conversion is not None:
            self.conversion.launch()
        return self.table


class SampleBindings(JetBindings):
    """Keep the authored sampling table available alongside physical overrides."""

    def __init__(self, builder, recorder):
        """Prepare one descriptor shared by all nominal state rows.

        Args:
            builder: Model descriptor builder.
            recorder: Geometry and defaults for the prepared sampler.
        """
        super().__init__(builder, recorder)
        self.nominal = _model_rows(builder, recorder, [None])

    def resolve(self, parameters, worlds, rows):
        """Select the prebuilt default table or refresh physical inputs.

        Args:
            parameters: Physical Jets or None for the whole authored batch.
            worlds: Number of configurations.
            rows: Total number of direction rows.

        Returns:
            Sampling descriptors for the requested design.
        """
        if parameters is None:
            return self.nominal
        return super().resolve(parameters, worlds, rows)
