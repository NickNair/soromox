"""Lazy model bindings shared by point and cell grids."""

from collections.abc import Callable
from functools import cached_property


class RodGridBindings:
    """Cache each model adapter's sampling geometry and planar recorder independently.

    Grids built from raw dynamics operands can omit both factories. Planar GVS
    samples and records with the same recorder and needs no separate sampler.
    """

    sampling_factory: Callable | None
    planar_recording_factory: Callable | None

    @cached_property
    def sampling(self):
        """Bind model-specific kinematics data once across sample plans.

        Returns:
            The sampling geometry prepared by the model adapter.

        Raises:
            ValueError: If the grid has no separate sampling geometry.
        """
        if self.sampling_factory is None:
            raise ValueError("This grid has no separate sampling geometry")
        return self.sampling_factory(self)

    @cached_property
    def planar_recording(self):
        """Bind planar motion, physical inputs and sampling data once per rod.

        Returns:
            The point or cell recorder shared by all operations on this grid.

        Raises:
            ValueError: If the grid was built without a planar model.
        """
        if self.planar_recording_factory is None:
            raise ValueError(
                "Planar recording requires a grid prepared from a planar model"
            )
        return self.planar_recording_factory(self)
