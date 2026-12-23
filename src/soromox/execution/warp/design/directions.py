"""Share state and physical direction handling across Warp operations."""

from collections.abc import Sequence

import warp as wp

from ..common.buffers import _require_forward_mode
from .parameters import RodDesignParameters, RodDesignParametersBatch


def bind_designs(designs, models, device):
    """Resolve a shared design or one physical input per world.

    Args:
        designs: Design, batch, ordered sequence or None for authored properties.
        models: Models in world order.
        device: Evaluator device.

    Returns:
        Validated batch or None when every row uses authored properties.
    """
    if designs is None:
        return None
    if isinstance(designs, RodDesignParameters):
        designs = [designs] * len(models)
    if not isinstance(designs, RodDesignParametersBatch):
        designs = RodDesignParametersBatch(designs)
    if len(designs.parameters) != len(models) or any(
        p is not None and (p.model is not m or p.device != device)
        for p, m in zip(designs.parameters, models, strict=True)
    ):
        raise ValueError(
            "Expected one matching physical design per world on the evaluator device"
        )
    return designs if designs.unique else None


def direction_count(q, dq, dparameters=None):
    """Infer the number of tangent rows per state for a direct call.

    Args:
        q: State rows or a sequence of heterogeneous states.
        dq: Optional state directions in the same layout.
        dparameters: Optional sequence of design directions.

    Returns:
        The number of directions per world.
    """
    if dq is None:
        return len(dparameters) if isinstance(dparameters, (tuple, list)) else 1
    if isinstance(q, (tuple, list)):
        return direction_count(q[0], dq[0])
    if (
        not isinstance(dq, wp.array)
        or not isinstance(q, wp.array)
        or not q.shape[0]
        or not dq.shape[0]
        or dq.shape[0] % q.shape[0]
    ):
        raise ValueError("Expected a positive number of direction rows per state")
    return dq.shape[0] // q.shape[0]


class PhysicalDirections:
    """Resolve optional state seeds and physical operands for one prepared call."""

    def __init__(self, owner, directions):
        if type(directions) is not int or directions < 1:
            raise ValueError("directions must be a positive integer")
        self.owner = owner
        self.count = directions
        self.design = None
        self.zeros = {}

    def state(self, x, dx):
        """Use a persistent zero array when a state direction is omitted.

        Args:
            x: Primal input array.
            dx: Optional directional array.

        Returns:
            Tangent rows grouped by world.
        """
        if dx is not None:
            return dx
        if isinstance(x, (list, tuple)):
            return [self.state(row, None) for row in x]
        if not isinstance(x, wp.array) or x.ndim != 2:
            raise ValueError("Expected a two-dimensional state array")
        shape = (x.shape[0] * self.count, x.shape[1])
        if shape not in self.zeros:
            self.zeros[shape] = wp.zeros(
                shape, dtype=wp.float64, device=self.owner.device
            )
        return self.zeros[shape]

    def resolve(self, parameters, dparameters):
        """Evaluate design derivatives or accept previously prepared operands.

        Args:
            parameters: Physical bundles for sharing across operations.
            dparameters: Direct physical seeds for the bound designs.

        Returns:
            Prepared physical values and directions, or None for authored data.
        """
        _require_forward_mode()
        if parameters is not None:
            if dparameters is not None:
                raise ValueError("Supply either parameters or dparameters")
            return parameters
        if self.owner.design_parameters is None:
            if dparameters is not None:
                raise ValueError("dparameters requires design_parameters")
            return None
        if self.design is None:
            self.design = self.owner.design_parameters.prepare_jvp(
                directions=self.count
            )
        return self.design(dparameters)


class ConfigurationJVP:
    """Prepared directional evaluation for kinematics or material response."""

    def __init__(self, operation, directions):
        self.directions = PhysicalDirections(operation.owner, directions)
        self.operation = operation
        self.children = None
        if operation.owner._rods:
            self.children = [
                ConfigurationJVP(op, directions) for op in operation._children
            ]
        else:
            self.workspace = operation._jvp_workspace(
                operation.owner.batch_size * directions
            )

    def __call__(self, q, *, dq=None, parameters=None, dparameters=None):
        """Evaluate configuration and physical directions into reusable buffers.

        Args:
            q: Configuration rows.
            dq: Configuration directions, zero when omitted.
            parameters: Optional precomputed physical Jets.
            dparameters: Named physical seeds or one mapping per direction.

        Returns:
            Values and tangents overwritten by the next call.
        """
        params = self.directions.resolve(parameters, dparameters)
        dq = self.directions.state(q, dq)
        if self.children is None:
            return self.operation._jvp(q, dq, params, self.workspace)
        if not isinstance(params, Sequence):
            params = [params] * len(self.children)
        pairs = [
            child(x, dq=dx, parameters=p)
            for child, x, dx, p in zip(self.children, q, dq, params, strict=True)
        ]
        return [v for v, _ in pairs], [d for _, d in pairs]
