"""Model arrays and reusable workspace buffers for Warp evaluators."""

import numpy as np
import warp as wp


def array(value, device):
    """Copy a model constant to a contiguous Warp array.

    Args:
        value: Integer indices or real model coefficients.
        device: Target Warp device.

    Returns:
        INT32 indices or FP64 coefficients owned by the evaluator.
    """
    values = np.asarray(value)
    dtype = wp.int32 if values.dtype.kind in "biu" else wp.float64
    return wp.array(np.ascontiguousarray(values), dtype=dtype, device=device)


def material_points(points, length):
    """Validate reference distances and copy them for later recordings.

    Args:
        points: One-dimensional sequence of distances in meters.
        length: Total reference length in meters.

    Returns:
        An independent FP64 vector with both endpoints included in the domain.

    Raises:
        ValueError: If the vector is empty or a distance is invalid.
    """
    values = np.array(points, dtype=np.float64)
    # JAX reductions, NumPy sums and cumulative node distances can round
    # the same tip differently. Clamp only roundoff at the upper endpoint.
    upper_bound = length + 8 * np.spacing(np.float64(length))
    if (
        values.ndim != 1
        or not values.size
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or np.any(values > upper_bound)
    ):
        raise ValueError("Material points must be finite and inside the reference rod")
    return np.minimum(values, length)


def named_workspace(shapes, device):
    """Allocate a named set of FP64 scratch arrays in launcher order.

    Args:
        shapes: Ordered mapping from buffer names to dimensions.
        device: Target Warp device.

    Returns:
        A mapping from each name to its allocated array.
    """
    return {
        name: wp.empty(shape, dtype=wp.float64, device=device)
        for name, shape in shapes.items()
    }


def workspace(shapes, device):
    """Allocate forward scratch buffers in launcher argument order.

    Args:
        shapes: Ordered mapping of buffer names to dimensions.
        device: Target Warp device.

    Returns:
        Tuple of FP64 Warp arrays.
    """
    return tuple(named_workspace(shapes, device).values())


def chain_workspace(shapes, device, *, jacobians_only=False):
    """Allocate the internal chain buffers in launcher order.

    Args:
        shapes: Dynamics pipeline dimensions for the prepared batch.
        device: Target Warp device.
        jacobians_only: Allocate just the two Jacobian buffers when the
            chain keeps velocity, acceleration and gravity in registers.

    Returns:
        Tuple of scratch arrays excluding the three caller-owned outputs.
    """
    scratch = shapes.chain_outputs()
    if jacobians_only:
        scratch = {key: scratch[key] for key in ("jacobian_first", "jacobian_second")}
    else:
        for key in ("inertia", "coriolis_v", "gravity_force"):
            del scratch[key]
    return workspace(scratch, device)


class LaunchInput:
    """Keep the last object bound to one argument of a prepared Warp launch."""

    __slots__ = ("command", "index", "value")

    def __init__(self, command, index):
        """Track a parameter initially recorded as None.

        Args:
            command: Prepared Warp launch.
            index: Argument position in the kernel signature.

        Returns:
            None. Stores the parameter location.
        """
        self.command = command
        self.index = index
        self.value = None

    def bind(self, value):
        """Update a binding when the caller replaces or removes a buffer.

        Args:
            value: Validated array or None for an omitted argument.

        Returns:
            None. In-place updates are visible through the existing binding.
        """
        if value is not self.value:
            self.command.set_param_at_index(self.index, value)
            self.value = value


def _check_disjoint(outputs, inputs):
    """Reject overlapping byte ranges, including slices of a shared allocation.

    Args:
        outputs: Contiguous FP64 result buffers on the same device.
        inputs: Read-only FP64 buffers, which may share storage.

    Returns:
        None. Raises before a kernel can overwrite a live input.
    """
    for i, out in enumerate(outputs):
        if out.size == 0:
            continue
        for other in (*outputs[:i], *inputs):
            if (
                other is not None
                and other.size > 0
                and out.ptr < other.ptr + 8 * other.size
                and other.ptr < out.ptr + 8 * out.size
            ):
                raise ValueError("Outputs must not overlap inputs or each other")


def _check_array(value: wp.array, shape: tuple[int, ...], device: wp.Device) -> None:
    """Validate a native buffer before dispatch.

    Args:
        value: Caller-supplied array.
        shape: Required dimensions.
        device: Prepared device.

    Returns:
        None. Raises ValueError on a layout mismatch.
    """
    if (
        not isinstance(value, wp.array)
        or value.shape != shape
        or value.dtype != wp.float64
        or value.device != device
        or not value.is_contiguous
    ):
        raise ValueError(
            f"Expected contiguous FP64 Warp array of shape {shape} on {device}"
        )


def _require_forward_mode() -> None:
    """Reject accidental recording of forward kernels.

    Returns:
        None. Raises RuntimeError when a tape is active.
    """
    if wp._src.context.runtime.tape is not None:
        raise RuntimeError(
            "Forward launches cannot run on a tape. Use record or record_from."
        )
