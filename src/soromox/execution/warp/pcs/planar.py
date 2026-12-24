"""Prepare planar rod data and map between planar and spatial coordinates."""

import numpy as np
import warp as wp

from soromox.execution.warp.common.buffers import array
from soromox.execution.warp.rod.operands import PlanarRodOperands

from .operands import dynamics_operands


def planar_rod_operands(model, device) -> PlanarRodOperands:
    """Map a planar PCS model to the SE(2) arrays used by all derivative paths."""
    op = dynamics_operands(model, device)
    indices = np.asarray(op.active_strain_indices)
    if model.floating_base:
        indices = np.where(indices >= 0, indices + 3, indices)
    masses = np.asarray(op.weighted_inertias)
    if masses.shape[-1] == 3:
        masses = masses[..., None] * np.eye(3)
    gravity = op.gravity_world if model.floating_base else op.gravity_base
    return PlanarRodOperands(
        num_velocities=model.num_velocities,
        floating=model.floating_base,
        indices=array(indices, device),
        scales=array(op.active_strain_scales, device),
        reference=wp.array(
            np.asarray(op.reference_strain).reshape(-1, 3),
            dtype=wp.vec3d,
            device=device,
        ),
        points=array(op.local_points, device),
        masses=wp.array(
            masses.reshape(op.num_segments, -1, 3, 3), dtype=wp.mat33d, device=device
        ),
        gravity=wp.array(
            np.asarray(gravity).reshape(1, 3), dtype=wp.vec3d, device=device
        ),
        eps=array([op.global_eps, op.tangent_eps], device),
    )


@wp.func
def _spatial_column(i: int):
    """Map a planar velocity index to the corresponding spatial column.

    Args:
        i: Planar index with base angular velocity first, then translation.

    Returns:
        Spatial index of the base component or internal velocity.
    """
    return i + 2 if i < 3 else i + 3


@wp.kernel
def planar_lift_base_kernel(
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    # Outputs
    configuration: wp.array2d[wp.float64],
    velocity: wp.array2d[wp.float64],
):
    """Embed planar floating states in spatial coordinates.

    Args:
        q: Planar configurations with yaw and position first.
        v: Planar velocities with angular velocity first.
        configuration: Zeroed spatial configurations with scalar last quaternions.
        velocity: Zeroed spatial velocities with six base components.

    Returns:
        None. Writes one spatial configuration and velocity per thread.
    """
    e = wp.tid()
    half = q[e, 0] * wp.float64(0.5)
    configuration[e, 2] = wp.sin(half)
    configuration[e, 3] = wp.cos(half)
    configuration[e, 4] = q[e, 1]
    configuration[e, 5] = q[e, 2]
    for i in range(3, q.shape[1]):
        configuration[e, i + 4] = q[e, i]
    for i in range(v.shape[1]):
        velocity[e, _spatial_column(i)] = v[e, i]


@wp.kernel
def planar_project_terms_kernel(
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    # Outputs
    out_inertia: wp.array3d[wp.float64],
    out_bias: wp.array2d[wp.float64],
    out_gravity: wp.array2d[wp.float64],
):
    """Extract planar inertia and forces from a floating spatial batch.

    Args:
        inertia: Spatial inertia matrices.
        bias: Spatial velocity bias vectors.
        gravity: Spatial gravity vectors.
        out_inertia: Planar inertia matrices to fill.
        out_bias: Planar velocity bias vectors to fill.
        out_gravity: Planar gravity vectors to fill.

    Returns:
        None. Writes one row of the planar dynamics terms per thread.
    """
    e, i = wp.tid()
    row = _spatial_column(i)
    out_bias[e, i] = bias[e, row]
    out_gravity[e, i] = gravity[e, row]
    for j in range(out_bias.shape[1]):
        out_inertia[e, i, j] = inertia[e, row, _spatial_column(j)]


def launch_planar_lift_base(q, v):
    """Allocate and record the spatial state of a planar floating batch.

    Args:
        q: Planar configurations including base yaw and position.
        v: Planar generalized velocities including base motion.

    Returns:
        Spatial configurations and velocities with gradient storage.
    """
    n, d = q.shape
    config = wp.zeros((n, d + 4), dtype=wp.float64, device=q.device, requires_grad=True)
    velocity = wp.zeros(
        (n, d + 3), dtype=wp.float64, device=q.device, requires_grad=True
    )
    wp.launch(
        planar_lift_base_kernel,
        n,
        inputs=[q, v],
        outputs=[config, velocity],
        device=q.device,
    )
    return config, velocity


def launch_planar_project_terms(inertia, bias, gravity):
    """Return the planar floating dynamics terms on the same tape.

    Args:
        inertia: Spatial inertia matrices.
        bias: Spatial velocity bias vectors.
        gravity: Spatial gravity vectors.

    Returns:
        Planar inertia, velocity bias and gravity arrays in that order.
    """
    n, d = bias.shape
    d -= 3
    outputs = tuple(
        wp.empty(shape, dtype=wp.float64, device=bias.device, requires_grad=True)
        for shape in ((n, d, d), (n, d), (n, d))
    )
    wp.launch(
        planar_project_terms_kernel,
        (n, d),
        inputs=[inertia, bias, gravity],
        outputs=list(outputs),
        device=bias.device,
    )
    return outputs


@wp.kernel
def planar_project_samples_kernel(
    q: wp.array2d[wp.float64],
    angle_map: wp.array2d[wp.float64],
    eps: wp.float64,
    transforms: wp.array4d[wp.float64],
    spatial_jacobians: wp.array4d[wp.float64],
    # Outputs
    poses: wp.array3d[wp.float64],
    jacobians: wp.array4d[wp.float64],
):
    """Extract planar poses and Jacobians from spatial samples.

    Args:
        q: Planar configurations, including base coordinates if floating.
        angle_map: Fixed base curvature weights and yaw offsets, or None if floating.
        eps: Threshold for the floating base principal angle near zero.
        transforms: Spatial homogeneous transforms at the sample points.
        spatial_jacobians: Spatial inertial Jacobians at the sample points.
        poses: Planar pose output in angle, x, y order.
        jacobians: Planar inertial Jacobian output in velocity order.

    Returns:
        None. Writes the pose and Jacobian of one sample per thread.
    """
    e, s = wp.tid()
    floating = angle_map.shape[0] == 0
    angle = wp.float64(0.0)
    if floating:
        # The JAX floating base composition extracts the principal angle.
        theta = wp.atan2(transforms[e, s, 1, 0], transforms[e, s, 0, 0])
        if wp.abs(theta) >= eps:
            angle = theta
    else:
        # A fixed base accumulates curvature, including complete revolutions.
        angle = angle_map[s, q.shape[1]]
        for i in range(q.shape[1]):
            angle += angle_map[s, i] * q[e, i]
    poses[e, s, 0] = angle
    poses[e, s, 1] = transforms[e, s, 0, 3]
    poses[e, s, 2] = transforms[e, s, 1, 3]
    for i in range(jacobians.shape[3]):
        source = _spatial_column(i) if floating else i
        for k in range(3):
            jacobians[e, s, k, i] = spatial_jacobians[e, s, k + 2, source]


def planar_angle_map(model, samples, device):
    """Compute angle weights for the fixed base pose convention.

    Args:
        model: Planar PCS model with active curvature indices.
        samples: Reference distances from the base in meters.
        device: Warp device for the coefficient array.

    Returns:
        Per sample curvature weights and yaw offset, or None for floating bases.
    """
    if model.floating_base:
        return None
    lengths = np.asarray(model.L)
    starts = np.asarray(model.L_cum)[:-1]
    distances = np.clip(samples[:, None] - starts, 0.0, lengths)
    angles = np.zeros((len(samples), model.num_coordinates + 1))
    angles[:, -1] = distances @ np.asarray(model.xi_ref).reshape(-1, 3)[:, 0]
    angles[:, -1] += float(model.fixed_base_pose[0])
    indices = np.asarray(model.active_strain_indices)[:, 0]
    active = indices >= 0
    angles[:, indices[active]] = (
        distances[:, active] * np.asarray(model.active_strain_scales)[active, 0]
    )
    return array(angles, device)


def launch_planar_project_samples(q, angle_map, eps, transforms, spatial_jacobians):
    """Return planar poses and inertial Jacobians on the same tape.

    Args:
        q: Planar configurations for the recorded batch.
        angle_map: Fixed base curvature weights and yaw offsets, or None if floating.
        eps: Threshold for the principal angle near zero.
        transforms: Sampled homogeneous transforms.
        spatial_jacobians: Spatial inertial Jacobians or None for poses alone.

    Returns:
        Planar poses and inertial Jacobians with gradient storage.
    """
    n, s = transforms.shape[:2]
    poses = wp.empty((n, s, 3), dtype=wp.float64, device=q.device, requires_grad=True)
    jacobians = None
    if spatial_jacobians is not None:
        jacobians = wp.empty(
            (n, s, 3, q.shape[1]), dtype=wp.float64, device=q.device, requires_grad=True
        )
    wp.launch(
        planar_project_samples_kernel,
        (n, s),
        inputs=[q, angle_map, wp.float64(eps), transforms, spatial_jacobians],
        outputs=[poses, jacobians],
        device=q.device,
    )
    return poses, jacobians
