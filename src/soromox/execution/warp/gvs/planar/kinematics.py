"""Prepare direct SE(2) sampling from the complete GVS node chain."""


def prepare_planar_kinematics(recorder, batch_size, operation):
    """Allocate standalone planar node storage for the requested outputs.

    Args:
        recorder: Native planar cell bindings.
        batch_size: Number of configurations.
        operation: Pose, Jacobian or both.

    Returns:
        A reusable launch with per-operation workspace.
    """
    workspace = recorder.prepare_sampling(batch_size, jacobian=operation != "pose")

    def launch(q, s, outputs):
        """Write samples in pose then Jacobian order."""
        nodes = recorder.nodes(workspace, recorder.nominal, q)
        recorder.sample_into(
            nodes,
            (None, None, None),
            s,
            None if operation == "jacobian" else outputs[0],
            None if operation == "pose" else outputs[-1],
        )

    return launch
