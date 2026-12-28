import numpy as np

from robots.g1.body import G1Body


def test_model_has_29_joints_and_motors():
    body = G1Body()
    assert len(body.joint_names) == 29
    assert body.model.nu == 29
    assert np.all(body.joint_low < body.joint_high)
    assert np.all(body.torque_high > 0)


def test_oversized_angle_command_is_clipped_to_the_joint_range():
    body = G1Body()
    body.reset(seed=1)
    knee = body.joint_names.index("left_knee_joint")
    requested = body.stand_joints.copy()
    requested[knee] = body.joint_high[knee] + 3.0
    clipped = body.clip_targets(requested)
    assert clipped[knee] == body.joint_high[knee]

    body.apply_targets(requested)
    for _ in range(200):
        body.apply_targets(requested)
        body.step_physics(1)
    angle = body.joint_positions()[knee]
    assert angle <= body.joint_high[knee] + 1e-3
    assert angle < body.joint_high[knee] + 3.0 - 1.0


def test_oversized_torque_command_does_not_reach_the_joint():
    body = G1Body()
    body.reset(seed=2)
    knee = body.joint_names.index("left_knee_joint")
    limit = body.torque_high[knee]
    raw = np.zeros(29)
    raw[knee] = limit + 500.0
    clipped = body.clip_torque(raw)
    assert clipped[knee] == limit

    body.apply_raw_torque(raw)
    body.step_physics(1)
    force = body.actuator_force()[knee]
    assert abs(force) <= limit + 1e-4
