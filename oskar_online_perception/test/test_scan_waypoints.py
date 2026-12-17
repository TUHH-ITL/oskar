import numpy as np

from oskar_online_perception.scan_controller_node import column_offsets, sweep_waypoints, yawed


def test_one_column_is_one_upward_pass():
    waypoints = sweep_waypoints(0.2, -0.6, 0.0, 1.0, [(0.0, 0.0)], 0.01, np.radians(1.0))
    assert len(waypoints) == 100
    assert np.allclose([w[0] for w in waypoints], 0.2)
    assert waypoints[0][2] == 0.0 and waypoints[-1][2] == 1.0


def test_passes_are_joined_in_small_steps():
    passes = [(offset, 0.0) for offset in column_offsets(3, 0.35)] + [(0.0, 0.7), (0.0, -0.7)]
    waypoints = np.array(sweep_waypoints(0.0, -0.6, 0.0, 1.0, passes, 0.01, np.radians(1.0)))
    steps = np.abs(np.diff(waypoints, axis=0))
    assert steps[:, :3].max() <= 0.0102
    assert steps[:, 3].max() <= np.radians(1.0) + 1e-9


def test_the_middle_column_comes_first():
    assert column_offsets(3, 0.35)[0] == 0.0


def test_yaw_keeps_the_image_right_vector_horizontal():
    rotation = np.column_stack([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    turned = yawed(rotation, np.radians(40.0))
    assert abs(turned[2, 0]) < 1e-12
    assert np.allclose(turned[:, 2], [-np.sin(np.radians(40.0)), np.cos(np.radians(40.0)), 0.0])
