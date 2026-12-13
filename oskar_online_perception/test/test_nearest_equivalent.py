import numpy as np

from oskar_online_perception.scan_controller_node import nearest_equivalent


def test_wrapping_joints_move_to_the_reference_turn():
    reference = np.array([-6.0, -6.2, 1.5, 0.0, 6.0, 0.0])
    solution = np.array([0.3, 0.1, 1.4, 0.1, -0.2, 0.0])
    out = nearest_equivalent(solution, reference)
    assert np.allclose(out, [0.3 - 2 * np.pi, 0.1 - 2 * np.pi, 1.4, 0.1, -0.2 + 2 * np.pi, 0.0])


def test_elbow_and_limits_are_kept():
    reference = np.array([0.0, 0.0, -3.0, 0.0, 0.0, 0.0])
    solution = np.array([0.0, 0.0, 3.0, 0.0, 0.0, 6.2])
    out = nearest_equivalent(solution, reference)
    assert out[2] == 3.0
    assert out[5] == 6.2 - 2 * np.pi


def test_a_shift_past_the_limit_is_not_made():
    out = nearest_equivalent(np.array([0.0, -0.2, 0.0, 0.0, 0.0, 0.0]),
                             np.array([0.0, -6.2, 0.0, 0.0, 0.0, 0.0]))
    assert out[1] == -0.2
