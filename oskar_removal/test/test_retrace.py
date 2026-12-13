import numpy as np

from oskar_removal.removal_executor_node import retrace_trajectory


def test_retrace_runs_the_trail_backwards_at_bounded_speed():
    trail = [np.zeros(6), np.full(6, 0.1), np.full(6, 0.3)]
    trajectory = retrace_trajectory(trail, list("abcdef"), speed=0.2)
    assert trajectory.joint_names == list("abcdef")
    np.testing.assert_allclose([p.positions for p in trajectory.points],
                               [np.full(6, 0.1), np.zeros(6)])
    times = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9
             for p in trajectory.points]
    np.testing.assert_allclose(times, [0.5 + 1.0, 0.5 + 1.0 + 0.5])
