import numpy as np

from oskar_removal.removal_executor_node import retrace_trajectory, trail_end


def test_retrace_runs_the_trail_backwards_at_bounded_speed():
    trail = [np.zeros(6), np.full(6, 0.1), np.full(6, 0.3)]
    trajectory = retrace_trajectory(trail, list("abcdef"), speed=0.2)
    assert trajectory.joint_names == list("abcdef")
    np.testing.assert_allclose([p.positions for p in trajectory.points],
                               [np.full(6, 0.1), np.zeros(6)])
    times = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9
             for p in trajectory.points]
    np.testing.assert_allclose(times, [0.5 + 1.0, 0.5 + 1.0 + 0.5])


def test_only_the_newest_part_of_a_long_trail_is_retraced():
    trail = [np.full(6, 0.1 * i) for i in range(11)]
    end = trail_end(trail, 0.25)
    np.testing.assert_allclose(end, trail[-3:])
    assert len(trail_end(trail[:2], 0.25)) == 2
