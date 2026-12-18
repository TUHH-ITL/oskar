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


def test_turned_stand_off_keeps_distance_and_faces_the_target():
    from oskar_removal.approach import (approach_pose, matrix_from_quaternion,
                                        standoff_turns, turned_about)
    target = np.array([1.0, 2.0, 1.5])
    tip, q = approach_pose(target, (0.0, -1.0, 0.0), 0.2)
    turns = standoff_turns([90.0], [20.0])
    assert len(turns) == 5
    for axis, angle in turns:
        moved, turned = turned_about(tip, q, target, axis, angle)
        assert np.isclose(np.linalg.norm(moved - target), 0.2)
        tool_z = matrix_from_quaternion(turned)[:, 2]
        assert np.allclose(moved + tool_z * 0.2, target)
    moved, _ = turned_about(tip, q, target, (0.0, 0.0, 1.0), np.pi / 2)
    assert np.allclose(moved, tip)


def test_cut_loops_drops_detours_that_came_back():
    from oskar_removal.removal_executor_node import cut_loops
    a, b, c, d = (np.array([x, 0.0]) for x in (0.0, 0.1, 0.2, 0.3))
    # out to c, back to a (a retrace), then out to d along another way
    e = np.array([0.0, 0.1])
    assert [p.tolist() for p in cut_loops([a, b, c, b, a, e], 0.02)] == [a.tolist(), e.tolist()]
    assert len(cut_loops([a, b, c, d], 0.02)) == 4


def test_the_path_back_to_the_start_skips_the_detours():
    from oskar_removal.removal_executor_node import cut_loops
    out_and_back = [np.full(6, 0.01 * i) for i in range(30)] + [np.full(6, 0.01 * i) for i in range(29, 9, -1)]
    detour = [np.full(6, 0.1) + np.eye(6)[0] * 0.01 * i for i in range(1, 20)]
    path = cut_loops(out_and_back + detour, 0.02)
    # Back at 0.10 before the detour; everything out past it is gone.
    assert max(float(np.max(p)) for p in path) < 0.3
    np.testing.assert_allclose(path[0], np.zeros(6))


def test_per_link_padding_overrides_the_common_one():
    from oskar_removal.removal_executor_node import link_paddings
    assert link_paddings(["a", "b"], 0.03, [0.0]) == [("a", 0.03), ("b", 0.03)]
    assert link_paddings(["a", "b"], 0.03, [0.05, 0.0]) == [("a", 0.05)]
    assert link_paddings(["a"], 0.0, [0.0]) == []


def test_long_retrace_times_keep_increasing():
    # 0.1 s steps: the float sum lands just under whole seconds.
    trail = [np.full(6, 0.02 * i) for i in range(2000)]
    trajectory = retrace_trajectory(trail, list("abcdef"), speed=0.2)
    times = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in trajectory.points]
    assert all(p.time_from_start.nanosec < 10**9 for p in trajectory.points)
    assert np.all(np.diff(times) > 0)
