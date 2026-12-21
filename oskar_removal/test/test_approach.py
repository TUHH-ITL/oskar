import numpy as np
import pytest

from oskar_removal.approach import (approach_axis, approach_pose, frame_with_z,
                                     matrix_from_quaternion, quaternion_from_matrix,
                                     tip_to_link)


@pytest.mark.parametrize("axis", [(0, -1, 0), (0, 0, 1), (1, 1, 0), (0.2, -0.9, 0.3)])
def test_frame_is_a_rotation_with_the_requested_z(axis):
    R = frame_with_z(axis)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(R[:, 2], np.array(axis) / np.linalg.norm(axis))


def test_quaternion_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        R = frame_with_z(rng.normal(size=3), rng.normal(size=3))
        assert np.allclose(matrix_from_quaternion(quaternion_from_matrix(R)), R, atol=1e-9)


def test_stand_off_sits_on_the_axis_and_looks_back():
    target = np.array([1.0, 2.0, 1.5])
    axis = np.array([0.0, -1.0, 0.0])
    tip, q = approach_pose(target, axis, 0.1)
    assert np.allclose(tip, [1.0, 1.9, 1.5])
    R = matrix_from_quaternion(q)
    assert np.allclose(R[:, 2], -axis)
    # Roll from the reference: tool +X points up for a horizontal approach.
    assert np.allclose(R[:, 0], [0, 0, 1])


def test_tip_to_link_moves_back_along_tool_z():
    tip, q = approach_pose([0, 0, 0], [0, -1, 0], 0.1)
    link, q_link = tip_to_link(tip, q, 0.13)
    assert np.allclose(link, [0, -0.23, 0])
    assert np.allclose(q_link, q)


def test_axis_falls_back_to_away_from_the_trunk():
    assert np.allclose(approach_axis([1, 0, 2], [0, 0, 0], trunk_xy=(0, 0)), [1, 0, 0])
    assert np.allclose(approach_axis([1, 0, 2], [0, 0, 3]), [0, 0, 1])
    with pytest.raises(ValueError):
        approach_axis([0, 0, 2], [0, 0, 0], trunk_xy=(0, 0))


def test_clearest_axes_turns_away_from_a_branch_in_front():
    from oskar_removal.approach import clearest_axes
    # A branch along X, 0.15 m in front of the flower on the view axis (+Z).
    branch = np.array([[x, 0.0, 0.15] for x in np.linspace(-0.3, 0.3, 61)])
    ranked = clearest_axes([0, 0, 0], [0, 0, 1], branch, 45.0, 15.0, 0.03, 0.4, 0.06)
    best, hits = ranked[0]
    assert hits == 0
    # Away from the branch means tilted about X, towards +-Y.
    assert abs(best[1]) > 0.2 and abs(best[0]) < 1e-9 + abs(best[1])


def test_clearest_axes_keeps_a_free_view_axis():
    from oskar_removal.approach import clearest_axes
    behind = np.array([[0.0, 0.0, -0.1]])
    best, hits = clearest_axes([0, 0, 0], [0, 0, 1], behind, 45.0, 15.0, 0.03, 0.4, 0.06)[0]
    np.testing.assert_allclose(best, [0, 0, 1], atol=1e-9)
    assert hits == 0


def test_along_tool_points_the_candidate_axis_back_at_the_tool():
    from geometry_msgs.msg import PoseStamped
    from oskar_msgs.msg import ThinningCandidate
    from oskar_removal.approach import approach_pose, matrix_from_quaternion
    from oskar_removal.conversions import pose_from, quaternion_of
    from oskar_removal.removal_executor_node import along_tool
    axis = np.array([0.0, 0.6, 0.8])
    tip, q = approach_pose([1.0, 2.0, 3.0], axis, 0.1)
    approach = PoseStamped(pose=pose_from(tip, q))
    turned = along_tool(ThinningCandidate(), approach)
    np.testing.assert_allclose(
        matrix_from_quaternion(quaternion_of(turned.pose.pose))[:, 2], axis, atol=1e-9)
