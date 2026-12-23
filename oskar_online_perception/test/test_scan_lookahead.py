from unittest.mock import MagicMock

import numpy as np
import rclpy
import rclpy.parameter
from moveit_msgs.msg import ContactInformation
from moveit_msgs.srv import GetStateValidity

from oskar_online_perception.scan_controller_node import ScanControllerNode


def _result(*pairs):
    response = GetStateValidity.Response(valid=not pairs)
    for body, kind in pairs:
        response.contacts.append(ContactInformation(
            contact_body_1=body, body_type_1=kind,
            contact_body_2='forearm_link', body_type_2=ContactInformation.ROBOT_LINK))
    future = MagicMock()
    future.result.return_value = response
    return future


def _scanning(node):
    events = []
    node._publish_event = events.append
    node.trajectory = [np.zeros(6) + 0.001 * i for i in range(100)]
    node.tree_id = 1
    node.scan_token = 5
    node.goal_handle = MagicMock()
    return events


def test_wood_ahead_ends_the_scan_and_cancels_the_goal():
    rclpy.init()
    node = ScanControllerNode()
    try:
        events = _scanning(node)
        handle = node.goal_handle
        node._on_checked(_result(('<octomap>', ContactInformation.WORLD_OBJECT)), 40, 5)
        assert events == ['scan_finished 1']
        handle.cancel_goal_async.assert_called_once()
        assert node.trajectory is None and node.scan_token == 6
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_self_contact_and_stale_answers_do_not_stop_the_scan():
    rclpy.init()
    node = ScanControllerNode()
    try:
        events = _scanning(node)
        node._on_checked(_result(('base_link', ContactInformation.ROBOT_LINK)), 40, 5)
        node._on_checked(_result(('<octomap>', ContactInformation.WORLD_OBJECT)), 40, 4)
        assert events == [] and node.trajectory is not None
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_lookahead_follows_the_arm_and_checks_the_stretch_ahead():
    rclpy.init()
    node = ScanControllerNode()
    try:
        _scanning(node)
        node.state_client = MagicMock()
        node.joints = node.trajectory[30].copy()
        node._look_ahead()
        assert node.progress == 30
        sent = [c.args[0].robot_state.joint_state.position[0]
                for c in node.state_client.call_async.call_args_list]
        assert sent[0] == 0.030 and abs(sent[-1] - 0.045) < 1e-9
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_stopped_on_the_swing_in_backs_out_before_finishing():
    rclpy.init()
    node = ScanControllerNode()
    try:
        events = _scanning(node)
        sent = []
        node._send = sent.append
        node.swing_from = np.full(6, 0.5)
        node.joints = np.full(6, 0.2)
        node._on_checked(_result(('<octomap>', ContactInformation.WORLD_OBJECT)), 0, 5)
        assert events == [] and node.trajectory is None
        node._tick()
        assert events == [] and np.allclose(sent[-1], 0.5)
        node.joints = np.full(6, 0.47)
        node._tick()
        assert events == ['scan_finished 1'] and node.retract_ticks == 0
    finally:
        node.destroy_node()
        rclpy.shutdown()
