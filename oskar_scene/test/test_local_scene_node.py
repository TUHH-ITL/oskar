from unittest.mock import patch

import numpy as np
import rclpy
import rclpy.parameter
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point, PointStamped, TransformStamped
from moveit_msgs.msg import PlanningScene
from oskar_msgs.msg import ThinningCandidate
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from std_srvs.srv import Trigger

from oskar_scene.filters import carve_target, clip_range, crop_roi, voxel_downsample
from oskar_scene.local_scene_node import (
    LocalSceneNode, do_transform_point, transform_cloud_points,
)
from oskar_scene.point_cloud import cloud_to_points, points_to_cloud


def test_octomap_readiness_uses_pose_header_and_checks_payload():
    rclpy.init()
    node = LocalSceneNode()
    try:
        scene = PlanningScene()
        map_with_pose = scene.world.octomap
        octomap = map_with_pose.octomap
        map_with_pose.header.frame_id = 'base_link'
        octomap.resolution = 0.02
        assert not node._has_expected_octomap(scene)
        octomap.data = [1]
        assert node._has_expected_octomap(scene)
        map_with_pose.header.frame_id = ''
        octomap.header.frame_id = 'base_link'
        assert not node._has_expected_octomap(scene)
        map_with_pose.header.frame_id = 'wrong_frame'
        assert not node._has_expected_octomap(scene)
        map_with_pose.header.frame_id = 'base_link'
        octomap.resolution = 0.05
        assert not node._has_expected_octomap(scene)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_range_rejection_precedes_transform_and_preserves_sensor_header():
    rclpy.init()
    node = LocalSceneNode()
    try:
        transform = TransformStamped()
        transform.header.frame_id = 'base_link'
        transform.child_frame_id = 'fixture_sensor'
        transform.transform.translation.x = 10.0
        transform.transform.rotation.z = np.sqrt(0.5)
        transform.transform.rotation.w = np.sqrt(0.5)
        node._tf_buffer.set_transform_static(transform, 'test')
        stamp = Time(sec=42, nanosec=123)
        cloud = points_to_cloud(
            [[0.1, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            'fixture_sensor', stamp)
        target = ThinningCandidate(diameter=0.1)

        with patch('oskar_scene.local_scene_node.transform_cloud_points',
               wraps=transform_cloud_points) as point_transform:
            points, frame, result_stamp = node._filter_view(
                cloud, np.array([10.0, 1.5, 0.0]), target)

        np.testing.assert_allclose(points, [[1.0, 0.0, 0.0]], atol=1e-12)
        assert point_transform.call_count == 2
        assert point_transform.call_args_list[0].args[0].shape == (1, 3)
        assert frame == 'fixture_sensor'
        assert result_stamp == stamp
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_bulk_filter_matches_pointwise_tf_and_handles_empty_cloud():
    rclpy.init()
    node = LocalSceneNode()
    try:
        transform = TransformStamped()
        transform.header.frame_id = 'base_link'
        transform.child_frame_id = 'fixture_sensor'
        transform.transform.translation.x = 0.3
        transform.transform.translation.y = -0.2
        transform.transform.translation.z = 0.1
        transform.transform.rotation.x = 0.2
        transform.transform.rotation.y = -0.3
        transform.transform.rotation.z = 0.4
        transform.transform.rotation.w = np.sqrt(0.71)
        node._tf_buffer.set_transform_static(transform, 'test')
        stamp = Time(sec=42, nanosec=123)
        source = np.random.default_rng(42).uniform(-1.5, 1.5, (300, 3))
        cloud = points_to_cloud(source, 'fixture_sensor', stamp)
        target_point = np.array([0.0, 0.0, 1.0])
        target = ThinningCandidate(diameter=0.1)

        source = clip_range(cloud_to_points(cloud), np.zeros(3), 0.3, 2.5)
        expected = []
        for coordinates in source:
            transformed = do_transform_point(PointStamped(point=Point(
                x=float(coordinates[0]), y=float(coordinates[1]),
                z=float(coordinates[2]))), transform)
            expected.append([transformed.point.x, transformed.point.y, transformed.point.z])
        expected = crop_roi(np.array(expected), target_point, [2.0, 2.0, 2.0])
        expected = carve_target(expected, target_point, target.diameter, 0.02)
        expected = voxel_downsample(expected, 0.01)

        result, frame, result_stamp = node._filter_view(cloud, target_point, target)
        np.testing.assert_allclose(
            transform_cloud_points(result, transform.transform), expected, atol=1e-12)
        assert len(result) > 0
        assert frame == cloud.header.frame_id
        assert result_stamp == stamp

        empty = points_to_cloud(np.empty((0, 3)), 'fixture_sensor', stamp)
        result, frame, result_stamp = node._filter_view(empty, target_point, target)
        assert result.shape == (0, 3)
        assert frame == 'fixture_sensor'
        assert result_stamp == stamp
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_capture_limit_and_incomplete_build_clear_readiness():
    rclpy.init()
    node = LocalSceneNode()
    try:
        node._call_empty = lambda _client: True
        assert node._begin_capture(Trigger.Request(), Trigger.Response()).success

        for _ in range(4):
            node._on_cloud(PointCloud2())
        assert len(node._arrival_views) == 3
        assert not node._capture_active

        assert node._begin_capture(Trigger.Request(), Trigger.Response()).success
        assert len(node._arrival_views) == 0
        node._set_ready(True)
        node._on_cloud(PointCloud2())
        response = node._build(Trigger.Request(), Trigger.Response())
        assert not response.success
        assert 'incomplete' in response.message
        assert not node._ready
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_build_fails_closed_when_moveit_clear_is_unavailable():
    rclpy.init()
    node = LocalSceneNode()
    try:
        class UnavailableService:
            srv_name = '/clear_octomap'

            def wait_for_service(self, timeout_sec):
                return False

        node._arrival_views = [PointCloud2() for _ in range(node._view_limit())]
        node._target = ThinningCandidate()
        node._target.pose.header.frame_id = 'base_link'
        node._clear_octomap = UnavailableService()
        with patch.object(node, '_target_point', return_value=np.zeros(3)), \
                patch.object(node, '_filter_view', return_value=(
                    np.array([[1.0, 0.0, 0.0]]), 'fixture_sensor', Time(sec=1))):
            response = node._build(Trigger.Request(), Trigger.Response())
        assert not response.success and response.message == 'MoveIt /clear_octomap is unavailable'
        assert not node._ready
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_build_fails_closed_when_moveit_scene_is_unavailable():
    rclpy.init()
    node = LocalSceneNode()
    try:
        class UnavailableService:
            srv_name = '/get_planning_scene'

            def wait_for_service(self, timeout_sec):
                return False

        node._arrival_views = [PointCloud2() for _ in range(node._view_limit())]
        node._target = ThinningCandidate()
        node._target.pose.header.frame_id = 'base_link'
        node._call_empty = lambda _client: True
        node._get_scene = UnavailableService()
        node._wait_for_updater = lambda: True
        node._tf_timeout = lambda: 0.01
        node._scene_update_timeout = lambda: 0.05
        with patch.object(node, '_target_point', return_value=np.zeros(3)), \
                patch.object(node, '_filter_view', return_value=(
                    np.array([[1.0, 0.0, 0.0]]), 'fixture_sensor', Time(sec=1))):
            response = node._build(Trigger.Request(), Trigger.Response())
        assert not response.success and response.message == 'MoveIt octomap is empty or not ready'
        assert not node._ready
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_build_fails_closed_when_updater_subscriber_is_missing():
    rclpy.init()
    node = LocalSceneNode()
    try:
        node._arrival_views = [PointCloud2() for _ in range(node._view_limit())]
        node._target = ThinningCandidate()
        node._target.pose.header.frame_id = 'base_link'
        node._call_empty = lambda _client: True
        node._wait_for_updater = lambda: False
        with patch.object(node, '_target_point', return_value=np.zeros(3)), \
                patch.object(node, '_filter_view', return_value=(
                    np.array([[1.0, 0.0, 0.0]]), 'fixture_sensor', Time(sec=1))):
            response = node._build(Trigger.Request(), Trigger.Response())
        assert not response.success
        assert response.message == 'MoveIt octomap updater has no cloud subscriber'
        assert not node._ready
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_build_fails_closed_when_octomap_update_times_out():
    rclpy.init()
    node = LocalSceneNode()
    try:
        requests = []
        node._arrival_views = [PointCloud2() for _ in range(node._view_limit())]
        node._target = ThinningCandidate()
        node._target.pose.header.frame_id = 'base_link'
        node._call_empty = lambda _client: True
        node._wait_for_updater = lambda: True
        node._tf_timeout = lambda: 0.01
        node._scene_update_timeout = lambda: 0.05
        node._request_planning_scene = lambda: requests.append(True) or PlanningScene()
        with patch.object(node, '_target_point', return_value=np.zeros(3)), \
                patch.object(node, '_filter_view', return_value=(
                    np.array([[1.0, 0.0, 0.0]]), 'fixture_sensor', Time(sec=1))):
            response = node._build(Trigger.Request(), Trigger.Response())
        assert not response.success
        assert response.message == 'MoveIt octomap is empty or not ready'
        assert requests and not node._ready
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_target_snapshot_and_clear_reset_cached_views():
    rclpy.init()
    node = LocalSceneNode()
    try:
        node._call_empty = lambda _client: True
        assert not node._arm_snapshot(Trigger.Request(), Trigger.Response()).success
        node._begin_capture(Trigger.Request(), Trigger.Response())
        for _ in range(3):
            node._on_cloud(PointCloud2())
        assert not node._build(Trigger.Request(), Trigger.Response()).success

        target = ThinningCandidate()
        target.pose.header.frame_id = 'base_link'
        node._on_target(target)
        assert node._arm_snapshot(Trigger.Request(), Trigger.Response()).success
        snapshot = PointCloud2()
        snapshot.header.frame_id = 'fixture_sensor'
        node._on_cloud(snapshot)
        node._on_cloud(PointCloud2())
        assert node._snapshot.header.frame_id == 'fixture_sensor'
        assert len(node._arrival_views) == 3

        node._set_ready(True)
        node._on_target(target)
        assert not node._ready
        assert node._clear(Trigger.Request(), Trigger.Response()).success
        assert not node._arrival_views
        assert node._snapshot is None
        assert node._target is None
        assert not node._ready
    finally:
        node.destroy_node()
        rclpy.shutdown()

def _static(node, parent, child, x):
    transform = TransformStamped()
    transform.header.frame_id = parent
    transform.child_frame_id = child
    transform.transform.translation.x = x
    transform.transform.rotation.w = 1.0
    node._tf_buffer.set_transform_static(transform, 'test')


def test_remembered_views_stay_in_the_map_and_belong_to_one_tree():
    rclpy.init()
    node = LocalSceneNode()
    try:
        _static(node, 'map', 'base_link', 0.0)
        _static(node, 'base_link', 'fixture_sensor', 0.0)
        stamp = Time(sec=42)
        target = ThinningCandidate(tree_id=3, diameter=0.01)
        target.pose.header.frame_id = 'map'
        node._remember([points_to_cloud([[1.0, 0.0, 0.0]], 'fixture_sensor', stamp)], target)

        # The base moves 0.4 m along +x; the remembered point stays where it was in the map.
        _static(node, 'map', 'base_link', 0.4)
        cloud = points_to_cloud(np.empty((0, 3)), 'fixture_sensor', stamp)
        points, frame, _ = node._recalled_view(cloud, np.array([0.0, 0.0, 0.0]), target)
        np.testing.assert_allclose(points, [[0.6, 0.0, 0.0]], atol=1e-9)
        assert frame == 'fixture_sensor'

        other_tree = ThinningCandidate(tree_id=4, diameter=0.01)
        other_tree.pose.header.frame_id = 'map'
        points, _, _ = node._recalled_view(cloud, np.zeros(3), other_tree)
        assert points.shape == (0, 3)
        node._remember([cloud], other_tree)
        points, _, _ = node._recalled_view(cloud, np.zeros(3), target)
        assert points.shape == (0, 3)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_streamed_views_are_recalled_for_any_tree_and_pruned_by_radius():
    rclpy.init()
    node = LocalSceneNode()
    try:
        node.set_parameters([rclpy.parameter.Parameter('remember_all_views', value=True),
                             rclpy.parameter.Parameter('memory_radius', value=2.0),
                             rclpy.parameter.Parameter('min_range', value=0.0)])
        _static(node, 'map', 'base_link', 0.0)
        _static(node, 'base_link', 'fixture_sensor', 0.0)
        stamp = Time(sec=42)
        for _ in range(20):
            node._on_cloud(points_to_cloud([[0.5, 0.0, 0.0], [0.0, 2.4, 0.0]],
                                           'fixture_sensor', stamp))
        target = ThinningCandidate(tree_id=7, diameter=0.01)
        target.pose.header.frame_id = 'map'
        cloud = points_to_cloud(np.empty((0, 3)), 'fixture_sensor', stamp)
        points, _, _ = node._recalled_view(cloud, np.zeros(3), target)
        # Remembered as voxel centres.
        np.testing.assert_allclose(points, [[0.5, 0.0, 0.0]], atol=0.005 + 1e-9)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_a_map_cloud_replaces_the_memory_for_any_tree():
    rclpy.init()
    node = LocalSceneNode()
    try:
        node.set_parameters([rclpy.parameter.Parameter('map_cloud_topic', value='/scene/map_cloud')])
        _static(node, 'odom', 'base_link', 0.4)
        _static(node, 'base_link', 'fixture_sensor', 0.0)
        stamp = Time(sec=42)
        node._on_map(points_to_cloud([[1.0, 0.0, 0.0]], 'odom', stamp))
        # Views streamed to the memory are not what a map scene recalls.
        node._stream(points_to_cloud([[0.0, 0.5, 0.0]], 'fixture_sensor', stamp))
        target = ThinningCandidate(tree_id=9, diameter=0.01)
        target.pose.header.frame_id = 'odom'
        cloud = points_to_cloud(np.empty((0, 3)), 'fixture_sensor', stamp)
        points, frame, _ = node._recalled_view(cloud, np.zeros(3), target)
        np.testing.assert_allclose(points, [[0.6, 0.0, 0.0]], atol=1e-9)
        assert frame == 'fixture_sensor'
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_remembered_wood_needs_repeat_views_and_a_wood_share():
    rclpy.init()
    node = LocalSceneNode()
    try:
        node.set_parameters([rclpy.parameter.Parameter('remember_all_views', value=True),
                             rclpy.parameter.Parameter('min_range', value=0.0),
                             rclpy.parameter.Parameter('memory_min_views', value=3),
                             rclpy.parameter.Parameter('memory_min_wood_ratio', value=0.5)])
        _static(node, 'map', 'base_link', 0.0)
        _static(node, 'base_link', 'fixture_sensor', 0.0)
        stamp = Time(sec=42)
        branch, leaf, flicker = [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]
        for i in range(10):
            # Every view sees all three; the branch is always wood, the leaf
            # in 3 of 10 views, the flicker in 2.
            wood = [branch] + ([leaf] if i < 3 else []) + ([flicker] if i < 2 else [])
            node._on_cloud(points_to_cloud(wood, 'fixture_sensor', stamp))
            node._stream(points_to_cloud([branch, leaf, flicker], 'fixture_sensor', stamp),
                         wood=False)
        target = ThinningCandidate(tree_id=1, diameter=0.01)
        target.pose.header.frame_id = 'map'
        cloud = points_to_cloud(np.empty((0, 3)), 'fixture_sensor', stamp)
        points, _, _ = node._recalled_view(cloud, np.zeros(3), target)
        np.testing.assert_allclose(points, [branch], atol=0.005 + 1e-9)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_failed_build_retries_then_keeps_previous_scene_of_same_tree():
    rclpy.init()
    node = LocalSceneNode()
    try:
        published = []
        node._arrival_views = [PointCloud2() for _ in range(node._view_limit())]
        node._target = ThinningCandidate()
        node._target.pose.header.frame_id = 'base_link'
        node._target.tree_id = 4
        previous = [(np.array([[2.0, 0.0, 0.0]]), 'base_link', Time(sec=0))]
        node._last_scene = (4, previous)

        def publish(views):
            published.append(views)
            if views is not previous:
                raise RuntimeError('MoveIt /clear_octomap is unavailable')
        node._publish_scene = publish
        with patch.object(node, '_target_point', return_value=np.zeros(3)), \
                patch.object(node, '_filter_view', return_value=(
                    np.array([[1.0, 0.0, 0.0]]), 'fixture_sensor', Time(sec=1))):
            response = node._build(Trigger.Request(), Trigger.Response())
        assert response.success and 'kept the previous scene of tree 4' in response.message
        assert len(published) == 3 and published[-1] is previous
        assert node._ready

        node._target.tree_id = 5
        published.clear()
        with patch.object(node, '_target_point', return_value=np.zeros(3)), \
                patch.object(node, '_filter_view', return_value=(
                    np.array([[1.0, 0.0, 0.0]]), 'fixture_sensor', Time(sec=1))):
            response = node._build(Trigger.Request(), Trigger.Response())
        assert not response.success and len(published) == 2
        assert not node._ready
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_incomplete_capture_keeps_previous_scene_and_success_remembers_it():
    rclpy.init()
    node = LocalSceneNode()
    try:
        node._call_empty = lambda _client: True
        node._wait_for_updater = lambda: True
        node._wait_for_octomap = lambda: True
        node._target = ThinningCandidate()
        node._target.pose.header.frame_id = 'base_link'
        node._target.tree_id = 2
        node._arrival_views = [PointCloud2() for _ in range(node._view_limit())]
        with patch.object(node, '_target_point', return_value=np.zeros(3)), \
                patch.object(node, '_filter_view', return_value=(
                    np.array([[1.0, 0.0, 0.0]]), 'fixture_sensor', Time(sec=1))):
            assert node._build(Trigger.Request(), Trigger.Response()).success
        assert node._last_scene[0] == 2

        node._arrival_views = []
        response = node._build(Trigger.Request(), Trigger.Response())
        assert response.success and 'incomplete; kept the previous scene' in response.message
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_scan_start_forgets_earlier_stops_and_streams_views_to_moveit():
    rclpy.init()
    node = LocalSceneNode()
    try:
        node.set_parameters([rclpy.parameter.Parameter('remember_all_views', value=True),
                             rclpy.parameter.Parameter('min_range', value=0.0)])
        _static(node, 'map', 'base_link', 0.0)
        _static(node, 'base_link', 'fixture_sensor', 0.0)
        stamp = Time(sec=42)
        for _ in range(20):
            node._on_cloud(points_to_cloud([[0.5, 0.0, 0.0]], 'fixture_sensor', stamp))
        published = []
        node._filtered_pub.publish = published.append
        with patch.object(node, '_call_empty', return_value=True) as clear:
            node._on_scan_event(String(data='scan_started 1'))
        clear.assert_called_once()
        target = ThinningCandidate(tree_id=1, diameter=0.01)
        target.pose.header.frame_id = 'map'
        empty = points_to_cloud(np.empty((0, 3)), 'fixture_sensor', stamp)
        points, _, _ = node._recalled_view(empty, np.zeros(3), target)
        assert len(points) == 0
        node._on_cloud(points_to_cloud([[0.7, 0.0, 0.0]], 'fixture_sensor', stamp))
        assert len(published) == 1
        assert published[0].header.frame_id == 'fixture_sensor'
        with patch.object(node, '_call_empty', return_value=True) as clear:
            node._on_scan_event(String(data='scan_finished 1'))
        clear.assert_called_once()
        node._on_cloud(points_to_cloud([[0.7, 0.0, 0.0]], 'fixture_sensor', stamp))
        assert len(published) == 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_direct_input_applies_the_views_as_one_octomap_in_its_frame():
    rclpy.init()
    node = LocalSceneNode()
    try:
        node.set_parameters([rclpy.parameter.Parameter('scene_input', value='direct'),
                             rclpy.parameter.Parameter('octomap_frame', value='world')])
        _static(node, 'world', 'fixture_sensor', 1.0)
        applied = []
        with patch.object(node, '_apply_octomap',
                          side_effect=lambda points, wait: applied.append(points) or True), \
                patch.object(node, '_wait_for_octomap', return_value=True), \
                patch.object(node, '_call_empty') as clear:
            node._publish_scene([(np.array([[0.5, 0.0, 0.0]]), 'fixture_sensor', Time(sec=1)),
                                 (np.array([[0.0, 0.2, 0.0]]), 'fixture_sensor', Time(sec=1))])
        clear.assert_not_called()
        np.testing.assert_allclose(applied[0], [[1.5, 0.0, 0.0], [1.0, 0.2, 0.0]])
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_direct_input_leaves_out_the_points_around_the_carved_links():
    rclpy.init()
    node = LocalSceneNode()
    try:
        node.set_parameters([rclpy.parameter.Parameter('scene_input', value='direct'),
                             rclpy.parameter.Parameter('octomap_frame', value='world'),
                             rclpy.parameter.Parameter('direct_carve_links', value=['fixture_tool']),
                             rclpy.parameter.Parameter('direct_carve_radius', value=0.1)])
        _static(node, 'world', 'fixture_sensor', 1.0)
        _static(node, 'world', 'fixture_tool', 1.5)
        applied = []
        with patch.object(node, '_apply_octomap',
                          side_effect=lambda points, wait: applied.append(points) or True), \
                patch.object(node, '_wait_for_octomap', return_value=True):
            node._publish_scene([(np.array([[0.5, 0.0, 0.0], [0.0, 0.2, 0.0]]),
                                  'fixture_sensor', Time(sec=1))])
        np.testing.assert_allclose(applied[0], [[1.0, 0.2, 0.0]])
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_direct_scan_end_clears_only_after_the_last_live_apply_landed():
    rclpy.init()
    node = LocalSceneNode()
    try:
        node.set_parameters([rclpy.parameter.Parameter('scene_input', value='direct'),
                             rclpy.parameter.Parameter('octomap_frame', value='world'),
                             rclpy.parameter.Parameter('min_range', value=0.0)])
        _static(node, 'world', 'fixture_sensor', 0.0)
        order = []

        class Pending:
            def __init__(self):
                self.polls = 0

            def done(self):
                self.polls += 1
                if self.polls == 3:
                    order.append('applied')
                return self.polls >= 3

            def exception(self):
                return None

            def result(self):
                return type('R', (), {'success': True})()

        with patch.object(node, '_call_empty', return_value=True):
            node._on_scan_event(String(data='scan_started 0'))
        with patch.object(node, '_apply_octomap', return_value=Pending()) as apply:
            node._on_cloud(points_to_cloud([[0.5, 0.0, 0.0]], 'fixture_sensor', Time(sec=1)))
        apply.assert_called_once()
        with patch.object(node, '_call_empty', side_effect=lambda client: order.append('cleared')):
            node._on_scan_event(String(data='scan_finished 0'))
        assert order == ['applied', 'cleared']
        with patch.object(node, '_apply_octomap') as apply:
            node._live_applied = 0.0
            node._on_cloud(points_to_cloud([[0.6, 0.0, 0.0]], 'fixture_sensor', Time(sec=2)))
        apply.assert_not_called()
    finally:
        node.destroy_node()
        rclpy.shutdown()
