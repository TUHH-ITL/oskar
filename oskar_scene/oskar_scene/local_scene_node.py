"""Build a target-carved local octomap from captured PointCloud2 views."""

from __future__ import annotations

import copy
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from moveit_msgs.msg import PlanningScene, PlanningSceneComponents
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from oskar_msgs.msg import PerTreeLandmarks, ThinningCandidate
from rclpy.duration import Duration
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool, String, UInt32
from std_srvs.srv import Empty, Trigger
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformException, TransformListener
from tf2_sensor_msgs.tf2_sensor_msgs import transform_points as transform_cloud_points

from oskar_scene.filters import (
    carve_corridor, carve_spheres, carve_target, clip_range, crop_roi, voxel_downsample)
from oskar_scene.octomap_binary import encode_occupied
from oskar_scene.point_cloud import cloud_to_points, points_to_cloud
from oskar_scene.voxel_votes import VoxelVotes


class LocalSceneNode(Node):
    """Capture a bounded view set and publish filtered views for MoveIt."""

    def __init__(self):
        super().__init__('local_scene_node')
        self.declare_parameter('planning_frame', 'base_link')
        self.declare_parameter('roi_size_xyz', [2.0, 2.0, 2.0])
        self.declare_parameter('carve_margin', 0.02)
        # Cylinder along the target's +Z (its approach axis) cleared as well, so
        # the linear approach is not blocked by the foliage in front of the
        # blossom. Length 0 carves the sphere only.
        self.declare_parameter('corridor_length', 0.0)
        self.declare_parameter('corridor_radius', 0.05)
        # How far the corridor reaches past the target, for the fingertips.
        self.declare_parameter('corridor_behind', 0.0)
        # Mapped objects are soft and not obstacles; 0 keeps them in the scene.
        self.declare_parameter('known_object_radius', 0.0)
        # scene_input direct has no self-filter: points within direct_carve_radius
        # of these links (where they are at build time) are left out.
        self.declare_parameter('direct_carve_links', [''])
        self.declare_parameter('direct_carve_radius', 0.0)
        self.declare_parameter('known_objects_topic', '/orchard/landmark_map')
        # With a wood-only cloud, no points near the target means no obstacles.
        self.declare_parameter('allow_empty_scene', False)
        # Keep the views of earlier targets on the same tree, in the target's
        # (fixed) frame, and add them to each later scene.
        self.declare_parameter('remember_tree_views', False)
        # Keep every incoming view (the tree scan's too) in memory_frame, within
        # memory_radius of the camera, and add them to each scene. The radius must
        # cover the whole tree: the wrist swings ~3 m away on long approaches.
        self.declare_parameter('remember_all_views', False)
        self.declare_parameter('memory_frame', 'map')
        self.declare_parameter('memory_radius', 8.0)
        # Keep a remembered voxel only once this many views saw wood there, and
        # only if at least memory_min_wood_ratio of the views that saw anything
        # there (seen_cloud_topic: the same views, unmasked) saw wood.
        self.declare_parameter('memory_min_views', 1)
        self.declare_parameter('memory_min_wood_ratio', 0.0)
        self.declare_parameter('seen_cloud_topic', '')
        # The platform's pose between stops is not accurate enough to place wood
        # seen at an earlier stop: forget it when a scan starts.
        self.declare_parameter('memory_per_stop', True)
        # A map's occupied points (nvblox_scene_node), used in place of the
        # remembered views; empty keeps the memory.
        self.declare_parameter('map_cloud_topic', '')
        # While the tree is scanned, pass each view to MoveIt's octomap so the
        # sweep can be checked against the wood seen so far.
        self.declare_parameter('live_scan_scene', True)
        self.declare_parameter('scan_event_topic', '/perception/scan_event')
        # The sweep's scene is not carved around targets; drop it when the scan
        # ends so reachability is not judged against wood at the flowers.
        self.declare_parameter('clear_after_scan', True)
        # "updater": publish views to MoveIt's point cloud octomap updater, which
        # ray-traces free space and clears cells at the robot, erasing wood the
        # arm touches or a later view passes. "direct": build the octomap here
        # from exactly the published points and apply it to the planning scene.
        self.declare_parameter('scene_input', 'updater')
        self.declare_parameter('live_apply_interval', 1.0)
        self.declare_parameter('voxel_leaf_size', 0.01)
        self.declare_parameter('min_range', 0.30)
        self.declare_parameter('max_range', 2.50)
        self.declare_parameter('accumulate_views', 3)
        self.declare_parameter('clear_before_capture', True)
        self.declare_parameter('tf_timeout', 1.0)
        self.declare_parameter('scene_update_timeout', 5.0)
        self.declare_parameter('view_publish_interval', 0.10)
        self.declare_parameter('octomap_frame', 'base_link')
        self.declare_parameter('octomap_resolution', 0.02)

        self._lock = threading.RLock()
        self._callbacks = ReentrantCallbackGroup()
        self._arrival_views = []
        self._snapshot = None
        self._target = None
        self._known = (None, np.zeros((0, 3)))
        self._memory = (None, None, np.zeros((0, 3)))  # tree id, frame, points
        self._last_scene = (None, None)  # tree id, views of the last scene built
        self._streamed = []  # (points in memory_frame, is wood)
        self._votes = VoxelVotes(self.get_parameter('voxel_leaf_size').value)
        self._capture_active = False
        self._scanning = False
        self._live_points = []
        self._live_applied = 0.0
        # Orders live applies against the clear when the scan ends.
        self._live_lock = threading.Lock()
        self._live_future = None
        self._snapshot_armed = False
        self._ready = False
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self, spin_thread=False)

        self._filtered_pub = self.create_publisher(PointCloud2, 'filtered_cloud', 10)
        # What a direct scene gave MoveIt; nothing in MoveIt listens to it.
        self._applied_pub = self.create_publisher(PointCloud2, 'applied_cloud', 1)
        self._arrival_ready_pub = self.create_publisher(Bool, 'arrival_ready', 1)
        self._ready_pub = self.create_publisher(Bool, 'ready', 1)
        self._view_count_pub = self.create_publisher(UInt32, 'view_count', 1)
        # With remember_all_views: the remembered wood when a scan ends, for the planner.
        self._wood_pub = self.create_publisher(
            PointCloud2, 'wood_memory',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(
            PointCloud2, 'input_cloud', self._on_cloud, 10,
            callback_group=self._callbacks)
        seen_topic = str(self.get_parameter('seen_cloud_topic').value)
        if seen_topic and self.get_parameter('remember_all_views').value:
            self.create_subscription(
                PointCloud2, seen_topic, lambda cloud: self._stream(cloud, wood=False), 10,
                callback_group=self._callbacks)
        self._map = (None, np.zeros((0, 3)))  # frame, points
        map_topic = str(self.get_parameter('map_cloud_topic').value)
        if map_topic:
            self.create_subscription(
                PointCloud2, map_topic, self._on_map, QoSProfile(
                    depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
                callback_group=self._callbacks)
        self.create_subscription(
            ThinningCandidate, 'target', self._on_target, 10,
            callback_group=self._callbacks)
        self.create_subscription(
            String, self.get_parameter('scan_event_topic').value, self._on_scan_event, 10,
            callback_group=self._callbacks)
        if float(self.get_parameter('known_object_radius').value) > 0.0:
            self.create_subscription(
                PerTreeLandmarks, self.get_parameter('known_objects_topic').value,
                self._on_known_objects, 2, callback_group=self._callbacks)
        self.create_service(
            Trigger, 'begin_arrival_capture', self._begin_capture,
            callback_group=self._callbacks)
        self.create_service(
            Trigger, 'arm_blossom_snapshot', self._arm_snapshot,
            callback_group=self._callbacks)
        self.create_service(
            Trigger, 'build', self._build, callback_group=self._callbacks)
        self.create_service(
            Trigger, 'clear', self._clear, callback_group=self._callbacks)
        # Own group and spare threads: build() waits on these replies while view
        # callbacks keep the other threads busy.
        self._replies = MutuallyExclusiveCallbackGroup()
        self._clear_octomap = self.create_client(
            Empty, '/clear_octomap', callback_group=self._replies)
        self._get_scene = self.create_client(
            GetPlanningScene, '/get_planning_scene', callback_group=self._replies)
        self._apply_scene = self.create_client(
            ApplyPlanningScene, '/apply_planning_scene', callback_group=self._replies)
        self._publish_status()

    def _on_cloud(self, cloud):
        if self.get_parameter('remember_all_views').value:
            self._stream(cloud)
        if self._scanning:
            if self._direct():
                self._add_live(cloud)
            else:
                self._filtered_pub.publish(points_to_cloud(
                    self._clipped(cloud), cloud.header.frame_id, cloud.header.stamp))
        with self._lock:
            if self._snapshot_armed:
                self._snapshot = cloud
                self._snapshot_armed = False
                return
            if self._capture_active and len(self._arrival_views) < self._view_limit():
                self._arrival_views.append(cloud)
                if len(self._arrival_views) == self._view_limit():
                    self._capture_active = False
                self._publish_status()

    def _on_scan_event(self, msg):
        if msg.data.startswith('scan_started'):
            if self.get_parameter('memory_per_stop').value:
                with self._lock:
                    self._streamed = []
                    self._votes = VoxelVotes(self.get_parameter('voxel_leaf_size').value)
                    self._memory = (None, None, np.zeros((0, 3)))
                    self._last_scene = (None, None)
                    self._set_ready(False)
            # The octomap is kept in base_link: what it holds is from the last stop.
            self._call_empty(self._clear_octomap)
            with self._lock:
                self._live_points = []
            self._scanning = bool(self.get_parameter('live_scan_scene').value)
        elif msg.data.startswith(('scan_finished', 'scan_failed')):
            with self._live_lock:
                was_scanning, self._scanning = self._scanning, False
                # A live apply still on its way would land after the clear.
                self._wait_for(self._live_future)
                self._live_future = None
            if was_scanning and self.get_parameter('clear_after_scan').value:
                self._call_empty(self._clear_octomap)
            if self.get_parameter('remember_all_views').value:
                self._publish_wood()

    def _publish_wood(self):
        frame = str(self.get_parameter('memory_frame').value)
        with self._lock:
            if self._streamed:
                self._flush_streamed(frame)
            _, memory_frame, memory = self._memory
        self._wood_pub.publish(points_to_cloud(
            memory, memory_frame or frame, self.get_clock().now().to_msg()))

    def _on_map(self, cloud):
        points = cloud_to_points(cloud)
        with self._lock:
            self._map = (cloud.header.frame_id, points)

    def _uses_map(self):
        return bool(self.get_parameter('map_cloud_topic').value)

    def _on_known_objects(self, msg):
        frame = None
        centers = []
        for tree in msg.per_tree_landmarks:
            frame = frame or tree.frame_id or tree.header.frame_id or msg.header.frame_id
            centers += [(lm.position.x, lm.position.y, lm.position.z) for lm in tree.landmarks]
        with self._lock:
            self._known = (frame, np.array(centers, dtype=np.float64).reshape(-1, 3))

    def _on_target(self, target):
        with self._lock:
            self._target = copy.deepcopy(target)
            self._set_ready(False)

    def _begin_capture(self, _request, response):
        with self._lock:
            self._arrival_views.clear()
            self._snapshot = None
            self._snapshot_armed = False
            self._capture_active = True
            self._set_ready(False)
        if self.get_parameter('clear_before_capture').value:
            self._call_empty(self._clear_octomap)
        response.success = True
        response.message = f'capturing {self._view_limit()} arrival views'
        self._publish_status()
        return response

    def _arm_snapshot(self, _request, response):
        with self._lock:
            if self._target is None:
                response.success = False
                response.message = 'publish a target ThinningCandidate first'
                return response
            self._snapshot_armed = True
        response.success = True
        response.message = 'waiting for one blossom snapshot'
        return response

    def _clear(self, _request, response):
        with self._lock:
            self._arrival_views.clear()
            self._snapshot = None
            self._target = None
            self._capture_active = False
            self._snapshot_armed = False
            self._set_ready(False)
        self._call_empty(self._clear_octomap)
        response.success = True
        response.message = 'scene and captured views cleared'
        self._publish_status()
        return response

    def _build(self, _request, response):
        with self._lock:
            self._set_ready(False)
            views = list(self._arrival_views)
            if self._snapshot is not None:
                views.append(self._snapshot)
            target = copy.deepcopy(self._target)
        incomplete = len(self._arrival_views) < self._view_limit()
        if target is None or not target.pose.header.frame_id:
            response.success = False
            response.message = ('arrival capture is incomplete' if incomplete
                                else 'target ThinningCandidate with a frame is required')
            return response
        try:
            if incomplete:
                raise ValueError('arrival capture is incomplete')
            target_point = self._target_point(target)
            transformed_views = [self._filter_view(cloud, target_point, target) for cloud in views]
            if self._uses_map():
                transformed_views.insert(0, self._recalled_view(views[-1], target_point, target))
            elif (self.get_parameter('remember_tree_views').value
                    or self.get_parameter('remember_all_views').value):
                # Earlier views go first so the current ones ray-trace over them.
                transformed_views.insert(0, self._recalled_view(views[-1], target_point, target))
                if self.get_parameter('remember_all_views').value:
                    self._publish_wood()
                if not self.get_parameter('remember_all_views').value:
                    self._remember(views, target)
            transformed_views = [view for view in transformed_views if len(view[0])]
            if not transformed_views and not self.get_parameter('allow_empty_scene').value:
                raise ValueError('all points were removed by the scene filters')
        except (RuntimeError, TransformException, ValueError) as error:
            return self._fall_back(target, error, response)
        error = None
        for _attempt in range(2):
            try:
                self._publish_scene(transformed_views)
                break
            except RuntimeError as failure:
                error = failure
                self.get_logger().warning(f'scene build failed: {failure}')
        else:
            return self._fall_back(target, error, response)
        self._last_scene = (target.tree_id, transformed_views)
        self._set_ready(True)
        response.success = True
        counts = [len(points) for points, _, _ in transformed_views]
        response.message = (f'published {len(transformed_views)} filtered views, points {counts}'
                            if transformed_views else 'no obstacle points; octomap left empty')
        self.get_logger().info(response.message)
        return response

    def _publish_scene(self, transformed_views):
        if self._direct() and transformed_views:
            points = np.vstack([self._in_frame(points, self._view_header(frame, stamp),
                                               self._octomap_frame())
                                for points, frame, stamp in transformed_views])
            points = self._carve_robot(points)
            if not self._apply_octomap(points, wait=True):
                raise RuntimeError('MoveIt /apply_planning_scene failed')
            self._applied_pub.publish(points_to_cloud(
                points, self._octomap_frame(), transformed_views[-1][2]))
            if not self._wait_for_octomap():
                raise RuntimeError('MoveIt octomap is empty or not ready')
            return
        if not self._call_empty(self._clear_octomap):
            raise RuntimeError('MoveIt /clear_octomap is unavailable')
        if not transformed_views:
            return
        if not self._wait_for_updater():
            raise RuntimeError('MoveIt octomap updater has no cloud subscriber')
        for points, frame_id, stamp in transformed_views:
            self._filtered_pub.publish(points_to_cloud(points, frame_id, stamp))
            time.sleep(float(self.get_parameter('view_publish_interval').value))
        if not self._wait_for_octomap():
            raise RuntimeError('MoveIt octomap is empty or not ready')

    def _carve_robot(self, points):
        radius = float(self.get_parameter('direct_carve_radius').value)
        links = [name for name in self.get_parameter('direct_carve_links').value if name]
        if radius <= 0.0 or not links:
            return points
        centers = []
        for link in links:
            try:
                transform = self._tf_buffer.lookup_transform(
                    self._octomap_frame(), link, Time(),
                    timeout=Duration(seconds=self._tf_timeout()))
            except TransformException as error:
                raise RuntimeError(f'robot not carved: {error}') from error
            t = transform.transform.translation
            centers.append((t.x, t.y, t.z))
        return carve_spheres(points, np.array(centers), radius)

    def _direct(self):
        return self.get_parameter('scene_input').value == 'direct'

    def _octomap_frame(self):
        return str(self.get_parameter('octomap_frame').value)

    @staticmethod
    def _view_header(frame, stamp):
        cloud = PointCloud2()
        cloud.header.frame_id = frame
        cloud.header.stamp = stamp
        return cloud

    def _apply_octomap(self, points, wait):
        """Replace MoveIt's octomap with the voxels holding the points (octomap_frame)."""
        resolution = float(self.get_parameter('octomap_resolution').value)
        scene = PlanningScene(is_diff=True)
        octomap = scene.world.octomap
        octomap.header.frame_id = self._octomap_frame()
        octomap.origin.orientation.w = 1.0
        octomap.octomap.header.frame_id = self._octomap_frame()
        octomap.octomap.binary = True
        octomap.octomap.id = 'OcTree'
        octomap.octomap.resolution = resolution
        octomap.octomap.data = np.frombuffer(
            encode_occupied(points, resolution), dtype=np.int8).tolist()
        if not self._apply_scene.wait_for_service(timeout_sec=self._tf_timeout()):
            self.get_logger().warning('service unavailable: /apply_planning_scene')
            return False
        future = self._apply_scene.call_async(ApplyPlanningScene.Request(scene=scene))
        if not wait:
            return future
        return self._wait_for(future)

    def _wait_for(self, future):
        if future is None:
            return False
        deadline = time.monotonic() + self._scene_update_timeout()
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        return future.done() and future.exception() is None and future.result().success

    def _add_live(self, cloud):
        """Add a scan view to the live octomap; apply it at most every live_apply_interval."""
        try:
            points = self._in_frame(self._clipped(cloud), cloud, self._octomap_frame())
        except TransformException as error:
            self.get_logger().warn(f'scan view not added: {error}', throttle_duration_sec=10.0)
            return
        leaf = float(self.get_parameter('octomap_resolution').value)
        with self._lock:
            self._live_points.append(points)
            now = time.monotonic()
            if now - self._live_applied < float(self.get_parameter('live_apply_interval').value):
                return
            self._live_applied = now
            merged = voxel_downsample(np.vstack(self._live_points), leaf)
            self._live_points = [merged]
        with self._live_lock:
            if self._scanning:
                self._live_future = self._apply_octomap(merged, wait=False) or None
                if self._live_future is not None:
                    self._applied_pub.publish(points_to_cloud(
                        merged, self._octomap_frame(), cloud.header.stamp))

    def _fall_back(self, target, error, response):
        """Republish the last scene built for the same tree; fail if there is none."""
        self._set_ready(False)
        response.success = False
        response.message = str(error)
        tree, views = self._last_scene
        if views is None or tree != target.tree_id:
            self.get_logger().error(str(error))
            return response
        try:
            self._publish_scene(views)
        except RuntimeError as failure:
            self.get_logger().error(f'{error}; previous scene not restored either: {failure}')
            response.message = f'{error}; previous scene not restored: {failure}'
            return response
        self._set_ready(True)
        response.success = True
        response.message = f'{error}; kept the previous scene of tree {tree}'
        self.get_logger().warning(response.message)
        return response

    def _filter_view(self, cloud, target_point, target):
        points = self._in_frame(self._clipped(cloud), cloud, self._planning_frame())
        return self._carve_and_restore(points, cloud, target_point, target)

    def _clipped(self, cloud):
        return clip_range(cloud_to_points(cloud), np.zeros(3),
                          self.get_parameter('min_range').value,
                          self.get_parameter('max_range').value)

    def _in_frame(self, points, cloud, frame):
        transform = self._tf_buffer.lookup_transform(
            frame, cloud.header.frame_id, Time.from_msg(cloud.header.stamp),
            timeout=Duration(seconds=self._tf_timeout()))
        return transform_cloud_points(points, transform.transform)

    def _remember(self, views, target):
        tree, frame = target.tree_id, target.pose.header.frame_id
        with self._lock:
            old_tree, old_frame, memory = self._memory
        if (old_tree, old_frame) != (tree, frame):
            memory = np.zeros((0, 3))
        for cloud in views:
            memory = np.vstack([memory, self._in_frame(self._clipped(cloud), cloud, frame)])
        memory = voxel_downsample(memory, self.get_parameter('voxel_leaf_size').value)
        with self._lock:
            self._memory = (tree, frame, memory)

    def _stream(self, cloud, wood=True):
        frame = str(self.get_parameter('memory_frame').value)
        try:
            transform = self._tf_buffer.lookup_transform(
                frame, cloud.header.frame_id, Time.from_msg(cloud.header.stamp),
                timeout=Duration(seconds=self._tf_timeout()))
        except TransformException as error:
            self.get_logger().warn(f'view not remembered: {error}', throttle_duration_sec=10.0)
            return
        points = transform_cloud_points(self._clipped(cloud), transform.transform)
        camera = np.array([transform.transform.translation.x, transform.transform.translation.y,
                           transform.transform.translation.z])
        with self._lock:
            self._streamed.append((points, wood))
            if len(self._streamed) < 20:
                return
            self._flush_streamed(frame, camera)

    def _flush_streamed(self, frame, camera=None):
        """Fold the buffered views into the votes; call with the lock held."""
        for points, wood in self._streamed:
            self._votes.add(points, wood)
        self._streamed = []
        if camera is not None:
            self._votes.keep_within(camera, float(self.get_parameter('memory_radius').value))
        self._memory = (None, frame, self._votes.points(
            int(self.get_parameter('memory_min_views').value),
            float(self.get_parameter('memory_min_wood_ratio').value)))

    def _recalled_view(self, cloud, target_point, target):
        """Remembered points, as if seen from the cloud's camera."""
        with self._lock:
            if self._uses_map():
                tree, (frame, memory) = None, self._map
            else:
                if self._streamed:
                    self._flush_streamed(str(self.get_parameter('memory_frame').value))
                tree, frame, memory = self._memory
        if self._uses_map() or self.get_parameter('remember_all_views').value:
            tree = target.tree_id
            frame = frame or str(self.get_parameter('memory_frame').value)
            if frame != target.pose.header.frame_id:
                transform = self._tf_buffer.lookup_transform(
                    target.pose.header.frame_id, frame, Time.from_msg(cloud.header.stamp),
                    timeout=Duration(seconds=self._tf_timeout()))
                memory = transform_cloud_points(memory, transform.transform)
                frame = target.pose.header.frame_id
        if tree != target.tree_id or frame != target.pose.header.frame_id or not len(memory):
            return np.zeros((0, 3)), cloud.header.frame_id, cloud.header.stamp
        transform = self._tf_buffer.lookup_transform(
            self._planning_frame(), frame, Time.from_msg(cloud.header.stamp),
            timeout=Duration(seconds=self._tf_timeout()))
        points = transform_cloud_points(memory, transform.transform)
        return self._carve_and_restore(points, cloud, target_point, target)

    def _carve_and_restore(self, transformed, cloud, target_point, target):
        transformed = crop_roi(transformed, target_point, self.get_parameter('roi_size_xyz').value)
        transformed = carve_target(transformed, target_point, target.diameter,
                                   self.get_parameter('carve_margin').value)
        transformed = carve_corridor(
            transformed, target_point, self._target_axis(target),
            float(self.get_parameter('corridor_length').value),
            float(self.get_parameter('corridor_radius').value),
            float(self.get_parameter('corridor_behind').value))
        transformed = self._carve_known(transformed, cloud.header.stamp)
        transformed = voxel_downsample(transformed, self.get_parameter('voxel_leaf_size').value)
        # MoveIt needs the original sensor frame/stamp to ray-trace free space correctly.
        inverse = self._tf_buffer.lookup_transform(
            cloud.header.frame_id, self._planning_frame(),
            Time.from_msg(cloud.header.stamp),
            timeout=Duration(seconds=self._tf_timeout()))
        restored = transform_cloud_points(transformed, inverse.transform)
        return restored, cloud.header.frame_id, cloud.header.stamp

    def _carve_known(self, points, stamp):
        radius = float(self.get_parameter('known_object_radius').value)
        with self._lock:
            frame, centers = self._known
        if radius <= 0.0 or frame is None or not len(centers):
            return points
        try:
            transform = self._tf_buffer.lookup_transform(
                self._planning_frame(), frame, Time.from_msg(stamp),
                timeout=Duration(seconds=self._tf_timeout()))
        except TransformException as error:
            self.get_logger().warn(f'mapped objects stay in the scene: {error}',
                                   throttle_duration_sec=10.0)
            return points
        return carve_spheres(points, transform_cloud_points(centers, transform.transform), radius)

    def _target_point(self, target):
        pose = target.pose
        transform = self._tf_buffer.lookup_transform(
            self._planning_frame(), pose.header.frame_id,
            Time.from_msg(pose.header.stamp),
            timeout=Duration(seconds=self._tf_timeout()))
        point = do_transform_point(PointStamped(
            point=pose.pose.position), transform)
        return np.array([point.point.x, point.point.y, point.point.z], dtype=np.float64)

    def _target_axis(self, target):
        """The target's +Z in the planning frame; zero if it cannot be had."""
        if float(self.get_parameter('corridor_length').value) <= 0.0:
            return np.zeros(3)
        q = target.pose.pose.orientation
        x, y, z, w = q.x, q.y, q.z, q.w
        axis = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        transform = self._tf_buffer.lookup_transform(
            self._planning_frame(), target.pose.header.frame_id,
            Time.from_msg(target.pose.header.stamp),
            timeout=Duration(seconds=self._tf_timeout()))
        r = transform.transform.rotation
        x, y, z, w = r.x, r.y, r.z, r.w
        rotation = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        return rotation @ axis

    def _call_empty(self, client):
        if not client.wait_for_service(timeout_sec=self._tf_timeout()):
            self.get_logger().warning(f'service unavailable: {client.srv_name}')
            return False
        future = client.call_async(Empty.Request())
        deadline = time.monotonic() + self._scene_update_timeout()
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done():
            self.get_logger().warning(f'service timed out: {client.srv_name}')
            return False
        return future.exception() is None

    def _wait_for_updater(self):
        deadline = time.monotonic() + self._scene_update_timeout()
        while time.monotonic() < deadline:
            if self._filtered_pub.get_subscription_count() > 0:
                return True
            time.sleep(0.01)
        return False

    def _wait_for_octomap(self):
        deadline = time.monotonic() + self._scene_update_timeout()
        while time.monotonic() < deadline:
            scene = self._request_planning_scene()
            if scene is not None and self._has_expected_octomap(scene):
                return True
            time.sleep(0.05)
        return False

    def _request_planning_scene(self):
        if not self._get_scene.wait_for_service(timeout_sec=self._tf_timeout()):
            return None
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.OCTOMAP
        future = self._get_scene.call_async(request)
        deadline = time.monotonic() + self._tf_timeout()
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done() or future.exception() is not None:
            return None
        return future.result().scene

    def _has_expected_octomap(self, scene):
        map_with_pose = scene.world.octomap
        octomap = map_with_pose.octomap
        return bool(octomap.data) and (
            map_with_pose.header.frame_id == self.get_parameter('octomap_frame').value
            and abs(octomap.resolution - self.get_parameter('octomap_resolution').value) < 1e-9)

    def _set_ready(self, value):
        self._ready = value
        message = Bool(data=value)
        self._ready_pub.publish(message)

    def _publish_status(self):
        self._arrival_ready_pub.publish(Bool(data=len(self._arrival_views) == self._view_limit()))
        self._view_count_pub.publish(UInt32(data=len(self._arrival_views)))
        self._ready_pub.publish(Bool(data=self._ready))

    def _view_limit(self):
        return int(self.get_parameter('accumulate_views').value)

    def _planning_frame(self):
        return str(self.get_parameter('planning_frame').value)

    def _tf_timeout(self):
        return float(self.get_parameter('tf_timeout').value)

    def _scene_update_timeout(self):
        return float(self.get_parameter('scene_update_timeout').value)


def main(args=None):
    rclpy.init(args=args)
    node = LocalSceneNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
