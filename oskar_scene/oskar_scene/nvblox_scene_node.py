"""Occupied voxels of nvblox's 3D ESDF around the arm, as a PointCloud2.

local_scene_node takes the cloud (map_cloud_topic) in place of its own wood
memory. nvblox must run with esdf_mode 3d for its ESDF service.
"""

from __future__ import annotations

import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from tf2_ros import Buffer, TransformException, TransformListener

from oskar_scene.point_cloud import points_to_cloud

UNOBSERVED = -1000.0


def occupied_points(distances, sizes, origin, voxel, max_distance):
    """Voxel positions whose ESDF distance is observed and at most max_distance.

    distances is the flat x-major grid nvblox returns; sizes its (x, y, z) dims.
    """
    grid = np.asarray(distances, dtype=np.float32).reshape(sizes)
    hit = (grid > UNOBSERVED + 1.0) & (grid <= max_distance)
    return np.argwhere(hit).astype(np.float64) * voxel + np.asarray(origin, dtype=np.float64)


class NvbloxSceneNode(Node):
    def __init__(self):
        super().__init__('nvblox_scene_node')
        self.declare_parameter('service', '/nvblox_node/get_esdf_and_gradient')
        self.declare_parameter('map_frame', 'odom')
        # The box is centred on this frame; it should hold everything the arm reaches.
        self.declare_parameter('center_frame', 'base_link')
        self.declare_parameter('box_size_xyz', [4.0, 4.0, 3.0])
        self.declare_parameter('box_offset_xyz', [0.0, 0.0, 1.0])
        # Distance at or below which a voxel counts as occupied; about half a voxel.
        self.declare_parameter('occupied_distance', 0.03)
        self.declare_parameter('rate_hz', 1.0)
        self.declare_parameter('cloud_topic', '/scene/map_cloud')
        from nvblox_msgs.srv import EsdfAndGradients

        self._request_type = EsdfAndGradients.Request
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._client = self.create_client(
            EsdfAndGradients, self.get_parameter('service').value,
            callback_group=MutuallyExclusiveCallbackGroup())
        self._pub = self.create_publisher(
            PointCloud2, self.get_parameter('cloud_topic').value,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._pending = None
        self.create_timer(1.0 / float(self.get_parameter('rate_hz').value), self._on_timer)

    def _on_timer(self):
        if self._pending is not None and not self._pending.done():
            return
        if not self._client.service_is_ready():
            self.get_logger().warn('nvblox ESDF service not available', throttle_duration_sec=10.0)
            return
        frame = str(self.get_parameter('map_frame').value)
        try:
            t = self._tf_buffer.lookup_transform(
                frame, self.get_parameter('center_frame').value, Time(),
                timeout=Duration(seconds=0.2)).transform.translation
        except TransformException as error:
            self.get_logger().warn(f'no box centre: {error}', throttle_duration_sec=10.0)
            return
        size = np.asarray(self.get_parameter('box_size_xyz').value, dtype=float)
        low = (np.array([t.x, t.y, t.z]) + np.asarray(self.get_parameter('box_offset_xyz').value)
               - size / 2.0)
        request = self._request_type(update_esdf=True, use_aabb=True, frame_id=frame)
        request.aabb_min_m.x, request.aabb_min_m.y, request.aabb_min_m.z = map(float, low)
        request.aabb_size_m.x, request.aabb_size_m.y, request.aabb_size_m.z = map(float, size)
        self._pending = self._client.call_async(request)
        self._pending.add_done_callback(self._on_reply)

    def _on_reply(self, future):
        reply = future.result()
        if reply is None or not reply.success:
            self.get_logger().warn('nvblox ESDF request failed', throttle_duration_sec=10.0)
            return
        grid = reply.esdf_and_gradients
        sizes = tuple(d.size for d in grid.layout.dim[:3])
        origin = (reply.origin_m.x, reply.origin_m.y, reply.origin_m.z)
        points = occupied_points(grid.data, sizes, origin, reply.voxel_size_m,
                                 float(self.get_parameter('occupied_distance').value))
        self._pub.publish(points_to_cloud(points, reply.header.frame_id
                                          or self.get_parameter('map_frame').value,
                                          reply.header.stamp))


def main(args=None):
    rclpy.init(args=args)
    node = NvbloxSceneNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
