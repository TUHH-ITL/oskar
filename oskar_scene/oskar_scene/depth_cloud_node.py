"""Turn a depth image into the PointCloud2 the local scene consumes.

The simulated wrist camera publishes depth and camera_info but no cloud; the
real ZED publishes a registered cloud, which goes through oskar_sensing instead.
Publishes only while someone listens, at most max_rate_hz.

With mask_topic set, only pixels where the mask (mono8, same stamp as the depth)
is non-zero become points, e.g. wood only; a depth frame without its mask is
dropped rather than published unfiltered.
"""

from __future__ import annotations

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2

from oskar_scene.filters import depth_to_points, filled_depths, wood_chord_m
from oskar_scene.point_cloud import points_to_cloud


class DepthCloudNode(Node):
    def __init__(self):
        super().__init__('depth_cloud_node')
        self.declare_parameter('depth_topic', '/wrist_cam/left/depth')
        self.declare_parameter('camera_info_topic', '/wrist_cam/left/camera_info')
        self.declare_parameter('cloud_topic', '/scene/input_cloud')
        self.declare_parameter('stride', 4)
        self.declare_parameter('max_range', 2.5)
        self.declare_parameter('max_rate_hz', 5.0)
        self.declare_parameter('mask_topic', '')
        # With a mask: also publish each masked frame unmasked, here.
        self.declare_parameter('seen_cloud_topic', '')
        # Depth frames kept while their mask is on its way.
        self.declare_parameter('max_pending', 30)
        # With a mask: fill round branches behind their seen surface, in steps of
        # wood_fill_step_m up to wood_fill_max_m deep; 0 is off.
        self.declare_parameter('wood_fill_max_m', 0.0)
        self.declare_parameter('wood_fill_step_m', 0.02)
        # Image scale the branch widths are measured at.
        self.declare_parameter('wood_fill_scale', 0.25)

        self._bridge = CvBridge()
        self._info = None
        self._last = None
        self._masks = {}
        self._pending = {}
        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
        self._pub = self.create_publisher(
            PointCloud2, self.get_parameter('cloud_topic').value, qos)
        self.create_subscription(
            CameraInfo, self.get_parameter('camera_info_topic').value, self._on_info, qos)
        self.create_subscription(
            Image, self.get_parameter('depth_topic').value, self._on_depth, qos)
        seen_topic = str(self.get_parameter('seen_cloud_topic').value)
        self._seen_pub = self.create_publisher(PointCloud2, seen_topic, qos) if seen_topic else None
        self._use_mask = bool(self.get_parameter('mask_topic').value)
        if self._use_mask:
            self.create_subscription(
                Image, self.get_parameter('mask_topic').value, self._on_mask, qos)

    def _on_info(self, msg):
        self._info = msg

    @staticmethod
    def _key(msg):
        return (msg.header.stamp.sec, msg.header.stamp.nanosec)

    def _on_mask(self, msg):
        key = self._key(msg)
        if key in self._pending:
            depth = self._pending.pop(key)
            if self._due():
                self._publish(depth, msg)
            return
        self._masks[key] = msg
        while len(self._masks) > 10:
            self._masks.pop(next(iter(self._masks)))

    def _on_depth(self, msg):
        if self._info is None or not self._pub.get_subscription_count():
            return
        if not self._use_mask:
            if self._due():
                self._publish(msg, None)
            return
        # The rate limit applies after pairing: a slow mask source masks
        # frames of its own choosing, which a limit here would often drop.
        mask = self._masks.pop(self._key(msg), None)
        if mask is not None:
            if self._due():
                self._publish(msg, mask)
            return
        self._pending[self._key(msg)] = msg
        while len(self._pending) > int(self.get_parameter('max_pending').value):
            self._pending.pop(next(iter(self._pending)))

    def _due(self):
        now = self.get_clock().now()
        period = 1.0 / float(self.get_parameter('max_rate_hz').value)
        if self._last is not None and (now - self._last).nanoseconds * 1e-9 < period:
            return False
        self._last = now
        return True

    def _publish(self, msg, mask):
        depth = self._bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        if msg.encoding == '16UC1':
            depth = depth.astype(np.float64) / 1000.0
        if mask is not None:
            keep = self._bridge.imgmsg_to_cv2(mask, desired_encoding='mono8') > 0
            if keep.shape != depth.shape:
                self.get_logger().warn(f'mask {keep.shape} does not match depth {depth.shape}',
                                       throttle_duration_sec=10.0)
                return
            if self._seen_pub is not None:
                self._seen_pub.publish(self._cloud(depth, msg))
            depth = np.where(keep, depth, np.nan)
            limit = float(self.get_parameter('wood_fill_max_m').value)
            if limit > 0.0:
                chord = wood_chord_m(keep, depth, self._info.k[0],
                                     float(self.get_parameter('wood_fill_scale').value))
                layers = filled_depths(depth, chord,
                                       float(self.get_parameter('wood_fill_step_m').value), limit)
                self._pub.publish(self._cloud(depth, msg, layers))
                return
        self._pub.publish(self._cloud(depth, msg))

    def _cloud(self, depth, msg, layers=()):
        k = self._info.k
        stride = int(self.get_parameter('stride').value)
        max_range = float(self.get_parameter('max_range').value)
        # Fill only behind surface points that are themselves in range.
        surface = np.where(depth <= max_range, depth, np.nan)
        points = np.vstack([depth_to_points(d, k[0], k[4], k[2], k[5], stride)
                            for d in (surface, *(np.where(np.isfinite(surface), layer, np.nan)
                                                 for layer in layers))])
        return points_to_cloud(points, msg.header.frame_id, msg.header.stamp)


def main(args=None):
    rclpy.init(args=args)
    node = DepthCloudNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
