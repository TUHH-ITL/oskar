"""Depth with every pixel outside a mask set to 0 (invalid), for nvblox.

Pairs depth and mask (mono8) by stamp and republishes the depth with the
camera_info of that stamp, so nvblox maps only the masked obstacles.
"""

from __future__ import annotations

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

MAX_PENDING = 10


def mask_depth(depth, mask):
    """Copy of depth, 0 where mask is 0; a mask of another size is scaled to depth's."""
    if mask.shape[:2] != depth.shape[:2]:
        import cv2

        mask = cv2.resize(mask, (depth.shape[1], depth.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    out = np.array(depth, copy=True)
    out[mask == 0] = 0
    return out


class MaskedDepthNode(Node):
    def __init__(self):
        super().__init__('masked_depth_node')
        self.declare_parameter('depth_topic', '/wrist_cam/left/depth')
        self.declare_parameter('camera_info_topic', '/wrist_cam/left/camera_info')
        self.declare_parameter('mask_topic', '/wrist_cam/left/obstacle_mask')
        self.declare_parameter('masked_depth_topic', '/wrist_cam/left/obstacle_depth')
        self.declare_parameter('masked_camera_info_topic', '/wrist_cam/left/obstacle_depth/camera_info')
        self._bridge = CvBridge()
        self._info = None
        self._depths, self._masks = {}, {}
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        self._pub = self.create_publisher(Image, self.get_parameter('masked_depth_topic').value, qos)
        self._info_pub = self.create_publisher(
            CameraInfo, self.get_parameter('masked_camera_info_topic').value, qos)
        self.create_subscription(CameraInfo, self.get_parameter('camera_info_topic').value,
                                 self._on_info, qos)
        self.create_subscription(Image, self.get_parameter('depth_topic').value,
                                 lambda m: self._pair(m, self._depths, self._masks, True), qos)
        self.create_subscription(Image, self.get_parameter('mask_topic').value,
                                 lambda m: self._pair(m, self._masks, self._depths, False), qos)

    def _on_info(self, msg):
        self._info = msg

    def _pair(self, msg, own, other, is_depth):
        key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        match = other.pop(key, None)
        if match is None:
            own[key] = msg
            while len(own) > MAX_PENDING:
                own.pop(next(iter(own)))
            return
        self._publish(*((msg, match) if is_depth else (match, msg)))

    def _publish(self, depth_msg, mask_msg):
        if self._info is None:
            return
        depth = self._bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        mask = self._bridge.imgmsg_to_cv2(mask_msg, desired_encoding='mono8')
        out = self._bridge.cv2_to_imgmsg(mask_depth(depth, mask), encoding=depth_msg.encoding)
        out.header = depth_msg.header
        info = self._info
        info.header = depth_msg.header
        self._info_pub.publish(info)
        self._pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = MaskedDepthNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
