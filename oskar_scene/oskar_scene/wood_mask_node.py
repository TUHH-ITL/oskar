"""Wood mask from the camera image, by a segmentation model.

Publishes mono8, 255 where the model's wood probability is above threshold,
the depth is finite and the branch is at least min_half_width_m thick, with
the image's header, on the topic sim_wood_mask_node uses for Isaac's labels.
"""

from __future__ import annotations

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

from oskar_scene.filters import thick_wood

MAX_PENDING = 10


class WoodMaskNode(Node):
    def __init__(self):
        super().__init__('wood_mask_node')
        self.declare_parameter('model', 'wood_segformer')
        self.declare_parameter('threshold', 0.5)
        self.declare_parameter('min_half_width_m', 0.003)
        self.declare_parameter('width_scale', 0.5)
        self.declare_parameter('image_topic', '/wrist_cam/left/image_raw')
        self.declare_parameter('depth_topic', '/wrist_cam/left/depth')
        self.declare_parameter('camera_info_topic', '/wrist_cam/left/camera_info')
        self.declare_parameter('mask_topic', '/wrist_cam/left/wood_mask')
        # 0: as fast as the model runs. On the Orin the GPU budget sets it.
        self.declare_parameter('max_rate_hz', 0.0)
        from oskar_detection import load_segmenter

        self._segmenter = load_segmenter(self.get_parameter('model').value)
        self._bridge = CvBridge()
        self._fx = None
        self._images = {}
        self._depths = {}
        # The model is slower than the camera. Callbacks only pair image and
        # depth; the timer runs the model on the newest pair, so a busy model
        # drops whole pairs rather than one half of many.
        self._newest = None
        self._published = 0
        self._last = None
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        self._pub = self.create_publisher(Image, self.get_parameter('mask_topic').value, qos)
        self.create_subscription(CameraInfo, self.get_parameter('camera_info_topic').value,
                                 self._on_info, qos)
        self.create_subscription(Image, self.get_parameter('image_topic').value,
                                 lambda m: self._pair(m, self._images, self._depths, False), qos)
        self.create_subscription(Image, self.get_parameter('depth_topic').value,
                                 lambda m: self._pair(m, self._depths, self._images, True), qos)
        self.create_timer(0.02, self._on_timer)
        self.create_timer(30.0, self._log_rate)

    def _on_info(self, msg):
        self._fx = float(msg.k[0])

    def _pair(self, msg, own, other, is_depth):
        key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        match = other.pop(key, None)
        if match is None:
            own[key] = msg
            while len(own) > MAX_PENDING:
                own.pop(next(iter(own)))
            return
        self._newest = (match, msg) if is_depth else (msg, match)

    def _on_timer(self):
        if self._newest is None:
            return
        rate = float(self.get_parameter('max_rate_hz').value)
        now = self.get_clock().now()
        if rate > 0 and self._last is not None and (now - self._last).nanoseconds < 1e9 / rate:
            return
        pair, self._newest = self._newest, None
        self._last = now
        self._publish(*pair)

    def _log_rate(self):
        self.get_logger().info(f"{self._published} masks in the last 30 s")
        self._published = 0

    def _publish(self, image_msg, depth_msg):
        if self._fx is None or not self._pub.get_subscription_count():
            return
        image = self._bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')
        depth = self._bridge.imgmsg_to_cv2(depth_msg, desired_encoding='32FC1')
        wood = self._segmenter.segment(image) > float(self.get_parameter('threshold').value)
        mask = thick_wood(wood, depth, self._fx,
                          float(self.get_parameter('min_half_width_m').value),
                          float(self.get_parameter('width_scale').value))
        out = self._bridge.cv2_to_imgmsg((mask * 255).astype(np.uint8), encoding='mono8')
        out.header = image_msg.header
        self._pub.publish(out)
        self._published += 1


def main(args=None):
    rclpy.init(args=args)
    node = WoodMaskNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
