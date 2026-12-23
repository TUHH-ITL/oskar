"""Wood mask from the simulator's instance segmentation.

Publishes a mono8 image, 255 where the pixel belongs to an instance whose prim
path contains one of wood_patterns, with the segmentation's header. This is
the ground-truth stand-in for the wood segmentation model on the real robot.
Ids 0 and 1 are BACKGROUND and UNLABELLED; the label topic decides.
"""

from __future__ import annotations

import json

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String


def fold_ids(raw: np.ndarray) -> np.ndarray:
    """One integer per pixel; a colour image is folded channel by channel."""
    if raw.ndim == 2:
        return raw.astype(np.uint64)
    flat = np.zeros(raw.shape[:2], dtype=np.uint64)
    for channel in range(raw.shape[2]):
        flat = (flat << np.uint64(8)) | raw[..., channel].astype(np.uint64)
    return flat


def wood_ids(labels: dict, patterns) -> set:
    # The map also carries non-id entries such as time_stamp.
    return {int(key) for key, path in labels.items()
            if str(key).isdigit() and int(key) > 1 and any(p in str(path) for p in patterns)}


class SimWoodMaskNode(Node):
    def __init__(self):
        super().__init__('sim_wood_mask_node')
        self.declare_parameter('instance_topic', '/wrist_cam/left/instance_segmentation')
        self.declare_parameter('label_topic', '/wrist_cam/left/instance_labels')
        self.declare_parameter('mask_topic', '/wrist_cam/left/wood_mask')
        # The orchard's colliders (trellis posts and wires too): only these hold the arm back.
        self.declare_parameter('wood_patterns', ['tree_trunk', 'tree_branches_thick', '/Post_', '/Wire_', '/IrrigationPipe_'])
        self._patterns = list(self.get_parameter('wood_patterns').value)
        self._bridge = CvBridge()
        self._ids = None
        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
        self._pub = self.create_publisher(Image, self.get_parameter('mask_topic').value, qos)
        self.create_subscription(String, self.get_parameter('label_topic').value,
                                 self._on_labels, qos)
        self.create_subscription(Image, self.get_parameter('instance_topic').value,
                                 self._on_instances, qos)

    def _on_labels(self, msg):
        # The map lists only the instances in view, so it changes every frame.
        self._ids = wood_ids(json.loads(msg.data), self._patterns)

    def _on_instances(self, msg):
        if self._ids is None or not self._pub.get_subscription_count():
            return
        raw = fold_ids(self._bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough'))
        ids = np.fromiter(self._ids, dtype=np.uint64, count=len(self._ids))
        mask = (np.isin(raw, ids) * 255).astype(np.uint8)
        out = self._bridge.cv2_to_imgmsg(mask, encoding='mono8')
        out.header = msg.header
        self._pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = SimWoodMaskNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
