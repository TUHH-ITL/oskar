import numpy as np
import rclpy
import rclpy.parameter
from cv_bridge import CvBridge
from sensor_msgs.msg import CameraInfo

from oskar_scene.depth_cloud_node import DepthCloudNode
from oskar_scene.point_cloud import cloud_to_points


def _published(node, depth, wood):
    bridge = CvBridge()
    sent = []
    node._pub.publish = sent.append
    msg = bridge.cv2_to_imgmsg(depth, encoding='32FC1')
    msg.header.frame_id = 'cam'
    node._publish(msg, bridge.cv2_to_imgmsg((wood * 255).astype(np.uint8), encoding='mono8'))
    return cloud_to_points(sent[0])


def test_wood_fill_adds_points_behind_thick_branches_only():
    rclpy.init()
    try:
        node = DepthCloudNode()
        info = CameraInfo()
        info.k = [1000.0, 0.0, 50.0, 0.0, 1000.0, 50.0, 0.0, 0.0, 1.0]
        node._info = info
        node.set_parameters([rclpy.parameter.Parameter('stride', value=1),
                             rclpy.parameter.Parameter('mask_topic', value='mask')])
        depth = np.ones((100, 100), np.float32)
        wood = np.zeros((100, 100), bool)
        wood[10:90, 10:50] = True   # ~20 mm half-width at 1 m
        wood[10:90, 70:72] = True   # thin twig
        plain = _published(node, depth, wood)
        assert len(plain) == wood.sum() and plain[:, 2].max() == 1.0
        node.set_parameters([rclpy.parameter.Parameter('wood_fill_max_m', value=0.10),
                             rclpy.parameter.Parameter('wood_fill_scale', value=1.0)])
        filled = _published(node, depth, wood)
        assert 1.039 < filled[:, 2].max() < 1.041
        twig = np.abs(filled[:, 0] - 0.021) < 0.0015
        assert filled[twig, 2].max() == 1.0
        node.destroy_node()
    finally:
        rclpy.shutdown()
