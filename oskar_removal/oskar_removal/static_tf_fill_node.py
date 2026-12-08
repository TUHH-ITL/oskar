"""Publish the robot's fixed frames that the simulator leaves out of TF.

In sim, Isaac publishes the robot's TF and robot_state_publisher's output is
remapped away. Isaac only publishes rigid bodies, so links merged into their
parent by a fixed joint (finger pads, wrist camera, bracket) have no frame,
and MoveIt's self-filter cannot remove them from the octomap.

This node takes robot_state_publisher's static transforms (on
~/static_in), waits until the simulator's /tf has been seen for settle_s, and
republishes on /tf_static only those whose child frame the simulator does not
publish.
"""

import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from tf2_msgs.msg import TFMessage

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class StaticTfFill(Node):

    def __init__(self):
        super().__init__("static_tf_fill_node")
        self.settle_s = self.declare_parameter("settle_s", 3.0).value
        self.static = {}
        self.seen = set()
        self.first_tf = None
        self.done = False
        self.create_subscription(TFMessage, "~/static_in", self._on_static, LATCHED)
        self.create_subscription(TFMessage, "/tf", self._on_tf, 100)
        self.pub = self.create_publisher(TFMessage, "/tf_static", LATCHED)
        self.timer = self.create_timer(0.5, self._check)

    def _on_static(self, msg):
        for t in msg.transforms:
            self.static[t.child_frame_id] = t

    def _on_tf(self, msg):
        if self.first_tf is None:
            self.first_tf = time.monotonic()
        for t in msg.transforms:
            self.seen.add(t.child_frame_id)
            self.seen.add(t.header.frame_id)

    def _check(self):
        if self.done or not self.static or self.first_tf is None:
            return
        if time.monotonic() - self.first_tf < self.settle_s:
            return
        fill = [t for child, t in sorted(self.static.items()) if child not in self.seen]
        orphans = [t.child_frame_id for t in fill if t.header.frame_id not in self.seen
                   and t.header.frame_id not in self.static]
        if orphans:
            self.get_logger().warn(f"parent frame missing for {orphans}")
        self.pub.publish(TFMessage(transforms=fill))
        self.get_logger().info(f"filling {len(fill)} frames: {[t.child_frame_id for t in fill]}")
        self.done = True
        self.timer.cancel()


def main():
    rclpy.init()
    node = StaticTfFill()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
