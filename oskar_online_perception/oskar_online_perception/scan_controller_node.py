#!/usr/bin/env python3
"""Sweep the wrist camera over a tree so every flower is seen.

The camera path is planned in the map frame, converted to joint angles with the
UR20 kinematics, and streamed to Isaac as joint position targets. The steps are
small on purpose: the tracker associates a flower with its previous sighting
only within a few centimetres, so the camera has to move less than that between
frames or every flower fragments into separate landmarks.

The path is not planned with MoveIt. With collision_check_service set, the
waypoints just ahead of the arm are checked against MoveIt's scene while it
sweeps, and the scan ends before the arm reaches mapped wood. Do not run this and a ros2_control chain at the same time: both drive
/isaac_joint_commands. With the removal stack up, set command_mode to
"trajectory": the same joint path then goes to the arm's joint trajectory
controller, which is the only thing writing the arm commands.
"""

import numpy as np
import rclpy
import tf2_ros
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from moveit_msgs.msg import ContactInformation
from moveit_msgs.srv import GetStateValidity
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint

from oskar_msgs.msg import ScanRequest
from oskar_online_perception.kinematics import (JOINT_NAMES, forward_kinematics,
                                      inverse_kinematics, transform)

# Camera optical axis pointing along +y of the map, image right along +x,
# image down along -z: the pose that faces a tree row lying across +y.
LOOK_ALONG_PLUS_Y = np.column_stack([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])

# UR20 joints with a +-2 pi range; the elbow has +-pi.
WRAPPING = np.array([True, True, False, True, True, True])
WRAP_LIMIT = 2 * np.pi - 0.05


def nearest_equivalent(solution, reference):
    """The same pose with each wrapping joint shifted by 2 pi toward reference.

    A restart seed lands on its own turn of a joint; moving there from the
    other turn swings the arm a full circle through the vehicle and the tree.
    """
    out = np.array(solution, dtype=float)
    turns = np.round((np.asarray(reference) - out) / (2 * np.pi))
    shifted = out + turns * 2 * np.pi
    ok = WRAPPING & (np.abs(shifted) <= WRAP_LIMIT)
    out[ok] = shifted[ok]
    return out



def column_offsets(columns, spacing):
    """Column offsets along the row, the middle one first so the sweep starts where one column would."""
    offsets = (np.arange(max(1, columns)) - (max(1, columns) - 1) / 2.0) * spacing
    return sorted(offsets, key=lambda o: (abs(o), o))


def sweep_waypoints(x, y, z_min, z_max, passes, step, angle_step):
    """[x, y, z, yaw] camera waypoints up and down one pass after the other.

    passes: (offset along the row, camera yaw in rad) per pass. Between passes
    the camera moves sideways and turns at path step / angle step spacing.
    """
    waypoints = []
    for i, (offset, yaw) in enumerate(passes):
        zs = np.linspace(z_min, z_max, max(2, int(abs(z_max - z_min) / step)))
        # Alternate direction so the arm does not fly back between passes.
        if i % 2:
            zs = zs[::-1]
        if waypoints:
            last = waypoints[-1]
            runs = 1 + int(np.ceil(max(abs(x + offset - last[0]) / step, abs(yaw - last[3]) / angle_step, 1.0)))
            for f in np.linspace(0.0, 1.0, runs)[1:-1]:
                waypoints.append(np.array([last[0] + f * (x + offset - last[0]), y, zs[0],
                                           last[3] + f * (yaw - last[3])]))
        waypoints.extend(np.array([x + offset, y, z, yaw]) for z in zs)
    return waypoints


def yawed(rotation, yaw):
    """rotation turned by yaw about the vertical."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ rotation


class ScanControllerNode(Node):
    def __init__(self):
        super().__init__("scan_controller_node")

        self.declare_parameter("joint_command_topic", "/isaac_joint_commands")
        self.declare_parameter("joint_state_topic", "/isaac_joint_states")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("tool_translation", [-0.085, 0.0599, 0.035])
        self.declare_parameter("tool_rotation_xyzw", [0.092296, -0.092296, 0.701057, -0.701057])
        self.declare_parameter("command_rate_hz", 30.0)
        # Camera speed along the path. The tracker's match radius is 0.06 m, so
        # at 30 Hz this leaves a wide margin against fragmenting a flower.
        self.declare_parameter("scan_speed_mps", 0.12)
        self.declare_parameter("path_step_m", 0.01)
        self.declare_parameter("column_spacing_m", 0.35)
        # Above 0, the centre column is swept twice more with the camera turned
        # this far toward either neighbour, to map wood the arm reaches past.
        self.declare_parameter("side_look_deg", 0.0)
        # Upper bound on the swing into position; normally the arm arrives sooner
        # and the sweep starts then.
        self.declare_parameter("settle_s", 1.0)
        self.declare_parameter("arrival_tolerance_rad", 0.01)
        # A step larger than this between waypoints millimetres apart is a
        # different arm configuration, not motion along the path.
        self.declare_parameter("max_joint_step_rad", 0.15)
        # "joint_commands" streams positions to Isaac directly; "trajectory"
        # sends the path to a FollowJointTrajectory controller instead.
        self.declare_parameter("command_mode", "joint_commands")
        self.declare_parameter("trajectory_action",
                               "/ur_manipulator_controller/follow_joint_trajectory")
        # Speed of the swing to the start of the sweep in trajectory mode.
        self.declare_parameter("move_to_start_speed_rad_s", 0.4)
        # MoveIt's state validity service; empty leaves the sweep unchecked.
        self.declare_parameter("collision_check_service", "")
        self.declare_parameter("collision_check_group", "ur_manipulator")
        self.declare_parameter("lookahead_m", 0.15)
        self.declare_parameter("lookahead_samples", 6)
        self.declare_parameter("check_period_s", 0.5)
        # Upper bound on backing out of a swing the look-ahead stopped.
        self.declare_parameter("retract_s", 10.0)
        # The sim arm holds a few hundredths of a radian short of a command.
        self.declare_parameter("retract_tolerance_rad", 0.08)

        self.command_rate = self.get_parameter("command_rate_hz").value
        self.scan_speed = self.get_parameter("scan_speed_mps").value
        self.path_step = self.get_parameter("path_step_m").value
        self.column_spacing = self.get_parameter("column_spacing_m").value
        self.arrival_tolerance = self.get_parameter("arrival_tolerance_rad").value
        self.max_joint_step = self.get_parameter("max_joint_step_rad").value
        self.base_frame = self.get_parameter("base_frame").value
        self.map_frame = self.get_parameter("map_frame").value
        self.tool = self._tool_transform()

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(JointState, self.get_parameter("joint_state_topic").value,
                                 self._joint_state_callback, qos)
        self.create_subscription(ScanRequest, "/perception/scan_request", self._request_callback, qos)
        self.command_pub = self.create_publisher(
            JointState, self.get_parameter("joint_command_topic").value, qos)
        self.event_pub = self.create_publisher(String, "/perception/scan_event", qos)
        self.command_mode = self.get_parameter("command_mode").value
        if self.command_mode not in ("joint_commands", "trajectory"):
            raise RuntimeError(f"unknown command_mode {self.command_mode}")
        self.trajectory_client = ActionClient(
            self, FollowJointTrajectory, self.get_parameter("trajectory_action").value)

        self.joints = None
        self.trajectory = None
        self.index = 0
        self.tree_id = None
        self.hold_ticks = 0
        self.sweep_started = 0.0
        self.scan_token = 0
        self.goal_handle = None
        self.progress = 0
        self.swing_from = None
        self.retract_ticks = 0
        self.retract_tree = None
        self.state_client = None
        service = self.get_parameter("collision_check_service").value
        if service:
            self.state_client = self.create_client(GetStateValidity, service)
            self.create_timer(self.get_parameter("check_period_s").value, self._look_ahead)
        self.create_timer(1.0 / self.command_rate, self._tick)
        self.get_logger().info("scan controller ready")

    def _tool_transform(self):
        t = np.array(self.get_parameter("tool_translation").value, dtype=float)
        x, y, z, w = self.get_parameter("tool_rotation_xyzw").value
        T = np.eye(4)
        T[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
        T[:3, 3] = t
        return T

    def _joint_state_callback(self, msg):
        index = {name: i for i, name in enumerate(msg.name)}
        if not all(name in index for name in JOINT_NAMES):
            return
        self.joints = np.array([msg.position[index[name]] for name in JOINT_NAMES])

    def _request_callback(self, request):
        if self.joints is None:
            self.get_logger().warn("no joint state yet, ignoring scan request")
            return
        if self.trajectory is not None or self.retract_ticks > 0:
            self.get_logger().warn(f"already scanning tree {self.tree_id}, ignoring request")
            return

        base = self._base_pose()
        if base is None:
            self.get_logger().warn("no base pose, ignoring scan request")
            return

        trunk = self._trunk_in_base(request, base)
        if trunk is None:
            return

        waypoints = self._plan(trunk, request)
        trajectory, reached, flips = self._solve(waypoints)
        if len(trajectory) < 2:
            self.get_logger().error(
                f"tree {request.tree_id}: no reachable scan path at standoff "
                f"{request.standoff_m:.2f} m")
            self._publish_event(f"scan_failed {request.tree_id}")
            return

        self.trajectory = trajectory
        self.swing_from = self.joints.copy()
        self.index = 0
        self.progress = 0
        self.scan_token += 1
        self.tree_id = int(request.tree_id)
        self.hold_ticks = int(self.get_parameter("settle_s").value * self.command_rate)
        # reached is in base_link; report it in the map frame the caller asked in.
        base_z = base[0][2]
        covered = f"{reached[0] + base_z:.2f}..{reached[1] + base_z:.2f}"
        steps = [np.max(np.abs(b - a)) for a, b in zip(trajectory, trajectory[1:])]
        worst = float(np.max(steps)) if steps else 0.0
        duration = len(trajectory) * self.path_step / self.scan_speed
        self.get_logger().info(
            f"tree {self.tree_id}: scanning map z {covered} m of the requested "
            f"{request.z_min:.2f}..{request.z_max:.2f}, over {len(trajectory)} steps "
            f"({duration:.0f} s of simulation at {self.scan_speed:.2f} m/s), "
            f"{len(waypoints) - len(trajectory) - flips} waypoints out of reach, "
            f"{flips} skipped as configuration flips, "
            f"largest joint step between waypoints {worst:.3f} rad")
        self._publish_event(f"scan_started {self.tree_id}")
        if self.command_mode == "trajectory":
            self._send_trajectory([self.trajectory[0]], self._start_duration(), self._on_at_start)

    def _base_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.map_frame, self.base_frame, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.5))
        except tf2_ros.TransformException as exc:
            self.get_logger().warn(f"base pose lookup failed: {exc}")
            return None
        t = tf.transform.translation
        q = tf.transform.rotation
        yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y * q.y + q.z * q.z))
        return np.array([t.x, t.y, t.z]), float(yaw)

    def _trunk_in_base(self, request, base):
        """Scan target expressed in base_link, from the tree map via TF."""
        position, yaw = base
        if not hasattr(self, "_tree_positions"):
            self.get_logger().error("no tree positions; set the tree_positions parameter")
            return None
        if request.tree_id not in self._tree_positions:
            self.get_logger().error(f"tree {request.tree_id} is not in the tree map")
            return None
        trunk = np.array(self._tree_positions[request.tree_id])
        delta = trunk - position[:2]
        c, s = np.cos(-yaw), np.sin(-yaw)
        return np.array([c * delta[0] - s * delta[1], s * delta[0] + c * delta[1]]), position[2]

    def _plan(self, trunk, request):
        """Camera waypoints in base_link, sweeping up the near face of the tree."""
        trunk_xy, base_z = trunk
        # Approach from whichever side of the trunk the robot already is.
        side = -1.0 if trunk_xy[1] >= 0.0 else 1.0
        y = trunk_xy[1] + side * request.standoff_m

        z_min = request.z_min - base_z
        z_max = request.z_max - base_z
        passes = [(offset, 0.0) for offset in column_offsets(int(request.columns), self.column_spacing)]
        look = np.radians(self.get_parameter("side_look_deg").value)
        if look > 0.0:
            passes += [(0.0, look), (0.0, -look)]
        return sweep_waypoints(trunk_xy[0], y, z_min, z_max, passes, self.path_step, np.radians(1.0))

    # Fallbacks for when continuing from the previous pose fails. Damped least
    # squares converges to whatever branch its seed is nearest, so a single
    # seed walked along the path gets stuck and reports reachable points as
    # unreachable; measured, that cost the top and bottom of the sweep.
    RESTART_SEEDS = (
        (0.0, -0.6, 1.2, -0.6, -1.57, 0.0),
        (0.0, -1.2, 1.8, -0.6, -1.57, 0.0),
        (0.0, -0.3, 0.6, -0.3, -1.57, 0.0),
        (0.0, -2.0, 2.2, -0.2, -1.57, 0.0),
        (0.0, -1.5, -1.5, 0.5, -1.57, 0.0),
    )

    def _solve(self, waypoints):
        """Joint angles for the reachable waypoints, seeded along the path."""
        rotation = LOOK_ALONG_PLUS_Y.copy()
        if waypoints and waypoints[0][1] < 0:
            # Facing -y instead: flip the optical axis and the image right vector.
            rotation = np.column_stack([[-1.0, 0, 0], [0, 0, -1.0], [0, -1.0, 0]])

        seed = self.joints.copy()
        trajectory, reached, flips = [], [], 0
        for point in waypoints:
            target = np.eye(4)
            target[:3, :3] = yawed(rotation, point[3])
            target[:3, 3] = point[:3]
            solution, converged, error = inverse_kinematics(
                target, seed, tool=self.tool, position_tolerance=2e-3)
            if not converged or error > 5e-3:
                for restart in self.RESTART_SEEDS:
                    solution, converged, error = inverse_kinematics(
                        target, np.array(restart), tool=self.tool, position_tolerance=2e-3)
                    if converged and error <= 5e-3:
                        break
            if not converged or error > 5e-3:
                continue
            solution = nearest_equivalent(solution, seed)
            # Neighbouring waypoints are millimetres apart, so a large jump in
            # joint space means a different arm configuration reaching the same
            # point. Following it swings the camera metres between frames and
            # the tracker loses every flower; skipping the waypoint costs only
            # that slice of the sweep.
            if trajectory is not None and len(trajectory):
                if float(np.max(np.abs(solution - trajectory[-1]))) > self.max_joint_step:
                    flips += 1
                    continue
            trajectory.append(solution)
            reached.append(point[2])
            seed = solution
        span = (min(reached), max(reached)) if reached else (0.0, 0.0)
        return trajectory, span, flips

    def _start_duration(self):
        travel = float(np.max(np.abs(self.trajectory[0] - self.joints)))
        speed = self.get_parameter("move_to_start_speed_rad_s").value
        return max(2.0, travel / speed)

    def _send_trajectory(self, points, first_time, on_done):
        """Points at first_time, then one path step of travel apart."""
        if not self.trajectory_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().error("joint trajectory controller is unavailable")
            self._abort_scan()
            return
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(JOINT_NAMES)
        step = self.path_step / self.scan_speed
        for i, joints in enumerate(points):
            point = JointTrajectoryPoint()
            point.positions = [float(v) for v in joints]
            t = first_time + i * step
            point.time_from_start = DurationMsg(sec=int(t), nanosec=int((t % 1.0) * 1e9))
            goal.trajectory.points.append(point)
        token = self.scan_token
        self.trajectory_client.send_goal_async(goal).add_done_callback(
            lambda future: self._on_goal_response(future, on_done, token))

    def _on_goal_response(self, future, on_done, token):
        if token != self.scan_token:
            return
        handle = future.result()
        if handle is None or not handle.accepted:
            self.get_logger().error("joint trajectory goal rejected")
            self._abort_scan()
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(
            lambda result: token == self.scan_token
            and on_done(result.result().result.error_code))

    def _on_at_start(self, error_code):
        if error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            self.get_logger().error(f"move to the sweep start failed, error {error_code}")
            self._abort_scan()
            return
        self._publish_event(f"scan_sweeping {self.tree_id}")
        self._send_trajectory(self.trajectory, self.path_step / self.scan_speed,
                              self._on_swept)

    def _on_swept(self, error_code):
        if error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            self.get_logger().error(f"sweep failed, error {error_code}")
            self._abort_scan()
            return
        self.get_logger().info(f"tree {self.tree_id}: scan complete")
        self._publish_event(f"scan_finished {self.tree_id}")
        self.trajectory = None
        self.tree_id = None

    def _abort_scan(self):
        self._publish_event(f"scan_failed {self.tree_id}")
        self.trajectory = None
        self.tree_id = None

    def _look_ahead(self):
        """Check the next stretch of the path against MoveIt's scene."""
        if self.trajectory is None or self.joints is None:
            return
        if not self.state_client.service_is_ready():
            self.get_logger().warn("state validity service unavailable; the sweep is unchecked",
                                   throttle_duration_sec=30.0)
            return
        ahead = max(1, int(self.get_parameter("lookahead_m").value / self.path_step))
        # Nearest waypoint to the arm, searched forward only; not while the arm
        # is still swinging to the start.
        window = np.array(self.trajectory[self.progress:self.progress + 4 * ahead + 1])
        distance = np.max(np.abs(window - self.joints), axis=1)
        if float(np.min(distance)) < self.max_joint_step:
            self.progress += int(np.argmin(distance))
        last = min(len(self.trajectory) - 1, self.progress + ahead)
        samples = int(self.get_parameter("lookahead_samples").value)
        token = self.scan_token
        for i in np.unique(np.linspace(self.progress, last, samples).astype(int)):
            request = GetStateValidity.Request()
            request.group_name = self.get_parameter("collision_check_group").value
            request.robot_state.is_diff = True
            request.robot_state.joint_state.name = list(JOINT_NAMES)
            request.robot_state.joint_state.position = [float(v) for v in self.trajectory[i]]
            self.state_client.call_async(request).add_done_callback(
                lambda future, i=int(i): self._on_checked(future, i, token))

    def _on_checked(self, future, index, token):
        if token != self.scan_token or self.trajectory is None:
            return
        result = future.result()
        if result is None or result.valid:
            return
        world = ContactInformation.WORLD_OBJECT
        contacts = [c for c in result.contacts if world in (c.body_type_1, c.body_type_2)]
        hits = sorted({f"{c.contact_body_1}/{c.contact_body_2}" for c in contacts})
        if not hits:
            return
        where = "; ".join(
            f"({c.position.x:.2f}, {c.position.y:.2f}, {c.position.z:.2f}) "
            f"{c.header.frame_id} depth {c.depth:.3f}" for c in contacts[:5])
        self.get_logger().warn(
            f"tree {self.tree_id}: wood ahead at sweep step {index} of {len(self.trajectory)} "
            f"({', '.join(hits)}) at {where}; ending the scan at step {self.progress}")
        self.scan_token += 1
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
            self.goal_handle = None
        if (self.progress == 0 and self.swing_from is not None
                and self.command_mode == "joint_commands"):
            # Stopped on the swing in: a padded arm halted there can sit in
            # self-collision, which no planner starts from. Back out the way it came.
            self.retract_ticks = int(self.get_parameter("retract_s").value * self.command_rate)
            self.retract_tree = self.tree_id
        else:
            self._publish_event(f"scan_finished {self.tree_id}")
        self.trajectory = None
        self.tree_id = None

    def _tick(self):
        if self.retract_ticks > 0:
            self.retract_ticks -= 1
            self._send(self.swing_from)
            arrived = self.joints is not None and float(
                np.max(np.abs(self.joints - self.swing_from))) < float(
                    self.get_parameter("retract_tolerance_rad").value)
            if arrived or self.retract_ticks == 0:
                self.retract_ticks = 0
                self.get_logger().info(f"tree {self.retract_tree}: back at the swing start"
                                       if arrived else
                                       f"tree {self.retract_tree}: swing start not reached")
                self._publish_event(f"scan_finished {self.retract_tree}")
            return
        if self.trajectory is None or self.command_mode != "joint_commands":
            return
        if self.hold_ticks > 0:
            # The arm swings from wherever it was to the start of the sweep at
            # full speed, which moves the camera far more per frame than the
            # tracker can associate. Wait for it to actually arrive, not for a
            # fixed time, and only then tell the map to start listening.
            self.hold_ticks -= 1
            self._send(self.trajectory[0])
            if self.joints is not None:
                error = float(np.max(np.abs(self.joints - self.trajectory[0])))
                if error < self.arrival_tolerance:
                    self.hold_ticks = 0
            if self.hold_ticks == 0:
                self.sweep_started = self.get_clock().now().nanoseconds * 1e-9
                self._publish_event(f"scan_sweeping {self.tree_id}")
            return

        # Position along the path from elapsed time, so the commanded speed is
        # the requested speed whatever rate the timer actually fires at. Counting
        # ticks instead ties the arm's speed to the clock, and the timer here
        # runs far below its nominal rate.
        now = self.get_clock().now().nanoseconds * 1e-9
        travelled = max(0.0, (now - self.sweep_started)) * self.scan_speed
        # Only ever advance. Simulation time can step backwards -- the clock
        # resets on stop, and a gap in /clock reads as zero -- and a negative
        # index silently walks the path from the far end before running off it.
        self.index = max(self.index, int(travelled / self.path_step))
        if self.index >= len(self.trajectory):
            self._send(self.trajectory[-1])
            self.get_logger().info(f"tree {self.tree_id}: scan complete")
            self._publish_event(f"scan_finished {self.tree_id}")
            self.trajectory = None
            self.tree_id = None
            return
        self._send(self.trajectory[self.index])

    def _send(self, joints):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(JOINT_NAMES)
        msg.position = [float(v) for v in joints]
        self.command_pub.publish(msg)

    def _publish_event(self, text):
        self.event_pub.publish(String(data=text))

    def set_tree_positions(self, positions):
        self._tree_positions = positions


def main(args=None):
    rclpy.init(args=args)
    node = ScanControllerNode()
    node.declare_parameter("tree_map_file", "config/tree_map_sim.yaml")

    from pathlib import Path
    import yaml
    from ament_index_python import get_package_share_directory

    path = Path(node.get_parameter("tree_map_file").value)
    if not path.is_absolute() and not path.exists():
        path = Path(get_package_share_directory("oskar_orchard")) / path
    data = yaml.safe_load(path.read_text())
    node.set_tree_positions({int(k): (float(v["x"]), float(v["y"]))
                             for k, v in data["trees"].items()})
    node.get_logger().info(f"tree map: {path}")

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
