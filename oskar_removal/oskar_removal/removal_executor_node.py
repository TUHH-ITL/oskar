#!/usr/bin/env python3
"""Execute a RemovalSequence: per target, stand-off, approach, remove, retract.

Motion goes through ExecuteApproach and the tool through SetToolState, so this
node holds no robot specifics. With use_local_scene, the collision octomap is
rebuilt around each target, with the target and its approach corridor carved
out: from where the arm is before the stand-off is planned, and again at the
stand-off before the linear approach.
"""

import copy
import threading
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTolerance
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import Bool
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from moveit_msgs.msg import LinkPadding, MoveItErrorCodes, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from std_srvs.srv import Trigger

from oskar_msgs.action import ExecuteApproach, RemoveTargets
from oskar_msgs.msg import ThinningCandidate, RemovalResult
from oskar_msgs.srv import SetToolState
from oskar_removal.approach import (
    approach_pose, clearest_axes, frame_with_z, matrix_from_quaternion, quaternion_from_matrix,
    standoff_turns, turned_about)
from oskar_removal.conversions import backed_off, pose_from, position_of, quaternion_of, stamped
from oskar_scene.point_cloud import cloud_to_points


class StepFailed(Exception):
    def __init__(self, reason, message, stop=False, unplanned=False, blocked=False):
        super().__init__(message)
        self.reason = reason
        self.stop = stop
        # No plan was found, so the arm has not moved.
        self.unplanned = unplanned
        # The straight line to the target runs into the scene.
        self.blocked = blocked


APPROACH_FAILURES = {
    ExecuteApproach.Result.ERROR_NO_IK: RemovalResult.FAILURE_UNREACHABLE,
    ExecuteApproach.Result.ERROR_COLLISION: RemovalResult.FAILURE_COLLISION,
    ExecuteApproach.Result.ERROR_CARTESIAN_INCOMPLETE: RemovalResult.FAILURE_COLLISION,
    ExecuteApproach.Result.ERROR_CANCELLED: RemovalResult.FAILURE_ABORTED,
}


# The arm's current state is unusable, e.g. in self-collision or a hair past a
# joint limit after tracking error. Every plan from it fails the same way.
# move_group gave up before moving: FAILURE is "unable to sample any valid
# states for goal tree", the stand-off pose itself is unusable.
UNPLANNED = (MoveItErrorCodes.FAILURE, MoveItErrorCodes.PLANNING_FAILED,
             MoveItErrorCodes.NO_IK_SOLUTION, MoveItErrorCodes.GOAL_IN_COLLISION)
START_STATE_FAILURES = (MoveItErrorCodes.START_STATE_IN_COLLISION,
                        MoveItErrorCodes.START_STATE_INVALID)


def trail_end(trail, max_rad):
    """The newest part of trail whose summed largest joint step stays within max_rad."""
    travelled = 0.0
    for i in range(len(trail) - 1, 0, -1):
        travelled += float(np.max(np.abs(trail[i] - trail[i - 1])))
        if travelled > max_rad:
            return trail[i:]
    return trail


def cut_loops(trail, step):
    """trail without the detours that came back to where they started: each
    position close to an earlier one drops everything between them."""
    kept = np.empty((len(trail), len(trail[0]) if len(trail) else 0))
    n = 0
    for p in trail:
        close = np.flatnonzero(np.max(np.abs(kept[:n] - p), axis=1) < step) if n else []
        if len(close):
            n = int(close[0]) + 1
        else:
            kept[n] = p
            n += 1
    return list(kept[:n])


def ranked_hits(ranked, axis):
    """Corridor hits of the ranked axis closest to `axis`."""
    return max(ranked, key=lambda pair: float(np.dot(pair[0], axis)))[1]


def along_tool(candidate, approach):
    """The candidate with its +Z (approach axis) against the tool's +Z at `approach`."""
    axis = -matrix_from_quaternion(quaternion_of(approach.pose))[:, 2]
    turned = copy.deepcopy(candidate)
    x, y, z, w = quaternion_from_matrix(frame_with_z(axis))
    q = turned.pose.pose.orientation
    q.x, q.y, q.z, q.w = float(x), float(y), float(z), float(w)
    return turned


def link_paddings(links, padding, per_link):
    """(link, padding) pairs above zero; per_link, when it has one value per link, wins."""
    values = list(per_link) if len(per_link) == len(links) and any(per_link) else [padding] * len(links)
    return [(name, float(pad)) for name, pad in zip(links, values) if pad > 0.0]


def retrace_trajectory(trail, joints, speed, start_s=0.5):
    """trail (oldest first) driven backwards, no joint faster than speed."""
    trajectory = JointTrajectory()
    trajectory.joint_names = list(joints)
    t = start_s
    previous = trail[-1]
    for q in reversed(trail[:-1]):
        t += max(float(np.max(np.abs(q - previous))) / speed, 0.05)
        previous = q
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in q]
        sec, nanosec = divmod(int(round(t * 1e9)), 10**9)
        point.time_from_start = DurationMsg(sec=sec, nanosec=nanosec)
        trajectory.points.append(point)
    return trajectory


class RemovalExecutorNode(Node):
    def __init__(self):
        super().__init__("removal_executor_node")
        self.declare_parameter("use_local_scene", False)
        self.declare_parameter("scene_namespace", "/scene")
        self.declare_parameter("scene_capture_timeout_s", 10.0)
        self.declare_parameter("step_timeout_s", 90.0)
        # On an unusable start state: clear the local scene, back the tool out
        # this far along its axis, and try again before giving up on the arm.
        self.declare_parameter("back_out_m", 0.10)
        self.declare_parameter("back_out_min_fraction", 0.1)
        # Plan the stand-off against this target's scene, not the last one's.
        self.declare_parameter("scene_before_standoff", True)
        # After a motion fails part-way, drive the arm back along the joint
        # positions it passed through, to where that motion started: the way
        # Rebuild the scene after the closing back-out, for a planned park.
        self.declare_parameter("scene_for_park", False)
        # When no stand-off plan is found, retry with the tool turned about the
        # object: rolled about its axis, then tilted; each moves the wrist.
        self.declare_parameter("standoff_rolls_deg", [0.0])
        self.declare_parameter("standoff_tilts_deg", [0.0])
        # After a motion fails part-way, drive the arm back along the joint
        # positions it passed through, to where that motion started: the way
        # in was free, so it is the likeliest way out of wood it wedged in.
        self.declare_parameter("retrace", False)
        self.declare_parameter("retrace_action",
                               "/ur_manipulator_controller/follow_joint_trajectory")
        self.declare_parameter("retrace_step_rad", 0.02)
        self.declare_parameter("retrace_speed_rad_s", 0.2)
        # A retrace only has to get the arm back out of the wood; where > 0, end it
        # this close (rad) and this late (s) instead of the controller's defaults.
        self.declare_parameter("retrace_goal_tolerance_rad", 0.0)
        self.declare_parameter("retrace_goal_time_s", 0.0)
        # Only the end of the trail: the wedge is where the motion stopped.
        self.declare_parameter("retrace_max_rad", 0.5)
        # When the arm is stuck for good, drive it back along everything it
        # did since the last stand-off it reached, up to this far, and go on.
        self.declare_parameter("recover_max_rad", 6.0)
        # When that is not enough either, drive back along the path travelled
        # since the sequence started, loops cut out, up to this many times.
        self.declare_parameter("max_retreats", 0)
        # At most this much of that path per retreat (summed largest joint step);
        # the rest stays for the next one.
        self.declare_parameter("retreat_max_rad", float("inf"))
        # At the end of a sequence, drive back along that path to where it started,
        # so the park is planned from a pose clear of the tree.
        self.declare_parameter("return_to_start", False)
        # Extra MoveIt padding against the world for these links only; the
        # tool and wrist still have to get close to the flowers.
        # Where the straight line from the stand-off is blocked, try stand-offs
        # tilted about the target by these angles (each both ways, about two axes).
        self.declare_parameter("blocked_approach_tilts_deg", [0.0])
        # Before the stand-off, look at the target from poses tilted about it by
        # these angles (each both ways, about two axes; at most look_around_views),
        # look_around_distance_m out, for look_around_dwell_s each; then rebuild the
        # scene and take the stand-off along the axis, within look_around_max_tilt_deg,
        # whose corridor holds the fewest remembered wood points.
        self.declare_parameter("look_around_tilts_deg", [0.0])
        self.declare_parameter("look_around_views", 2)
        self.declare_parameter("look_around_distance_m", 0.30)
        self.declare_parameter("look_around_dwell_s", 1.0)
        self.declare_parameter("look_around_max_tilt_deg", 45.0)
        self.declare_parameter("look_around_tilt_step_deg", 15.0)
        self.declare_parameter("look_around_axis_tries", 3)
        self.declare_parameter("approach_near_m", 0.03)
        self.declare_parameter("approach_reach_m", 0.45)
        self.declare_parameter("approach_clearance_m", 0.06)
        self.declare_parameter("wood_topic", "/scene/wood_memory")
        self.declare_parameter("link_padding_links", [""])
        self.declare_parameter("link_padding_m", 0.0)
        # One value per link_padding_links entry; overrides link_padding_m.
        self.declare_parameter("link_padding_per_link_m", [0.0])
        self.declare_parameter("arm_joints", [
            "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
            "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"])
        self._last_standoff = None

        self._callbacks = ReentrantCallbackGroup()
        self._busy = False
        self._approach = ActionClient(self, ExecuteApproach, "execute_approach",
                                      callback_group=self._callbacks)
        self._tool = self.create_client(SetToolState, "set_tool_state",
                                        callback_group=self._callbacks)
        ns = self.get_parameter("scene_namespace").value.rstrip("/")
        self._scene_target = self.create_publisher(ThinningCandidate, f"{ns}/target", 1)
        self._scene_capture = self.create_client(Trigger, f"{ns}/begin_arrival_capture",
                                                 callback_group=self._callbacks)
        self._scene_build = self.create_client(Trigger, f"{ns}/build",
                                               callback_group=self._callbacks)
        self._scene_clear = self.create_client(Trigger, f"{ns}/clear",
                                               callback_group=self._callbacks)
        self._apply_scene = self.create_client(ApplyPlanningScene, "/apply_planning_scene",
                                               callback_group=self._callbacks)
        self._padding_applied = False
        self._arrival_ready = False
        self.create_subscription(Bool, f"{ns}/arrival_ready", self._on_arrival_ready, 1,
                                 callback_group=self._callbacks)
        self._trail_lock = threading.Lock()
        self._trail = None  # joint positions passed during the current motion
        self._since_free = []  # joint positions since the last stand-off reached
        self._since_start = []  # since the sequence started, loops cut out
        self._joints_now = None
        self._trail_last = None
        self._joints = list(self.get_parameter("arm_joints").value)
        if self.get_parameter("retrace").value:
            self._retrace_client = ActionClient(
                self, FollowJointTrajectory, self.get_parameter("retrace_action").value,
                callback_group=self._callbacks)
            self.create_subscription(JointState, "/joint_states", self._on_joint_states, 10,
                                     callback_group=self._callbacks)

        self._wood_lock = threading.Lock()
        self._wood = (0.0, None)  # wall time received, cloud
        if any(self.get_parameter("look_around_tilts_deg").value):
            self.create_subscription(
                PointCloud2, self.get_parameter("wood_topic").value, self._on_wood,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
                callback_group=self._callbacks)

        self._server = ActionServer(
            self, RemoveTargets, "remove_targets", self._execute,
            goal_callback=self._on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=self._callbacks)
        self.get_logger().info("removal executor ready")

    def _on_goal(self, _request):
        if self._busy:
            self.get_logger().warn("rejecting goal: a removal sequence is already running")
            return GoalResponse.REJECT
        self._busy = True
        return GoalResponse.ACCEPT

    def _on_wood(self, cloud):
        with self._wood_lock:
            self._wood = (time.monotonic(), cloud)

    def _wood_since(self, since, frame, wait_s=3.0):
        """Remembered wood published after `since` (monotonic), if it is in `frame`."""
        deadline = time.monotonic() + wait_s
        while True:
            with self._wood_lock:
                received, cloud = self._wood
            if received > since or time.monotonic() > deadline:
                break
            time.sleep(0.05)
        if cloud is None or received <= since or cloud.header.frame_id != frame:
            return np.zeros((0, 3))
        return cloud_to_points(cloud)

    def _look_around(self, target, goal_handle, rescan):
        """View the target from tilted poses, rebuild the scene, and return the
        stand-offs to try first: along the clearest axes."""
        candidate = target.candidate
        position = position_of(candidate.pose.pose)
        axis = matrix_from_quaternion(quaternion_of(candidate.pose.pose))[:, 2]
        tip, q = approach_pose(position, axis, self.get_parameter("look_around_distance_m").value)
        turns = standoff_turns(
            [], [a for a in self.get_parameter("look_around_tilts_deg").value if a])
        seen = 0
        for local_axis, angle in turns[:max(0, int(self.get_parameter("look_around_views").value))]:
            view_tip, view_q = turned_about(tip, q, position, local_axis, angle)
            try:
                self._move(stamped(pose_from(view_tip, view_q), candidate.pose.header),
                           ExecuteApproach.Goal.MOTION_PLAN, goal_handle,
                           RemovalResult.FAILURE_PLANNING)
            except StepFailed as failure:
                if failure.stop:
                    raise
                continue
            seen += 1
            end = self._now_s() + float(self.get_parameter("look_around_dwell_s").value)
            while self._now_s() < end and not goal_handle.is_cancel_requested:
                time.sleep(0.05)
        since = time.monotonic()
        if rescan is not None:
            rescan()
        wood = self._wood_since(since, candidate.pose.header.frame_id)
        if not len(wood):
            self.get_logger().info(f"looked from {seen} views; no wood to choose an axis by")
            return []
        ranked = clearest_axes(
            position, axis, wood,
            self.get_parameter("look_around_max_tilt_deg").value,
            self.get_parameter("look_around_tilt_step_deg").value,
            self.get_parameter("approach_near_m").value,
            self.get_parameter("approach_reach_m").value,
            self.get_parameter("approach_clearance_m").value)
        tries = ranked[:max(1, int(self.get_parameter("look_around_axis_tries").value))]
        self.get_logger().info(
            f"looked from {seen} views; wood in the corridors: "
            f"{', '.join(str(hits) for _, hits in tries)} (view axis {ranked_hits(ranked, axis)})")
        standoff = float(target.approach_distance) or 0.10
        roll = matrix_from_quaternion(quaternion_of(target.approach_pose.pose))[:, 0]
        poses = []
        for best, _ in tries:
            stand_tip, stand_q = approach_pose(position, best, standoff, roll)
            poses.append(stamped(pose_from(stand_tip, stand_q), target.approach_pose.header))
        return poses

    def _on_arrival_ready(self, msg):
        self._arrival_ready = msg.data

    def _on_joint_states(self, msg):
        index = {name: i for i, name in enumerate(msg.name)}
        if not all(j in index for j in self._joints):
            return
        q = np.array([msg.position[index[j]] for j in self._joints])
        self._joints_now = q
        with self._trail_lock:
            if self._trail is None:
                return
            step = float(self.get_parameter("retrace_step_rad").value)
            if not self._trail or np.max(np.abs(q - self._trail[-1])) >= step:
                self._trail.append(q)
                self._trail_last = None
            else:
                self._trail_last = q

    def _start_trail(self):
        with self._trail_lock:
            self._trail = [] if self.get_parameter("retrace").value else None
            self._trail_last = None

    def _end_trail(self):
        with self._trail_lock:
            trail, self._trail = self._trail, None
            if trail and self._trail_last is not None:
                trail.append(self._trail_last)
        return trail or []

    def _retrace(self, trail, goal_handle, max_rad=None):
        """Drive back through trail, newest first. True when the arm got back."""
        step = float(self.get_parameter("retrace_step_rad").value)
        if len(trail) < 2 or np.max(np.abs(trail[-1] - trail[0])) < 2 * step:
            return False
        if not self._retrace_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().warn("retrace: no trajectory controller")
            return False
        if max_rad is None:
            max_rad = float(self.get_parameter("retrace_max_rad").value)
        trail = trail_end(trail, max_rad)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = retrace_trajectory(
            trail, self._joints, float(self.get_parameter("retrace_speed_rad_s").value))
        tolerance = float(self.get_parameter("retrace_goal_tolerance_rad").value)
        if tolerance > 0.0:
            # velocity -1: no stopped check; an arm pressed on wood keeps shaking.
            goal.goal_tolerance = [JointTolerance(name=name, position=tolerance, velocity=-1.0)
                                   for name in self._joints]
        late = float(self.get_parameter("retrace_goal_time_s").value)
        if late > 0.0:
            sec, nanosec = divmod(int(round(late * 1e9)), 10**9)
            goal.goal_time_tolerance = DurationMsg(sec=sec, nanosec=nanosec)
        t = goal.trajectory.points[-1].time_from_start
        self.get_logger().warn(f"retracing {len(goal.trajectory.points)} joint positions "
                               f"over {t.sec + t.nanosec * 1e-9:.1f} s")
        remote = self._wait(self._retrace_client.send_goal_async(goal), goal_handle)
        if remote is None or not remote.accepted:
            self.get_logger().warn("retrace: goal not accepted")
            return False
        outcome = self._wait(remote.get_result_async(), goal_handle, remote,
                             extra_s=t.sec + t.nanosec * 1e-9)
        code = None if outcome is None else outcome.result.error_code
        if code != FollowJointTrajectory.Result.SUCCESSFUL:
            detail = "timed out" if outcome is None else outcome.result.error_string
            self.get_logger().warn(f"retrace failed (error {code}: {detail})")
            return False
        self.get_logger().info("retrace done")
        self._add_to_start_path([] if self._joints_now is None else [self._joints_now])
        return True

    def _add_to_start_path(self, trail):
        self._since_start = cut_loops(self._since_start + list(trail),
                                      float(self.get_parameter("retrace_step_rad").value))

    def _toward_start(self, goal_handle):
        """Retrace the newest part of the path since the start; True when the arm moved."""
        path = list(self._since_start)
        part = trail_end(path, float(self.get_parameter("retreat_max_rad").value))
        if not self._retrace(part, goal_handle, float("inf")):
            return False
        # The way back is not a path to retrace again.
        self._since_start = path[:len(path) - len(part) + 1]
        if self._joints_now is not None:
            self._add_to_start_path([self._joints_now])
        return True

    def _retreat(self, goal_handle):
        """Back along the path since the sequence started; True when the arm got there."""
        if self._retreats >= int(self.get_parameter("max_retreats").value):
            return False
        self._retreats += 1
        self.get_logger().warn("retreating to where the sequence started")
        if self._joints_now is not None:
            self._add_to_start_path([self._joints_now])
        if not self._toward_start(goal_handle):
            return False
        self._since_free = []
        self._last_standoff = None
        return True

    def _recover(self, goal_handle):
        """Retrace back to the last stand-off reached; True when the arm got there."""
        if not self.get_parameter("retrace").value or len(self._since_free) < 2:
            return False
        self.get_logger().warn("recovering: retracing to the last stand-off reached")
        trail, self._since_free = self._since_free, []
        if not self._retrace(trail, goal_handle,
                             float(self.get_parameter("recover_max_rad").value)):
            return False
        self._last_standoff = None
        return True

    def _execute(self, goal_handle):
        try:
            return self._run(goal_handle)
        finally:
            self._busy = False

    def _run(self, goal_handle):
        goal = goal_handle.request
        self._apply_link_padding()
        # The arm may have been parked since; only a stand-off reached in this
        # sequence is a pose to back out from.
        self._last_standoff = None
        self._since_free = []  # the arm starts parked
        self._since_start = [] if self._joints_now is None else [self._joints_now]
        self._retreats = 0
        targets = goal.sequence.targets
        result = RemoveTargets.Result()
        feedback = RemoveTargets.Feedback()
        feedback.total = len(targets)

        for index, target in enumerate(targets):
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                return self._finish(result)
            feedback.current_index = index
            feedback.current_candidate_id = target.candidate.id
            started = self.get_clock().now()
            outcome = RemovalResult()
            outcome.candidate_id = target.candidate.id
            stop = False
            try:
                self._remove_one(goal_handle, goal, target, feedback)
                outcome.success = True
                outcome.failure_reason = RemovalResult.FAILURE_NONE
                outcome.message = "removed" if not goal.dry_run else "reached (dry run)"
                self.get_logger().info(f"candidate {target.candidate.id}: {outcome.message}")
            except StepFailed as failure:
                outcome.success = False
                outcome.failure_reason = failure.reason
                outcome.message = str(failure)
                self.get_logger().warn(f"candidate {target.candidate.id}: {failure}")
                stop = failure.stop
            outcome.duration = (self.get_clock().now() - started).to_msg()
            result.results.append(outcome)
            if stop and self._recover(goal_handle):
                stop = False
            if stop and self._retreat(goal_handle):
                stop = False
            if stop:
                self.get_logger().warn(
                    f"the arm's start state is unusable; stopping with {len(targets) - index - 1} "
                    "targets left, for the caller to recover the arm")
                break
            if not outcome.success and goal.stop_on_failure:
                break

        # The park that follows is a joint move that knows nothing of the tree;
        # it should start outside the canopy.
        self._back_out(goal_handle, "sequence done")
        if self.get_parameter("return_to_start").value and len(self._since_start) > 1:
            if self._joints_now is not None:
                self._add_to_start_path([self._joints_now])
            self.get_logger().info("sequence done: returning to where it started")
            self._toward_start(goal_handle)
        if (targets and self.get_parameter("scene_for_park").value
                and self.get_parameter("use_local_scene").value):
            self._prepare_scene(targets[min(index, len(targets) - 1)].candidate,
                                skip_on_failure=False)
        goal_handle.succeed()
        return self._finish(result)

    def _finish(self, result):
        result.num_removed = sum(r.success for r in result.results)
        result.num_failed = sum(not r.success for r in result.results)
        result.success = result.num_failed == 0
        self.get_logger().info(f"removal: {result.num_removed} removed, "
                               f"{result.num_failed} failed")
        return result

    def _remove_one(self, goal_handle, goal, target, feedback):
        approach = target.approach_pose

        rescan = None
        if (self.get_parameter("use_local_scene").value
                and self.get_parameter("scene_before_standoff").value):
            def rescan():
                self._status(goal_handle, feedback, "building scene for the stand-off")
                self._prepare_scene(target.candidate)
            rescan()

        firsts = []
        if any(self.get_parameter("look_around_tilts_deg").value):
            self._status(goal_handle, feedback, "looking around the target")
            firsts = self._look_around(target, goal_handle, rescan)

        self._status(goal_handle, feedback, "moving to stand-off")
        target_position = position_of(target.candidate.pose.pose)
        approach = self._reach_standoff(approach, target_position, goal_handle, rescan, firsts)
        tilts = standoff_turns(
            [], [a for a in self.get_parameter("blocked_approach_tilts_deg").value if a])
        first = approach
        for attempt in range(len(tilts) + 1):
            if attempt:
                axis, angle = tilts[attempt - 1]
                position, q = turned_about(position_of(first.pose), quaternion_of(first.pose),
                                           target_position, axis, angle)
                approach = stamped(pose_from(position, q), first.header)
                try:
                    self._move(approach, ExecuteApproach.Goal.MOTION_PLAN, goal_handle,
                               RemovalResult.FAILURE_PLANNING, back_out=True,
                               after_back_out=rescan)
                except StepFailed as failure:
                    if failure.unplanned and attempt < len(tilts):
                        continue
                    raise
            self._last_standoff = approach
            self._since_free = []
            try:
                self._go_in(goal, target, goal_handle, feedback, approach)
                break
            except StepFailed as failure:
                if not failure.blocked or attempt == len(tilts):
                    raise
                self.get_logger().info(f"approach blocked; trying a tilted stand-off "
                                       f"({attempt + 1} of {len(tilts)})")

        if not goal.dry_run:
            self._status(goal_handle, feedback, "removing")
            try:
                self._tool_command(SetToolState.Request.CMD_REMOVE)
            finally:
                self._retract(goal_handle, feedback, approach)
        else:
            self._retract(goal_handle, feedback, approach)

    def _go_in(self, goal, target, goal_handle, feedback, approach):
        """Local scene, then straight in from the stand-off to the target."""
        contact = stamped(pose_from(position_of(target.candidate.pose.pose),
                                    quaternion_of(approach.pose)), approach.header)
        if self.get_parameter("use_local_scene").value:
            self._status(goal_handle, feedback, "building local scene")
            # The scene's corridor runs along the approach taken, turned or not.
            self._build_scene(along_tool(target.candidate, approach))

        if not goal.dry_run:
            self._tool_command(SetToolState.Request.CMD_PREPARE)

        self._status(goal_handle, feedback, "approaching")
        self._move(contact, ExecuteApproach.Goal.MOTION_LINEAR, goal_handle,
                   RemovalResult.FAILURE_COLLISION, retract_to=approach)

    def _reach_standoff(self, approach, target_position, goal_handle, rescan, firsts=()):
        """Move to the stand-off (or to the first of `firsts` that can be planned);
        where no plan is found, to one turned about the target."""
        for k, pose in enumerate(firsts):
            try:
                self._move(pose, ExecuteApproach.Goal.MOTION_PLAN, goal_handle,
                           RemovalResult.FAILURE_PLANNING, back_out=True,
                           after_back_out=rescan)
                self.get_logger().info(f"stand-off reached on clearest axis {k + 1}")
                return pose
            except StepFailed as failure:
                if not failure.unplanned:
                    raise
        turns = standoff_turns(
            [a for a in self.get_parameter("standoff_rolls_deg").value if a],
            [a for a in self.get_parameter("standoff_tilts_deg").value if a])
        pose = approach
        for attempt in range(len(turns) + 1):
            try:
                self._move(pose, ExecuteApproach.Goal.MOTION_PLAN, goal_handle,
                           RemovalResult.FAILURE_PLANNING, back_out=True,
                           after_back_out=rescan)
                if attempt:
                    self.get_logger().info(f"stand-off reached turned, try {attempt + 1}")
                return pose
            except StepFailed as failure:
                if not failure.unplanned or attempt == len(turns):
                    raise
            axis, angle = turns[attempt]
            position, q = turned_about(position_of(approach.pose), quaternion_of(approach.pose),
                                       target_position, axis, angle)
            pose = stamped(pose_from(position, q), approach.header)
        return pose

    def _retract(self, goal_handle, feedback, approach):
        self._status(goal_handle, feedback, "retracting")
        self._move(approach, ExecuteApproach.Goal.MOTION_LINEAR, goal_handle,
                   RemovalResult.FAILURE_PLANNING)

    def _move(self, pose, motion, goal_handle, failure, retract_to=None, back_out=False,
              minimum_fraction=0.0, after_back_out=None):
        request = ExecuteApproach.Goal()
        request.target_pose = pose
        request.approach_distance = 0.0
        request.motion = motion
        request.minimum_fraction = float(minimum_fraction)
        self._start_trail()
        response = self._call_action(request, goal_handle)
        trail = self._end_trail()
        if trail:
            self._since_free = cut_loops(self._since_free + trail,
                                         float(self.get_parameter("retrace_step_rad").value))
            self._add_to_start_path(trail)
        if response is None or not response.success:
            if trail and self._retrace(trail, goal_handle):
                retract_to = None  # back where this motion started
        if response is None:
            raise StepFailed(RemovalResult.FAILURE_ABORTED, "motion cancelled or timed out")
        if not response.success:
            if response.moveit_error_code in START_STATE_FAILURES:
                if back_out and self._back_out(goal_handle, "start state in collision"):
                    if after_back_out is not None:
                        after_back_out()
                    return self._move(pose, motion, goal_handle, failure, retract_to)
                raise StepFailed(RemovalResult.FAILURE_ABORTED, response.message, stop=True)
            if retract_to is not None:
                # A partial linear approach leaves the tool in the canopy.
                self._move(retract_to, ExecuteApproach.Goal.MOTION_LINEAR, goal_handle,
                           RemovalResult.FAILURE_PLANNING)
            raise StepFailed(
                APPROACH_FAILURES.get(response.error_code, failure), response.message,
                unplanned=response.moveit_error_code in UNPLANNED,
                blocked=response.error_code == ExecuteApproach.Result.ERROR_CARTESIAN_INCOMPLETE)

    def _back_out(self, goal_handle, reason):
        """Clear the local scene and pull the tool back from the last stand-off.

        The scene built at a stand-off can put wood against the fingers that
        the plan there did not know of; every plan from that pose then starts
        in collision. Backing straight out undoes the last approach direction.
        """
        if self._last_standoff is None or not self.get_parameter("use_local_scene").value:
            return False
        distance = float(self.get_parameter("back_out_m").value)
        self.get_logger().warn(f"{reason}; backing out {distance:.2f} m")
        try:
            self._trigger(self._scene_clear, self.get_parameter("scene_capture_timeout_s").value)
            # Any free part of the way out helps; the rest may be blocked by wood.
            self._move(backed_off(self._last_standoff, distance),
                       ExecuteApproach.Goal.MOTION_LINEAR, goal_handle,
                       RemovalResult.FAILURE_ABORTED,
                       minimum_fraction=self.get_parameter("back_out_min_fraction").value)
        except StepFailed as failure:
            self.get_logger().warn(f"backing out failed: {failure}")
            return False
        finally:
            self._last_standoff = None
        return True

    def _call_action(self, request, goal_handle):
        if not self._approach.wait_for_server(timeout_sec=5.0):
            raise StepFailed(RemovalResult.FAILURE_PLANNING, "execute_approach is unavailable")
        sent = self._approach.send_goal_async(request)
        remote = self._wait(sent, goal_handle)
        if remote is None or not remote.accepted:
            return None
        outcome = self._wait(remote.get_result_async(), goal_handle, remote)
        return None if outcome is None else outcome.result

    def _now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _wait(self, future, goal_handle, remote=None, extra_s=0.0):
        # On the node's clock: in simulation that runs slower than the wall.
        deadline = self._now_s() + self.get_parameter("step_timeout_s").value + extra_s
        while not future.done():
            if goal_handle.is_cancel_requested or self._now_s() > deadline:
                if remote is not None:
                    # The next goal must not reach move_group before this one
                    # has wound down; it aborts on the overlap.
                    remote.cancel_goal_async()
                    settle = time.monotonic() + 15.0
                    while not future.done() and time.monotonic() < settle:
                        time.sleep(0.02)
                return None
            time.sleep(0.02)
        return future.result()

    def _tool_command(self, command):
        if not self._tool.wait_for_service(timeout_sec=5.0):
            raise StepFailed(RemovalResult.FAILURE_END_EFFECTOR, "set_tool_state is unavailable")
        request = SetToolState.Request()
        request.command = command
        future = self._tool.call_async(request)
        deadline = time.monotonic() + self.get_parameter("step_timeout_s").value
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        response = future.result() if future.done() else None
        if response is None or not response.success:
            raise StepFailed(RemovalResult.FAILURE_END_EFFECTOR,
                             response.message if response else "tool timed out")

    def _build_scene(self, candidate):
        timeout = self.get_parameter("scene_capture_timeout_s").value
        self._scene_target.publish(candidate)
        self._arrival_ready = False
        self._trigger(self._scene_capture, timeout)
        deadline = time.monotonic() + timeout
        while not self._arrival_ready and time.monotonic() < deadline:
            time.sleep(0.05)
        if not self._arrival_ready:
            # The build then falls back to the tree's previous scene, or fails.
            self.get_logger().warn("local scene capture timed out")
        self._trigger(self._scene_build, timeout)

    def _prepare_scene(self, candidate, skip_on_failure=True):
        """Build the target's scene from the current view; never plan without one."""
        try:
            self._build_scene(candidate)
        except StepFailed as failure:
            self.get_logger().warn(f"no scene before the stand-off ({failure})")
            if skip_on_failure:
                raise

    def _apply_link_padding(self):
        links = [name for name in self.get_parameter("link_padding_links").value if name]
        paddings = link_paddings(links, float(self.get_parameter("link_padding_m").value),
                                 self.get_parameter("link_padding_per_link_m").value)
        if self._padding_applied or not paddings:
            return
        scene = PlanningScene(is_diff=True)
        scene.link_padding = [LinkPadding(link_name=name, padding=pad) for name, pad in paddings]
        if not self._apply_scene.wait_for_service(timeout_sec=5.0):
            self.get_logger().warn("/apply_planning_scene is unavailable; links not padded")
            return
        future = self._apply_scene.call_async(ApplyPlanningScene.Request(scene=scene))
        deadline = time.monotonic() + 5.0
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        if future.done() and future.result() is not None and future.result().success:
            self._padding_applied = True
            self.get_logger().info("padded " + ", ".join(f"{name} by {pad:.3f} m"
                                                         for name, pad in paddings))
        else:
            self.get_logger().warn("link padding was not applied")

    def _trigger(self, client, timeout):
        if not client.wait_for_service(timeout_sec=timeout):
            raise StepFailed(RemovalResult.FAILURE_PLANNING, f"{client.srv_name} is unavailable")
        future = client.call_async(Trigger.Request())
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        response = future.result() if future.done() else None
        if response is None or not response.success:
            raise StepFailed(RemovalResult.FAILURE_PLANNING,
                             f"{client.srv_name}: {response.message if response else 'timeout'}")

    @staticmethod
    def _status(goal_handle, feedback, text):
        feedback.status = text
        goal_handle.publish_feedback(feedback)


def main(args=None):
    rclpy.init(args=args)
    node = RemovalExecutorNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
