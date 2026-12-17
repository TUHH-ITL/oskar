#!/usr/bin/env python3
"""The whole pruning phase against the Isaac Sim orchard.

thin:=false   drive and scan each tree; the arm is commanded directly.
thin:=true    also decide and remove: brings up the thinning decision and the
              MoveIt stack, and hands the scan to the arm's trajectory
              controller so only one thing commands the arm.
"""

from pathlib import Path

from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def share(package, *parts):
    return str(Path(get_package_share_directory(package), *parts))


def launch_setup(context):
    thin = context.launch_configurations["thin"] == "true"
    orchard = context.launch_configurations["orchard_params"]
    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                share("oskar_online_perception", "launch", "perception_sim.launch.py")),
            launch_arguments={
                "scan_command_mode": "trajectory" if thin else "joint_commands",
                "scan_collision_check_service": "/check_state_validity" if thin else "",
                "rviz": context.launch_configurations["rviz"],
                **({"orchard_params": orchard} if orchard else {}),
            }.items()),
        Node(package="oskar_mission", executable="mission_node", name="mission_node",
             parameters=[share("oskar_mission", "config", "mission_sim.yaml"),
                         *([orchard] if orchard else []),
                         {"thin_trees": thin}],
             output="screen"),
    ]
    if thin:
        actions += [
            Node(package="oskar_thinning_decision", executable="thinning_decision_node",
                 name="thinning_decision_node", parameters=[{"use_sim_time": True}],
                 output="screen"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    share("oskar_removal", "launch", "removal_sim.launch.py")),
                launch_arguments={
                    "hardware": "isaac",
                    "local_scene": context.launch_configurations["local_scene"],
                    "wood_only": context.launch_configurations["wood_only"],
                    "wood_source": context.launch_configurations["wood_source"],
                    "remember_tree_views":
                        context.launch_configurations["remember_tree_views"],
                    "remember_all_views":
                        context.launch_configurations["remember_all_views"],
                    "scene_input": context.launch_configurations["scene_input"],
                    "robot_padding": context.launch_configurations["robot_padding"],
                    "arm_padding": context.launch_configurations["arm_padding"],
                    "arm_padding_links": context.launch_configurations["arm_padding_links"],
                    **({"orchard_params": orchard} if orchard else {}),
                }.items()),
        ]
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("arm_padding", default_value="0.0",
                              description="m added around the arm_padding_links"),
        DeclareLaunchArgument("arm_padding_links",
                              default_value="shoulder_link,upper_arm_link,forearm_link",
                              description="comma-separated links that arm_padding applies to"),
        DeclareLaunchArgument("robot_padding", default_value="0.0",
                              description="m added around every robot link in MoveIt's "
                                          "collision checks against the world"),
        DeclareLaunchArgument("thin", default_value="false",
                              description="decide and remove after each scan"),
        DeclareLaunchArgument("local_scene", default_value="false",
                              description="rebuild a target-carved octomap before each approach"),
        DeclareLaunchArgument("wood_only", default_value="false",
                              description="with local_scene: only trunk and branches "
                                          "go into the octomap"),
        DeclareLaunchArgument("wood_source", default_value="labels",
                              description="with wood_only: labels (Isaac ground truth) "
                                          "or model (wood segmentation)"),
        DeclareLaunchArgument("remember_tree_views", default_value="false",
                              description="with local_scene: keep earlier targets' views "
                                          "of the same tree in each scene"),
        DeclareLaunchArgument("scene_input", default_value="updater",
                              description="with local_scene: updater (MoveIt's point cloud "
                                          "updater) or direct (octomap built from the views)"),
        DeclareLaunchArgument("remember_all_views", default_value="false",
                              description="with local_scene: keep every view, the scan's "
                                          "too, in each scene"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("orchard_params", default_value="",
                              description="parameter file for another orchard scene, "
                                          "layered over the sim configs (/** wildcard)"),
        OpaqueFunction(function=launch_setup),
    ])
