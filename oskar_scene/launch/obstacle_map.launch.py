"""Obstacle map on the Orin: obstacle mask, masked depth, nvblox, its occupied voxels.

local_scene_node takes the result with map_cloud_topic:=/scene/map_cloud.
The camera (ZED) and the robot TF come from elsewhere.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    arg = LaunchConfiguration
    image = arg('image_topic')
    depth = arg('depth_topic')
    info = arg('camera_info_topic')
    return LaunchDescription([
        DeclareLaunchArgument('image_topic', default_value='/zed/zed_node/rgb/color/rect/image'),
        DeclareLaunchArgument('depth_topic', default_value='/zed/zed_node/depth/depth_registered'),
        DeclareLaunchArgument('camera_info_topic', default_value='/zed/zed_node/depth/camera_info'),
        DeclareLaunchArgument('map_frame', default_value='odom'),
        DeclareLaunchArgument('center_frame', default_value='base_link'),
        DeclareLaunchArgument('mask_rate_hz', default_value='5.0'),
        DeclareLaunchArgument('map_rate_hz', default_value='4.0'),
        DeclareLaunchArgument('mask_model', default_value='obstacle_segformer_v2_960_orin'),
        Node(
            package='oskar_scene', executable='wood_mask_node', name='obstacle_mask_node',
            output='screen',
            parameters=[{
                'model': arg('mask_model'),
                'min_half_width_m': 0.0,  # wires are thinner than any wood filter
                'max_rate_hz': arg('mask_rate_hz'),
                'image_topic': image, 'depth_topic': depth, 'camera_info_topic': info,
                'mask_topic': '/scene/obstacle_mask'}]),
        Node(
            package='oskar_scene', executable='masked_depth_node', name='masked_depth_node',
            output='screen',
            parameters=[{
                'depth_topic': depth, 'camera_info_topic': info,
                'mask_topic': '/scene/obstacle_mask',
                'masked_depth_topic': '/scene/obstacle_depth',
                'masked_camera_info_topic': '/scene/obstacle_depth/camera_info'}]),
        Node(
            package='nvblox_ros', executable='nvblox_node', name='nvblox_node',
            output='screen',
            parameters=[{
                'global_frame': arg('map_frame'), 'use_color': False, 'use_depth': True,
                'esdf_mode': '3d'}],
            remappings=[
                ('camera_0/depth/image', '/scene/obstacle_depth'),
                ('camera_0/depth/camera_info', '/scene/obstacle_depth/camera_info')]),
        Node(
            package='oskar_scene', executable='nvblox_scene_node', name='nvblox_scene_node',
            output='screen',
            parameters=[{'map_frame': arg('map_frame'), 'center_frame': arg('center_frame'),
                         'rate_hz': arg('map_rate_hz')}]),
    ])
