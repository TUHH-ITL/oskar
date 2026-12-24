from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution


def generate_launch_description():
    params = PathJoinSubstitution([
        FindPackageShare('oskar_scene'), 'config', 'scene.yaml'])
    return LaunchDescription([
        # /scene/map_cloud with obstacle_map.launch.py: nvblox replaces the wood memory.
        DeclareLaunchArgument('map_cloud_topic', default_value=''),
        Node(
            package='oskar_scene',
            executable='local_scene_node',
            name='local_scene_node',
            namespace='scene',
            output='screen',
            parameters=[params, {'map_cloud_topic': LaunchConfiguration('map_cloud_topic')}]),
    ])
