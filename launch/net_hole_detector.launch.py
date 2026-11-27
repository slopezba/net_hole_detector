"""Perception using the original PT model; cirtesub right wrist camera by default."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory('net_hole_detector')
    defaults = {
        'namespace': '/cirtesub/net_hole_detector',
        'image_topic': '/cirtesub/wrist_right_camera/camera/image_color',
        'camera_info_topic': '/cirtesub/wrist_right_camera/camera/camera_info',
        'params_file': os.path.join(share, 'config', 'net_hole_detector.yaml'),
        'model_path': os.path.join(share, 'weights', 'yolov8_hole_detector_5_best.pt'),
        'image_transport': 'raw', 'use_sim_time': 'false',
        'is_rectified': 'false', 'device': 'cpu',
        'target_frame': 'world_ned',
        'confidence_weight_percent': '50.0',
        'distance_scale_m': '1.0',
        'mesh_cell_size_m': '0.015',
    }
    declarations = [DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()]
    overrides = {
        k: ParameterValue(LaunchConfiguration(k), value_type=t)
        for k, t in (
            ('model_path', str), ('image_transport', str), ('device', str),
            ('use_sim_time', bool), ('is_rectified', bool),
            ('target_frame', str),
            ('confidence_weight_percent', float), ('distance_scale_m', float),
            ('mesh_cell_size_m', float),
        )
    }
    return LaunchDescription(declarations + [Node(
        package='net_hole_detector', executable='detector_node.py',
        name='net_hole_detector', namespace=LaunchConfiguration('namespace'),
        output='screen', parameters=[LaunchConfiguration('params_file'), overrides],
        remappings=[
            ('image', LaunchConfiguration('image_topic')),
            ('image/compressed', [LaunchConfiguration('image_topic'), '/compressed']),
            ('camera_info', LaunchConfiguration('camera_info_topic')),
        ],
    )])
