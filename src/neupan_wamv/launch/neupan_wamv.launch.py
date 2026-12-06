"""
One-shot launch for NeuPAN 3-DOF navigation of the WAM-V in Gazebo:
Gazebo world + ros_gz bridge (from wamv_gz) + neupan planner node
+ lidar static TF + RViz.

Usage:
    ros2 launch neupan_wamv neupan_wamv.launch.py
    ros2 launch neupan_wamv neupan_wamv.launch.py rviz:=false
"""

from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            EmitEvent, IncludeLaunchDescription)
from launch.conditions import IfCondition
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_wamv_gz = FindPackageShare('wamv_gz')
    pkg_neupan_wamv = FindPackageShare('neupan_wamv')

    planner_config = LaunchConfiguration('planner_config')
    use_rviz = LaunchConfiguration('rviz')
    python_exec = LaunchConfiguration('python_exec')
    vision_detector = LaunchConfiguration('vision_detector')

    return LaunchDescription([
        DeclareLaunchArgument(
            'planner_config',
            default_value=PathJoinSubstitution(
                [pkg_neupan_wamv, 'config', 'planner_usv3dof.yaml']),
            description='NeuPAN planner yaml config'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument(
            'headless_rendering', default_value='false',
            description='Use OGRE2 EGL without an X server; implies headless'),
        # HSV covers the fixed orange buoy class. Demo vessel positions also
        # arrive through odometry; use the YOLO channel for visual boat detection.
        DeclareLaunchArgument('vision_detector', default_value='both'),
        DeclareLaunchArgument('require_vision', default_value='true',
            description='Require fresh processed camera frames in this vision-dependent world'),
        # This launch loads wamv_world.sdf, whose orange buoys are fixed models.
        DeclareLaunchArgument(
            'hsv_static_obstacles', default_value='true',
            description='Treat HSV detections as fixed buoys in this world; disable for moving color targets'),
        # neupan 的依赖 (torch/cvxpy/...) 安装在 venv 中，节点必须用该解释器运行
        # (venv 需开启 include-system-site-packages 以便找到 rclpy)
        DeclareLaunchArgument(
            'python_exec',
            default_value='/home/lee/gazebo_pro/venv/bin/python3',
            description='Python interpreter used to run the neupan node'),

        # make the local neupan package importable
        AppendEnvironmentVariable('PYTHONPATH', '/home/lee/gazebo_pro'),

        # Gazebo world + ros_gz parameter bridge
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([pkg_wamv_gz, 'launch', 'wamv_launch.py'])),
            launch_arguments={
                'headless': LaunchConfiguration('headless'),
                'headless_rendering': LaunchConfiguration('headless_rendering'),
            }.items(),
        ),

        # bridge the simulation clock so all ROS nodes share gz sim time
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            name='clock_bridge',
            arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
            output='screen',
        ),

        # A separate process revokes cached thrust if the controller stalls/exits.
        Node(
            package='neupan_wamv',
            executable='thrust_guard',
            name='thrust_guard',
            output='screen',
            parameters=[{'use_sim_time': True, 'command_timeout': 0.5}],
            # A crashed guard cannot clear Gazebo's cached Float64 commands.
            on_exit=[EmitEvent(event=Shutdown(reason='Thrust guard exited; stopping navigation'))],
        ),

        # NeuPAN 3-DOF MPC planner node
        Node(
            package='neupan_wamv',
            executable='neupan_node',
            name='neupan_wamv',
            output='screen',
            prefix=python_exec,
            parameters=[{
                'use_sim_time': True,
                'planner_config': planner_config,
                'odom_topic': '/wamv/ground_truth/odometry',
                'scan_topic': '/wamv/sensors/front_lidar/scan',
                'thrust_command_topic': '/wamv/thrusters/command',
                'applied_thrust_topic': '/wamv/thrusters/applied',
                'odom_timeout': 0.5,
                'scan_timeout': 0.5,
                'require_scan': True,
                'require_vision': ParameterValue(LaunchConfiguration('require_vision'), value_type=bool),
                # This world's fixed orange buoy class has radius 0.3 m.
                'vision_static_object_radius': 0.3,
                'vision_static_position_padding': 0.05,
                'map_frame': 'map',
                'base_frame': 'wamv/base_link',
                'scan_offset': [0.7, 0.0, 0.0],
                'scan_downsample': 6,
                'require_goal': True,
                'publish_tf': True,
                # COLREGs: rule-shaped virtual obstacle points for target vessels
                'enable_colregs': True,
                'target_odom_topics': ['/target_vessel_1/odometry'],
                'colregs_always_give_way': True,   # cautious USV always gives way
                'colregs_d_safe': 14.0,
                'colregs_t_horizon': 20.0,
                'colregs_keep_radius': 4.5,
                'colregs_act_range': 40.0,
                # Demo target collision: centered 4 x 1.6 m box; circumscribed
                # radius rounded up, plus position allowance. Update for other assets.
                'target_footprint_radius': 2.155,
                'target_footprint_padding': 0.05,
            }],
        ),

        # vision obstacle detector: bow camera -> HSV mock detection -> IPM
        # pseudo-3D points on the water plane (PointCloud2, base frame)
        Node(
            package='neupan_wamv',
            executable='vision_detector',
            name='vision_detector',
            output='screen',
            prefix=python_exec,
            parameters=[{
                'use_sim_time': True,
                'image_topic': '/wamv/sensors/camera/front/image',
                'camera_info_topic': '/wamv/sensors/camera/front/camera_info',
                'depth_topic': '/wamv/sensors/camera/front/depth',
                'odom_topic': '/wamv/ground_truth/odometry',
                'water_level': 0.0,
                'base_frame': 'wamv/base_link',
                # depth (RGBD) ranging with IPM fallback; 'ipm' for legacy behavior
                'ranging': 'depth_ipm',
                # camera mounting, from wamv.sdf front_camera_sensor <pose>
                'cam_x': 0.75,
                'cam_y': 0.1,
                'cam_z': 1.5,
                'cam_pitch': 0.261799,
                # dual channel: HSV (orange buoys) + YOLO26 (COCO boat etc.)
                'detector': vision_detector,
                'hsv_lower': [5, 120, 120],
                'hsv_upper': [25, 255, 255],
                'hsv_static_obstacles': ParameterValue(
                    LaunchConfiguration('hsv_static_obstacles'), value_type=bool),
                'yolo_model': '',  # empty -> <package share>/models/yolo26n.pt
                'yolo_conf': 0.4,
                'yolo_imgsz': 416,
                'yolo_classes': [8],   # COCO: boat
                'yolo_device': 'cpu',  # CUDA 驱动在本机不稳定，CPU 42ms/帧足够
                'max_range': 60.0,
                'process_rate': 10.0,
            }],
        ),

        # static TF: base_link -> lidar sensor frame
        # (gz frame id is <model>/<link>/<sensor> prefixed again with the model
        #  scoped link name, verified at runtime: wamv/wamv/base_link/lidar_wamv_sensor)
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='lidar_static_tf',
            arguments=['--x', '0.7', '--y', '0', '--z', '1.8',
                       '--frame-id', 'wamv/base_link',
                       '--child-frame-id', 'wamv/wamv/base_link/lidar_wamv_sensor'],
        ),

        # RViz
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            condition=IfCondition(use_rviz),
            parameters=[{'use_sim_time': True}],
            arguments=['-d', PathJoinSubstitution(
                [pkg_neupan_wamv, 'rviz', 'neupan_wamv.rviz'])],
            output='screen',
        ),
    ])
