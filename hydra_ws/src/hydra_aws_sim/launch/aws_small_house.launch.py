"""Hydra on the AWS RoboMaker small house in Gazebo Sim (Harmonic).

A floating RGB-D + ground-truth semantic camera tours the house; Hydra builds a 3D scene graph.
"""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import (
    EnvironmentVariable,
    IfElseSubstitution,
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node, SetRemap
from launch_ros.substitutions import FindPackageShare


def pkg_file(pkg, *path):
    return PathJoinSubstitution([FindPackageShare(pkg), *path])


def generate_launch_description():
    gui = LaunchConfiguration("gui")
    rviz = LaunchConfiguration("rviz")
    drive = LaunchConfiguration("drive")
    spin_at_waypoints = LaunchConfiguration("spin_at_waypoints")
    speed = LaunchConfiguration("speed")
    run_hydra = LaunchConfiguration("run_hydra")
    world = LaunchConfiguration("world")
    waypoints = LaunchConfiguration("waypoints")
    log_path = LaunchConfiguration("log_path")
    map_yaml = LaunchConfiguration("map_yaml")
    headless_rendering = LaunchConfiguration("headless_rendering")

    args = [
        DeclareLaunchArgument("gui", default_value="false", description="Show the Gazebo GUI"),
        DeclareLaunchArgument(
            "rviz", default_value="true", description="Start the hydra visualizer + rviz"
        ),
        DeclareLaunchArgument(
            "drive", default_value="true", description="Run the autonomous tour driver"
        ),
        DeclareLaunchArgument(
            "spin_at_waypoints", default_value="true", description="Rotate 360 deg at each waypoint"
        ),
        DeclareLaunchArgument("speed", default_value="0.35", description="Rig linear speed (m/s)"),
        DeclareLaunchArgument("run_hydra", default_value="true"),
        DeclareLaunchArgument(
            "world", default_value=pkg_file("hydra_aws_sim", "worlds", "small_house_hydra.sdf")
        ),
        DeclareLaunchArgument(
            "waypoints", default_value=pkg_file("hydra_aws_sim", "config", "tour_waypoints.yaml")
        ),
        DeclareLaunchArgument(
            "log_path",
            default_value=[EnvironmentVariable("HOME"), "/.hydra/aws_small_house"],
        ),
        DeclareLaunchArgument(
            "map_yaml",
            default_value=pkg_file(
                "aws_robomaker_small_house_world", "maps", "turtlebot3_waffle_pi", "map.yaml"
            ),
            description="2D map the tour driver plans on",
        ),
        DeclareLaunchArgument(
            "headless_rendering",
            default_value="true",
            description="Without the GUI, render through EGL devices (no display needed). Set false on "
            "WSL2: its GPU is only reachable through the WSLg display (Mesa d3d12)",
        ),
    ]

    # fixed ShoeRack model first, then the upstream AWS models
    resource_path = SetEnvironmentVariable(
        "GZ_SIM_RESOURCE_PATH",
        [
            pkg_file("hydra_aws_sim", "models"),
            ":",
            pkg_file("aws_robomaker_small_house_world", "models"),
            ":",
            EnvironmentVariable("GZ_SIM_RESOURCE_PATH", default_value=""),
        ],
    )

    # gazebo
    gz_sim = IncludeLaunchDescription(
        AnyLaunchDescriptionSource(pkg_file("ros_gz_sim", "launch", "gz_sim.launch.py")),
        launch_arguments={
            "gz_args": IfElseSubstitution(
                gui,
                if_value=["-r ", world],
                else_value=[
                    "-s -r ",
                    IfElseSubstitution(
                        headless_rendering, if_value="--headless-rendering ", else_value=""
                    ),
                    world,
                ],
            ),
            "on_exit_shutdown": "true",
        }.items(),
    )
    gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="gz_bridge",
        parameters=[
            {
                "config_file": pkg_file("hydra_aws_sim", "config", "gz_bridge.yaml"),
                "use_sim_time": True,
            }
        ],
    )

    # TF: map -> odom (GT odometry, identity), base_link -> camera optical frame
    # (gz camera looks along +x)
    map_to_odom = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="map_to_odom",
        arguments=["--frame-id", "map", "--child-frame-id", "odom"],
        parameters=[{"use_sim_time": True}],
    )
    base_to_camera = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="base_to_camera",
        arguments=[
            "--frame-id", "base_link",
            "--child-frame-id", "camera_optical_frame",
            "--roll", "-1.5707963",
            "--yaw", "-1.5707963",
        ],  # fmt: skip
        parameters=[{"use_sim_time": True}],
    )

    # gz rgb8 label image -> mono8 for hydra
    label_relay = Node(
        package="hydra_aws_sim",
        executable="label_relay",
        name="label_relay",
        remappings=[
            ("labels_in", "/rig/semantic/labels_rgb"),
            ("labels_out", "/rig/semantic/image_raw"),
        ],
        parameters=[{"use_sim_time": True}],
    )

    tour_driver = Node(
        condition=IfCondition(drive),
        package="hydra_aws_sim",
        executable="tour_driver",
        name="tour_driver",
        remappings=[
            ("cmd_vel", "/rig/cmd_vel"),
            ("odom", "/rig/odom"),
        ],
        parameters=[
            {
                "use_sim_time": True,
                "map_yaml": map_yaml,
                "waypoints_yaml": waypoints,
                "spin_at_waypoints": spin_at_waypoints,
                "speed": speed,
            }
        ],
    )

    # hydra
    hydra = GroupAction(
        [
            SetRemap("hydra/input/left_cam/rgb/image_raw", "/rig/rgb/image_raw"),
            SetRemap("hydra/input/left_cam/rgb/camera_info", "/rig/rgb/camera_info"),
            SetRemap(
                "hydra/input/left_cam/depth_registered/image_rect", "/rig/depth/image_raw"
            ),
            SetRemap("hydra/input/left_cam/semantic/image_raw", "/rig/semantic/image_raw"),
            IncludeLaunchDescription(
                AnyLaunchDescriptionSource(pkg_file("hydra_ros", "launch", "hydra.launch.yaml")),
                condition=IfCondition(run_hydra),
                launch_arguments={
                    "dataset": "aws_small_house",
                    "use_sim_time": "true",
                    "hydra_config_path": pkg_file(
                        "hydra_aws_sim", "config", "hydra_aws_small_house.yaml"
                    ),
                    "input_config_path": pkg_file("hydra_aws_sim", "config", "ros_input.yaml"),
                    "labelspace": "aws_small_house",
                    "labelspace_path": pkg_file(
                        "hydra_aws_sim", "config", "aws_small_house_label_space.yaml"
                    ),
                    "robot_frame": "base_link",
                    "odom_frame": "odom",
                    "map_frame": "map",
                    "log_path": log_path,
                    "start_visualizer": rviz,
                }.items(),
            ),
        ]
    )

    return LaunchDescription(
        args
        + [
            resource_path,
            gz_sim,
            gz_bridge,
            map_to_odom,
            base_to_camera,
            label_relay,
            tour_driver,
            hydra,
        ]
    )
