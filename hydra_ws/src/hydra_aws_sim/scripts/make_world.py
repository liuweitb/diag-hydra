#!/usr/bin/env python3
"""Port the AWS RoboMaker small house (Gazebo Classic) world to Gazebo Sim.

- adds the gz-sim system plugins (physics, sensors, scene broadcaster, ...)
- attaches a gz-sim Label plugin to every model (ground-truth semantics)
- adds a floating RGB-D + semantic segmentation camera rig driven by cmd_vel

Usage: make_world.py <aws small_house.world> <output.sdf>
"""
import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hydra_aws_sim.labels import label_for_model  # noqa: E402

WORLD_PLUGINS = """
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
"""

CAMERA_COMMON = """
          <pose>0 0 0 0 0 0</pose>
          <always_on>1</always_on>
          <update_rate>{rate}</update_rate>
          <gz_frame_id>camera_optical_frame</gz_frame_id>
          <camera>
            <horizontal_fov>{hfov}</horizontal_fov>
            <image><width>{width}</width><height>{height}</height>{fmt}</image>
            <clip><near>0.05</near><far>20.0</far></clip>
            {extra}
          </camera>
"""

RIG = """
    <model name="camera_rig">
      <pose>{x} {y} {z} 0 0 {yaw}</pose>
      <link name="base_link">
        <gravity>false</gravity>
        <inertial>
          <mass>1.0</mass>
          <inertia><ixx>0.01</ixx><iyy>0.01</iyy><izz>0.01</izz></inertia>
        </inertial>
        <visual name="body">
          <geometry><box><size>0.05 0.15 0.05</size></box></geometry>
          <material><diffuse>0.1 0.1 0.8 1</diffuse></material>
        </visual>
        <sensor name="rgbd" type="rgbd_camera">
          <topic>rig/rgbd</topic>{rgbd}
        </sensor>
        <sensor name="semantic" type="segmentation">
          <topic>rig/semantic</topic>{seg}
        </sensor>
      </link>
      <plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl">
        <topic>/rig/cmd_vel</topic>
      </plugin>
      <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
        <dimensions>3</dimensions>
        <odom_frame>odom</odom_frame>
        <robot_base_frame>base_link</robot_base_frame>
        <odom_topic>/rig/odom</odom_topic>
        <tf_topic>/rig/tf</tf_topic>
        <odom_publish_frequency>100</odom_publish_frequency>
      </plugin>
    </model>
"""


def label_plugin(label):
    return (
        '\n        <plugin filename="gz-sim-label-system" name="gz::sim::systems::Label">'
        f"<label>{label}</label></plugin>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--hfov", type=float, default=1.3962634)  # 80 deg
    parser.add_argument("--rate", type=float, default=10.0)
    parser.add_argument("--start", type=float, nargs=4, default=[0.0, 0.0, 1.0, 0.0],
                        metavar=("X", "Y", "Z", "YAW"))
    args = parser.parse_args()

    world = pathlib.Path(args.input).read_text()

    # gz-sim plugins right after <world ...>
    world, n = re.subn(r"(<world name='[^']*'>)", r"\1" + WORLD_PLUGINS, world, count=1)
    assert n == 1, "could not find <world> tag"

    # ground-truth semantic label on every top-level model
    unlabeled = []

    def add_label(match):
        block, name = match.group(0), match.group(1)
        label = label_for_model(name)
        if label is None or "</include>" not in block:
            unlabeled.append(name)
            return block
        # the plugin must live inside <include> so it attaches to the model owning the visuals
        return block.replace("</include>", label_plugin(label) + "\n        </include>", 1)

    world = re.sub(r"<model name='([^']+)'>.*?</model>", add_label, world, flags=re.S)

    # all models are static and the rig has no collisions: 1 kHz physics is wasted work
    world = world.replace("<max_step_size>0.001</max_step_size>", "<max_step_size>0.004</max_step_size>")
    world = world.replace("<real_time_update_rate>1000</real_time_update_rate>",
                          "<real_time_update_rate>250</real_time_update_rate>")

    common = dict(rate=args.rate, hfov=args.hfov, width=args.width, height=args.height)
    rgbd = CAMERA_COMMON.format(**common, fmt="<format>R8G8B8</format>",
                                extra="<depth_camera><clip><near>0.05</near><far>20.0</far></clip></depth_camera>")
    seg = CAMERA_COMMON.format(**common, fmt="", extra="<segmentation_type>semantic</segmentation_type>")
    x, y, z, yaw = args.start
    rig = RIG.format(x=x, y=y, z=z, yaw=yaw, rgbd=rgbd, seg=seg)
    world = world.replace("</world>", rig + "  </world>")

    pathlib.Path(args.output).write_text(world)
    print(f"wrote {args.output}")
    if unlabeled:
        print(f"WARNING: unlabeled models: {unlabeled}")


if __name__ == "__main__":
    main()
