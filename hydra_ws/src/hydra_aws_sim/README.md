# hydra_aws_sim

Run [Hydra](https://github.com/MIT-SPARK/Hydra-ROS) in the
[AWS RoboMaker small house](https://github.com/aws-robotics/aws-robomaker-small-house-world)
in **Gazebo Sim (Harmonic)** on ROS 2 Jazzy, with ground-truth semantics.

A floating camera rig (RGB-D + gz `segmentation` camera, 640x480 @ 10 Hz, 80° HFOV, 1 m high)
follows an A*-planned tour through every room. Ground-truth odometry is used as TF.

```
gz sim ──ros_gz_bridge──► /rig/rgb, /rig/depth, /rig/semantic/labels_rgb, /rig/odom, /tf
                          label_relay: labels rgb8 ─► mono8 (/rig/semantic/image_raw)
tour_driver ─► /rig/cmd_vel          hydra_ros ─► 3D scene graph (~/.hydra/aws_small_house)
```

## Run

```bash
cd hydra_ws
colcon build --packages-select aws_robomaker_small_house_world hydra_aws_sim
source install/setup.bash
ros2 launch hydra_aws_sim aws_small_house.launch.yaml               # headless sim + RViz
ros2 launch hydra_aws_sim aws_small_house.launch.yaml gui:=true     # also show Gazebo
ros2 launch hydra_aws_sim aws_small_house.launch.yaml rviz:=false   # fully headless
```

The tour takes ~6 min of sim time. Stop with Ctrl-C; Hydra then writes its outputs to
`log_path` (default `~/.hydra/aws_small_house`). Summarize/plot the result:

```bash
python3 src/hydra_aws_sim/scripts/summarize_dsg.py ~/.hydra/aws_small_house \
  src/hydra_aws_sim/worlds/small_house_hydra.sdf \
  src/aws_small_house/maps/turtlebot3_waffle_pi/map.yaml --plot dsg.png
```

Launch args: `gui`, `rviz`, `drive`, `spin_at_waypoints`, `speed`, `run_hydra`, `world`,
`waypoints`, `log_path`.

## Notes

- `aws_robomaker_small_house_world` (ros2 branch) targets Gazebo Classic; its CMakeLists was
  patched locally to make `gazebo_ros` optional so it builds on Jazzy (it only installs assets).
  Its own `small_house.launch.py` still needs Gazebo Classic and won't work, so use this package's launch file.
- `worlds/small_house_hydra.sdf` is generated:
  `scripts/make_world.py ../aws_small_house/worlds/small_house.world worlds/small_house_hydra.sdf --start 5.2 -1.0 1.0 1.5708`.
  It adds gz-sim system plugins, a `Label` plugin per model (classes in
  `hydra_aws_sim/labels.py`, also the source of `config/aws_small_house_label_space.yaml`),
  a 4 ms physics step, and the camera rig.
- `models/aws_robomaker_residential_ShoeRack_01` overrides the upstream model, which has an
  inertia typo (`ixx` given twice, no `izz`) that makes gz sim refuse to load the world.
- Portrait/photo textures don't resolve (upstream relative paths are broken). This only affects
  how they look; their geometry and labels are fine.
- If you run two sims at once, give each a different `ROS_DOMAIN_ID` **and** `GZ_PARTITION`,
  or their `/tf` and image topics get mixed together.
