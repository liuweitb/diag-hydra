#!/usr/bin/env bash
# Fetch the PAL TIAGo description (Apache-2.0, ROS 2 humble-devel branches, pinned commits) and build a
# Gazebo Sim model of TIAGo for the navigation demo. No build or install of the PAL packages is needed:
# a symlink ament index lets xacro resolve $(find ...).
#
# Usage: setup_tiago.sh            -> hydra_ws/third_party/tiago_model/{model.sdf,model.config}
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
TP=$(cd "$HERE/../../.." && pwd)/third_party
mkdir -p "$TP"; cd "$TP"
while read -r repo sha; do
    if [ ! -d "$repo" ]; then
        git clone -q -b humble-devel "https://github.com/pal-robotics/$repo.git"
    fi
    git -C "$repo" fetch -q --depth 1 origin "$sha" 2>/dev/null || true
    git -C "$repo" checkout -q "$sha"
done <<'PINS'
tiago_robot 734095ca1844d989c50033833b90c44f6a9264b1
pmb2_robot e6584136f15356b8f4944c25d70fb8689e3355af
pal_urdf_utils f5871001173e140b48d7a41debf04cc76babf1d2
pal_gripper b6352e3ee7e509bde9aaf2f9cbd861529ae8498a
pal_hey5 344de441fa3c378573dd7f6e04dc7ec4f8cb0cab
PINS

# symlink ament index so xacro's $(find pkg) works without building
rm -rf prefix; mkdir -p prefix/share/ament_index/resource_index/packages
find . -name package.xml -not -path "./prefix/*" | while read -r px; do
    name=$(grep -oP '(?<=<name>)[^<]+' "$px")
    ln -s "$TP/$(dirname "$px")" "prefix/share/$name"
    touch "prefix/share/ament_index/resource_index/packages/$name"
done
set +u; source /opt/ros/jazzy/setup.bash; set -u
export AMENT_PREFIX_PATH=$TP/prefix:$AMENT_PREFIX_PATH
xacro tiago_robot/tiago_description/robots/tiago.urdf.xacro \
    end_effector:=pal-gripper laser_model:=no-laser ft_sensor:=no-ft-sensor camera_model:=orbbec-astra \
    gazebo_version:=gazebo use_sim_time:=true > tiago.urdf
/usr/bin/python3 "$HERE/make_tiago_model.py" tiago.urdf "$TP/prefix/share" "$TP/tiago_model"
