#!/usr/bin/env bash
# Build the Hydra DSG for each built scene variant, one headless tour each (~6 min per variant).
#
# Usage: run_variants.sh [--force] <variant dir> [<variant dir> ...]
#   e.g. run_variants.sh dataset/scenes/v001 dataset/scenes/v002
# A variant dir is produced by `uv run diag-scene build <id>` and holds world.sdf + gt.json.
# The DSG goes to <variant dir>/hydra/ (backend/dsg.json, ...); a summary to <variant dir>/summary.{txt,json}.
# Variants that already have hydra/backend/dsg.json are skipped unless --force is given.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
FORCE=0
[ "${1:-}" = "--force" ] && { FORCE=1; shift; }
[ $# -ge 1 ] || { sed -n '2,9p' "$0"; exit 1; }

if ! ros2 pkg prefix hydra_aws_sim >/dev/null 2>&1; then
    echo "source /opt/ros/jazzy/setup.bash and hydra_ws/install/setup.bash first"; exit 1
fi
MAP_YAML=$(ros2 pkg prefix aws_robomaker_small_house_world)/share/aws_robomaker_small_house_world/maps/turtlebot3_waffle_pi/map.yaml

fails=0
for dir in "$@"; do
    dir=$(realpath "$dir")
    id=$(basename "$dir")
    if [ ! -f "$dir/world.sdf" ]; then echo "[$id] no world.sdf, run diag-scene build $id"; fails=$((fails+1)); continue; fi
    if [ -f "$dir/hydra/backend/dsg.json" ] && [ $FORCE = 0 ]; then echo "[$id] DSG exists, skipping"; continue; fi
    rm -rf "$dir/hydra"
    echo "[$id] $(date +%T) running tour"
    start=$(date +%s)
    "$HERE/run_tour.sh" "$dir/world.sdf" "$dir/hydra" 15
    rc=$?
    echo "[$id] tour exit $rc after $(( $(date +%s) - start )) s"
    if [ -f "$dir/hydra/backend/dsg.json" ]; then
        python3 "$HERE/summarize_dsg.py" "$dir/hydra" "$dir/world.sdf" "$MAP_YAML" \
            --gt "$dir/gt.json" --json "$dir/summary.json" --plot "$dir/dsg.png" | tee "$dir/summary.txt"
    fi
    [ $rc = 0 ] || fails=$((fails+1))
done
exit $fails
