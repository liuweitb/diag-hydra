# diag-hydra

**Why did the robot go to the wrong object?** A robot follows an instruction ("Find the trash can
next to the table in the kitchen") using a 3D scene graph built by
[Hydra](https://github.com/MIT-SPARK/Hydra-ROS) and an LLM navigator. When it fails, we estimate the
probability of each of 7 error types (stale graph, missed detection, misclassification, room
segmentation, ambiguous instruction, retrieval failure, LLM reasoning). Errors are injected on purpose,
so every failure has ground-truth labels. Overview: [`docs/pipeline.md`](docs/pipeline.md).

```
scene variants ─► Gazebo + Hydra ─► scene graphs ─► tasks + error injection ─► LLM navigator ─► failed episodes ─► attributors
```

## Key results

855 failed episodes, 13 house variants, `gpt-5.4-nano` navigator, scene-grouped 4-fold CV
([full results](docs/results_cloud/results.md)).

| Attributor | mAP | AUROC | Top-1 hit | Cost / episode |
|---|---|---|---|---|
| (a) Rules | 0.538 | 0.662 | 0.687 | < 1 ms |
| **(b) Logistic regression on 29 evidence features** | **0.720** | **0.844** | **0.807** | < 1 ms |
| (c) LLM attributor (`gpt-5.4-nano`, best prompt) | 0.413 | 0.622 | 0.607 | ~0.8 s |
| (d) Oracle replay (uses ground truth) | 0.595 | 0.712 | 0.780 | ~9 navigator runs |

- Cheap evidence features beat the LLM attributor: the top-ranked cause is a true cause in 81% of failures.
- Retrieval and room errors are easy (AUROC 1.00 / 0.92); a stale graph is hardest (0.57).
- Navigation success falls from 80% (clean) to 0–20% with most injected errors.

## Setup

Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, [`uv`](https://docs.astral.sh/uv/), a GPU, and an
OpenAI-compatible API key.

```bash
sudo apt install ros-jazzy-ros-gz python3-numpy python3-scipy python3-pil python3-yaml python3-matplotlib
git submodule update --init --recursive
git clone -b ros2 https://github.com/aws-robotics/aws-robomaker-small-house-world.git hydra_ws/src/aws_small_house
sed -i 's/find_package(gazebo_ros REQUIRED)/find_package(gazebo_ros QUIET)/' hydra_ws/src/aws_small_house/CMakeLists.txt
sed -i 's/^ament_export_dependencies(gazebo_ros)$/if(gazebo_ros_FOUND)\n  ament_export_dependencies(gazebo_ros)\nendif()/' hydra_ws/src/aws_small_house/CMakeLists.txt
(cd hydra_ws && source /opt/ros/jazzy/setup.bash && colcon build)   # re-run until it finishes cleanly
uv sync && uv run pytest -q
cp .env.example .env    # set DIAG_LLM_API_KEY (or DIAG_LLM_BACKEND=ollama for local models)
```

## Run

All outputs go to `dataset/`; each step reads the previous one.

```bash
S="v000 v001 v002 v003 v004 v005 v006 v007 v008 v009 v010 v011 v012"
D=dataset/episodes/dataset_cloud.jsonl

# 1. Build scene variants (worlds, ground truth, camera tours)
uv run diag-scene build --all

# 2. Build Hydra scene graphs (~6 min per scene)
source /opt/ros/jazzy/setup.bash && source hydra_ws/install/setup.bash
hydra_ws/src/hydra_aws_sim/scripts/run_variants.sh dataset/scenes/v0{00,01,02,03,04,05,06,07,08,09,10,11,12}

# 3. Generate tasks and the error-injected episode dataset
uv run diag-nav tasks --scenes $S
uv run diag-nav dataset --scenes $S --per-category 40 --out $D

# 4. Attribute errors and write the report
uv run diag-attrib llm    --dataset $D --prompt few_evidence --readout logprob
uv run diag-attrib oracle --dataset $D --shapley 40
uv run diag-attrib report --dataset $D --out docs/results_cloud
```

Demos:

```bash
uv run diag-attrib demo --dataset $D --random 0           # one failure, end to end in the terminal
hydra_ws/src/hydra_aws_sim/scripts/setup_tiago.sh         # once
uv run diag-attrib sim-demo --dataset $D --episode <id>   # replay it in Gazebo with a TIAGo robot
```

## More

- [`docs/pipeline.md`](docs/pipeline.md): how the project works
- [`scenes/README.md`](scenes/README.md): editing scene variants
- [`hydra_ws/src/hydra_aws_sim/README.md`](hydra_ws/src/hydra_aws_sim/README.md): simulator details and troubleshooting
- `.env.example`: LLM settings (any OpenAI-compatible endpoint, or local Ollama)
