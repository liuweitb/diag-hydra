"""Repository paths and the shared label space (single source of truth: hydra_aws_sim/labels.py)."""
import importlib.util
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
HYDRA_WS = REPO / "hydra_ws"
SIM_PKG = HYDRA_WS / "src" / "hydra_aws_sim"
AWS_PKG = HYDRA_WS / "src" / "aws_small_house"

BASE_WORLD = SIM_PKG / "worlds" / "small_house_hydra.sdf"
MAP_YAML = AWS_PKG / "maps" / "turtlebot3_waffle_pi" / "map.yaml"
AWS_MODELS = AWS_PKG / "models"

SCENES_DIR = REPO / "scenes"            # tracked: hand-editable specs + room polygons
SPECS_DIR = SCENES_DIR / "specs"
ROOMS_YAML = SCENES_DIR / "rooms.yaml"
LAYOUTS_YAML = SCENES_DIR / "layouts.yaml"   # curated per-room furniture layouts + furniture groups
DATASET_DIR = REPO / "dataset"          # untracked: generated worlds, GT, DSGs
VARIANTS_OUT = DATASET_DIR / "scenes"


def _load_labels():
    spec = importlib.util.spec_from_file_location("hydra_aws_sim_labels", SIM_PKG / "hydra_aws_sim" / "labels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


labels = _load_labels()
LABEL_NAMES = {i: n for i, n, _, _ in labels.LABELS}
OBJECT_LABELS = {i for i, _, o, _ in labels.LABELS if o}
label_for_model = labels.label_for_model
