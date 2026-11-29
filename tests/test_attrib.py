import json

import numpy as np
import pytest

from diag.attrib.baselines import LogRegAttributor, RuleAttributor, rule_fires
from diag.attrib.features import FEATURES, episode_graph, features
from diag.attrib.llm_attrib import PlattPerType, bool_probs
from diag.attrib.metrics import cooccurrence_confusion, ece, evaluate
from diag.labels import ERROR_TYPES

TYPES = ["a", "b"]


def test_metrics_perfect_and_constant():
    Y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    r = evaluate(Y, Y.astype(float), TYPES)
    assert r["mAP"] == pytest.approx(1) and r["mean_auroc"] == pytest.approx(1)
    assert r["subset_accuracy"] == 1 and r["hamming_loss"] == 0 and r["micro_f1"] == 1
    assert r["mean_brier"] < 1e-9 and r["mean_ece"] < 1e-5
    r = evaluate(Y, np.full(Y.shape, 0.5), TYPES)
    assert r["mean_auroc"] == pytest.approx(0.5) and r["mean_brier"] == pytest.approx(0.25)
    assert r["mean_nll"] == pytest.approx(np.log(2))


def test_ece_known_value():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.95, 0.95, 0.05, 0.05])       # two bins, each observed 0.5 vs predicted 0.95 / 0.05
    assert ece(y, p) == pytest.approx(0.45)


def test_cooccurrence_confusion_rows():
    Y = np.array([[1, 0], [1, 1]])
    P = np.array([[0.9, 0.8], [0.9, 0.1]])
    C = cooccurrence_confusion(Y, P, TYPES)
    assert C[0].tolist() == [1.0, 0.5] and C[1].tolist() == [1.0, 0.0]


def test_platt_and_logreg_learn_a_separable_signal():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (300, 2))
    raw = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.05, y.shape), 0, 1)
    cal = PlattPerType().fit(raw, y).predict_proba(raw)
    assert evaluate(y, cal, TYPES)["mean_auroc"] > 0.99
    X = np.c_[y + rng.normal(0, 0.1, y.shape), rng.normal(size=(300, 3))]
    P = LogRegAttributor().fit(X, y).predict_proba(X)
    assert evaluate(y, P, TYPES)["mean_auroc"] > 0.99 and P.shape == y.shape


def test_bool_probs_reads_true_false_logprobs():
    def tok(t, alts):
        return dict(token=t, logprob=0.0, top_logprobs=[dict(token=a, logprob=np.log(p)) for a, p in alts])
    toks = [tok('{"', []), tok("stale_graph", []), tok('":', []), tok(" true", [(" true", 0.6), (" false", 0.2)]),
            tok(',"', []), tok("missed_detection", []), tok('":', []), tok("false", [("false", 0.9), ("true", 0.1)])]
    p = bool_probs(toks, "")
    assert p["stale_graph"] == pytest.approx(0.75) and p["missed_detection"] == pytest.approx(0.1)


# --- leakage: features must not depend on ground truth -----------------------------------------
GT_FIELDS = ("labels", "evidence", "injection_verified", "planned", "target_id", "target_ids", "goal",
             "distance_to_goal", "scene", "injected_errors", "task_id")


@pytest.fixture(scope="module")
def v1():
    from diag.paths import DATASET_DIR
    p = DATASET_DIR / "episodes" / "dataset_v1.jsonl"
    if not p.exists():
        pytest.skip("dataset_v1 not built")
    from diag.dsg import load_dsg, scene_dsg_path
    eps = [json.loads(l) for _, l in zip(range(150), open(p))]
    scenes = {e["build_scene"] for e in eps}
    missing = sorted(s for s in scenes if not scene_dsg_path(s).exists())
    if missing:
        pytest.skip(f"dataset_v1 needs the DSGs of {missing} (rebuild them with run_variants.sh)")
    stale = sorted(s for s in scenes if scene_dsg_path(s).stat().st_mtime > p.stat().st_mtime)
    if stale:
        pytest.skip(f"dataset_v1 predates the rebuilt DSGs of {stale} (node ids changed); regenerate it")
    graphs = {(s, m): load_dsg(scene_dsg_path(s), s, m) for s in scenes for m in ("hydra", "oracle")}
    return eps, graphs


def test_features_ignore_ground_truth_fields(v1):
    eps, graphs = v1
    for e in eps:
        sg = episode_graph(e, graphs)
        stripped = {k: v for k, v in e.items() if k not in GT_FIELDS}
        assert features(stripped, sg) == features(e, sg)


def test_rules_shape(v1):
    from diag.attrib.features import feature_matrix
    eps, graphs = v1
    X = feature_matrix(eps, graphs)
    assert X.shape == (len(eps), len(FEATURES))
    assert rule_fires(X).shape == (len(eps), len(ERROR_TYPES))
    Y = np.array([[e["labels"][t] for t in ERROR_TYPES] for e in eps])
    P = RuleAttributor().fit(X, Y).predict_proba(X)
    assert ((P > 0) & (P < 1)).all()
