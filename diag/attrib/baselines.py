"""Attribution baselines on test-time evidence features.

(a) RuleAttributor: one hand-written rule per error type (fires / does not fire), turned into a
    probability by its empirical precision on the training split: P(e | rule fired) and
    P(e | rule silent), Laplace-smoothed. Interpretable floor.
(b) LogRegAttributor: per-type L2 logistic regression on standardised features, Platt-calibrated
    with out-of-fold scores (CalibratedClassifierCV, sigmoid, 5-fold) on the training split.
"""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from diag.attrib.features import FEATURES
from diag.labels import ERROR_TYPES

F = {k: i for i, k in enumerate(FEATURES)}


def rule_fires(X: np.ndarray) -> np.ndarray:
    """(n, 7) boolean rule outputs; each rule mirrors its ground-truth check with test-time proxies."""
    g = lambda k: X[:, F[k]]
    n_matches = np.expm1(g("n_matches")).round()
    n_cls = np.expm1(g("n_cls_nodes")).round()
    consistent = (g("chosen_in_matches") == 1) & (n_matches == 1)
    R = {
        # everything the robot can see looks right and it still failed: the world changed
        "stale_graph": consistent & (g("n_matches_retrieved") >= 1),
        # nothing of the instruction's class (or its reference class) in the graph
        "missed_detection": (n_cls == 0) | (g("ref_absent") == 1),
        # nodes of the class exist but none fits, and it is not explained by the room qualifier
        "misclassification": (n_cls >= 1) & (n_matches == 0) & (g("n_match_no_room") == 0) & (g("ref_absent") == 0),
        # room qualifier is the blocker, or rooms look merged / the named room is missing
        "room_segmentation": (g("has_room") == 1) & ((g("room_name_in_graph") == 0) | (g("n_match_no_room") > g("n_matches"))
                                                      | (g("largest_room_frac") > 0.6)),
        # several graph nodes fit the instruction
        "ambiguous_instruction": n_matches >= 2,
        # a fitting node exists but none was retrieved
        "retrieval_failure": (n_matches >= 1) & (g("n_matches_retrieved") == 0),
        # a fitting node was retrieved but the LLM chose something that does not fit
        "llm_reasoning": (g("n_matches_retrieved") >= 1) & (g("chosen_in_matches") == 0),
    }
    return np.stack([R[t] for t in ERROR_TYPES], 1)


class RuleAttributor:
    name = "rules"

    def fit(self, X, Y):
        R = rule_fires(X)
        Y = np.asarray(Y, float)
        self.p_on = (Y * R).sum(0) + 1
        self.p_on = self.p_on / (R.sum(0) + 2)
        self.p_off = ((Y * ~R).sum(0) + 1) / ((~R).sum(0) + 2)
        return self

    def predict_proba(self, X):
        R = rule_fires(X)
        return np.where(R, self.p_on, self.p_off)


class LogRegAttributor:
    name = "logreg"

    def __init__(self, C: float = 1.0, calibrate: bool = True):
        self.C, self.calibrate = C, calibrate

    def fit(self, X, Y):
        Y = np.asarray(Y, int)
        self.models = []
        for k in range(Y.shape[1]):
            y = Y[:, k]
            if y.min() == y.max():                      # degenerate label in this split
                self.models.append(float(y.mean()))
                continue
            base = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000))
            n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
            if self.calibrate and min(n_pos, n_neg) >= 5:
                m = CalibratedClassifierCV(base, method="sigmoid", cv=min(5, n_pos, n_neg))
            else:
                m = base
            self.models.append(m.fit(X, y))
        return self

    def predict_proba(self, X):
        cols = [np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1] for m in self.models]
        return np.stack(cols, 1)


def group_cv_predict(make, X, Y, groups, n_folds=None):
    """Out-of-fold predictions with whole groups (scenes) held out together."""
    uniq = sorted(set(groups))
    n_folds = n_folds or len(uniq)
    fold_of = {g: i % n_folds for i, g in enumerate(uniq)}
    folds = np.array([fold_of[g] for g in groups])
    P = np.zeros(Y.shape, float)
    for f in range(n_folds):
        te = folds == f
        P[te] = make().fit(X[~te], Y[~te]).predict_proba(X[te])
    return P
