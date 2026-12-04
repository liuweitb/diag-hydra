# How diag-hydra works

A robot gets a language instruction, looks it up in a 3D scene graph, and drives to the object it
picks. When it picks the wrong one, we want to know **which stage caused it**. Several causes can be
present at once, so the output is one probability per error type.

```
scene variants ─► Gazebo + Hydra ─► scene graphs ─► tasks + error injection ─► LLM navigator ─► failed episodes ─► attributors
```

## 1. Scenes and scene graphs

- 13 variants of the AWS small house (`v000` original, `v001`–`v012` with rooms and furniture rearranged).
  Each variant has a Gazebo world and a ground-truth list of objects and rooms.
- A camera tours each variant and Hydra builds a scene graph: objects → places → rooms → building.
  Semantics come from Gazebo's segmentation camera, not a neural network.

## 2. Tasks and the navigator

- **Tasks** come from ground truth: a class, plus optionally a room and a "next to" object, e.g.
  "Find the trash can next to the table in the kitchen". Each task picks out exactly one object.
- **Navigator** (retrieval-augmented LLM): turn each graph object into a text chunk, retrieve the
  top 8 for the instruction, and let the LLM choose one. Success = within 1 m of the target.
  Every step is logged for attribution.

## 3. Error types and injection

| Error type | Example injection |
|---|---|
| Stale graph | use a graph built in another variant |
| Missed detection | remove the target node |
| Misclassification | relabel a node |
| Room segmentation | move or merge rooms |
| Ambiguous instruction | drop a qualifier so several objects match |
| Retrieval failure | push the target out of the top-k |
| LLM reasoning | misleading hint + high temperature |

Each label is a ground-truth check, run on every episode, so natural errors (e.g. Hydra merging
rooms) are labelled too. The dataset has 26 categories (clean, singles, pairs, triples), ~40
episodes each: 990 episodes, 855 failed.

## 4. Attributors

Input: only what the robot sees at test time (instruction, graph, retrieval scores, LLM output).

- **Evidence features**: 29 checks of the pipeline against the instruction, e.g. "no node of this
  class", "matches only if the room is ignored", "a match exists but wasn't retrieved".
- **(a) Rules**: one hand-written rule per type over the features.
- **(b) Logistic regression**: one calibrated classifier per type over the features.
- **(c) LLM attributor**: an LLM reads the failure trace and rates each type.
- **(d) Oracle replay**: fix one stage with ground truth and re-run; uses ground truth, so it is an
  upper-bound reference, not deployable.

Evaluated with 4-fold cross-validation grouped by scene.

## 5. Results

| Attributor | mAP | AUROC | Top-1 hit |
|---|---|---|---|
| (a) Rules | 0.538 | 0.662 | 0.687 |
| **(b) Logistic regression** | **0.720** | **0.844** | **0.807** |
| (c) LLM (`gpt-5.4-nano`) | 0.413 | 0.622 | 0.607 |
| (d) Oracle replay | 0.595 | 0.712 | 0.780 |

- The simple feature model is best and runs in under 1 ms.
- Retrieval features matter most; confidence features add nothing.
- Stale graphs are the hardest to detect: the robot's own data still looks consistent.
- Most failures have several causes, so fixing one stage alone often isn't enough.

Full tables and figures: [`results_cloud/results.md`](results_cloud/results.md).

## Limitations

- Perception uses ground-truth segmentation, so perception errors are mostly injected.
- LLM-reasoning failures are rare (31) and artificially induced.
- One house and one navigator.
