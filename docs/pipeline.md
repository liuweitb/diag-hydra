# The full pipeline, and how error attribution works

This document explains end to end what `diag-hydra` does: from a simulated house to the answer to
*"why did the robot go to the wrong object?"*. The README has the commands and the full result tables.
This document explains the reasoning behind each stage. Numbers are from `dataset_v2`
(`docs/results/results.md`), produced with local `llama3.2:3b` + `nomic-embed-text`.

```
 scene spec ──► Gazebo world ──► Hydra tour ──► DSG (dsg.json)
 (scenes/specs)  + ground truth                   │
                                                  ▼
 ground truth ──► tasks ──► [error injection] ──► RAG navigator ──► episode (success / failure + full trace)
                                                                        │
                                       ground-truth checks ─► labels    │ test-time evidence only
                                                                        ▼
                                                  attributors (a) rules (b) logistic (c) LLM (d) oracle replay
                                                                        │
                                                                        ▼
                                                  P(error type | failed episode), scored against the labels
```

## 1. Scenes and scene graphs

1. **Scene variants** (`scenes/specs/*.yaml`, `diag-scene build`). `v000` is the unmodified AWS small
   house. `v001`–`v012` rearrange it with curated layouts from `scenes/layouts.yaml`: furniture moves
   within rooms (bed against another wall, twin beds, sofa turned), and rooms move between the five
   fixed regions of the house (`scenes/rooms.yaml`), e.g. a dining room where the bedroom was.
   Furniture groups move as a unit and carry what rests on them. Each build writes a Gazebo world, a
   ground-truth file `gt.json` listing every object's class, pose and room (the function of its region
   in *this* variant), and a tour map with the furniture at its new position.
2. **Hydra tour** (`run_variants.sh`). A floating RGB-D camera visits a fixed list of waypoints,
   planning its path on the variant's tour map. Semantics come from Gazebo's segmentation camera, i.e. from ground-truth labels, so no
   segmentation network is involved. Hydra builds a 3D Dynamic Scene Graph (DSG) with the layers
   mesh/objects → places → rooms → building. Each object node has a class, a position, a bounding
   box, mesh support and a last-seen time.
3. **Loading the graph** (`diag/dsg.py`). `dsg.json` becomes a building → rooms → objects graph in
   one of two room modes:
   - `hydra`: Hydra's own rooms, named from their contents. Hydra merges the living room, gym and
     kitchen in every scene, so this mode carries natural room-segmentation errors.
   - `oracle`: every object is put in the hand-labelled room polygon it lies in.

## 2. Tasks and the navigator

- **Tasks** (`diag/tasks.py`) are generated from ground truth using up to three qualifiers: *class*,
  *room*, and *next to <class>* (within 1.5 m). An example is "Find the decoration beside the chair
  in the bedroom." A task is kept only if its qualifiers single out one object, even when "next to"
  is widened by 0.5 m. The success radius is 1 m.
- **RAG navigator** (`diag/nav.py`):
  1. *Serialize*: one text chunk per object (class, position, room, 3 nearest objects) and one per room.
  2. *Retrieve*: embed the instruction and take the top-k object chunks (k = 8). Room chunks are always included.
  3. *Choose*: the LLM must return JSON whose `target` is an enum of the retrieved IDs, plus a reason
     and a stated confidence. Token log-probs give a second confidence.
  4. *Act*: the episode succeeds if the chosen node lies within 1 m of the true goal.

  Every intermediate step is logged (query, retrieved chunks with scores, prompt, raw output,
  log-probs, choice, distance). Attribution works from this log.

**Navigator model.** `llama3.2:3b` was chosen over `qwen2.5:3b` after running both on the same 172
tasks (v000–v002) in both room modes. Llama was better on every measure: 4–6 points higher success
(70.9% vs 66.9% with Hydra rooms, 91.3% vs 84.9% with oracle rooms), fewer LLM-reasoning failures, a
stated confidence that actually varies (0.40–0.95 vs 0.80–1.00, more useful for attribution), and
slightly lower latency (0.30 vs 0.34 s median). Qwen's typical mistake was picking the *reference*
object ("the appliance near the desk" → the chair next to the desk).

With no injected errors, the navigator succeeds 70.3% of the time with Hydra rooms and 89.2% with
oracle rooms over the 13 scenes. Almost the entire gap comes from room segmentation.

## 3. The error taxonomy and the ground-truth labels

A failure can come from any of seven stages. **Several can be present in the same episode**, so
attribution is a multi-label problem: one independent probability per type, not a softmax.

| Type | Stage | Label is true when… (`diag/labels.py`) |
|---|---|---|
| `stale_graph` | mapping vs. world | the graph was built in another scene, and the target or a reference moved > 1 m, appeared or vanished |
| `missed_detection` | perception | the target (or every reference) has no node |
| `misclassification` | perception | the target's or a reference's node has the wrong class |
| `room_segmentation` | mapping | the instruction names a room, and the target's node is under the wrong room name, or a same-class node is wrongly under that room |
| `ambiguous_instruction` | language | more than one real object satisfies the instruction |
| `retrieval_failure` | retrieval | the target's node exists and the graph shows it satisfying the instruction, but it is not in the top-k |
| `llm_reasoning` | reasoning | the target's node was retrieved and fits the instruction, yet the LLM chose a node the graph itself rules out |

Two design rules make the labels meaningful:

- **Labels are checks, not bookkeeping.** The same check runs on every episode, injected or not.
  Natural errors therefore get labels too: Hydra's room merges (63 episodes), undetected objects (74),
  and one natural LLM error.
- **Downstream stages are blamed only when their input was sufficient.** Retrieval and the LLM are
  labelled only if the graph actually supports the target. Take a chair relabelled "table" that is
  not retrieved for "go to the chair": that is a misclassification, not a retrieval failure, because
  a perfect retriever would not have saved the episode either. So some combinations are impossible
  by definition, e.g. misclassified target + retrieval failure.

## 4. Error injection and the episode dataset

Natural failures alone are too few and too skewed (mostly room merges) to evaluate attribution.
So each error type has an injector (`diag/inject.py`), for example: use the graph from another
scene, remove or relabel a node, edit rooms, drop a qualifier, lower k, add distractor chunks or
embedding noise, or give a misleading hint with T = 1.5. **Each injection is verified by the same
check that produces its label**, and a plan whose injection doesn't take is rejected and redrawn.
Graph edits keep node IDs stable and are stored as replayable `injection_ops`.

`dataset_v2`: 13 scenes, 26 planned categories (clean, 7 single errors, 13 pairs, 5 triples) with
about 40 episodes each, for 1037 episodes. 866 of them failed, and those are the attribution data.
Most failures have several true causes: label-set sizes are 1: 166, 2: 425, 3: 274, 4: 1.

## 5. Error attribution

**Input:** one failed episode, using only what the robot has at test time. That is the
instruction, the graph it navigated with, the retrieval results, the LLM's output and confidences,
and the fact that it failed.
**Output:** `P(type contributed)` for each of the 7 types.
**Not allowed:** ground truth, labels, injection plans, or the scene the robot is really in.
`tests/test_attrib.py` enforces this by stripping every ground-truth field from an episode and
checking that the features don't change.

### 5.1 Evidence features (`diag/attrib/features.py`)

The core idea: **re-check the pipeline's own intermediate results against the instruction.**
The ground-truth checks ask "is the graph right about the world?", which the robot can't answer.
The features ask the test-time version, "is the graph, retrieval and choice consistent with the
instruction?". The 29 features fall into five groups:

| Group | Examples | Points at |
|---|---|---|
| Instruction form | `has_room`, `has_ref` | which errors are even possible |
| Graph-match | number of nodes of the class; nodes matching the full instruction, without the room, without "next to"; reference absent; named room missing; size of the largest room | missed detection (0 nodes), misclassification (class present, nothing fits), room segmentation (matches only when the room is ignored, one huge room), ambiguity (≥ 2 matches) |
| Retrieval | top-1 / mean score, score gap, retrieved entries with no graph node, matching nodes retrieved vs. not retrieved | retrieval failure (a match exists but wasn't retrieved), distractors |
| Choice | chosen node fits the class / room / "next to" | LLM reasoning (a fitting node was retrieved but the choice doesn't fit) |
| Confidence & node-meta | stated confidence, token probability, mesh support and age of the chosen node | weak or old detections, guessing |

Stale graph is the hard case. If the world changed after mapping, everything the robot can see
still looks consistent, and it still fails. The only signal is "consistent, but failed".

### 5.2 The four attributors

**(a) Rules** (`baselines.py`). One hand-written rule per type over the features, mirroring the
label definition with test-time proxies. For example: retrieval failure ⇐ ≥ 1 matching node and
none retrieved; stale graph ⇐ exactly one consistent match, retrieved and chosen, yet failed. A
rule is binary, so it is turned into a probability using its precision on the training folds,
P(type | rule fired) and P(type | rule silent), with Laplace smoothing. This is the
interpretable floor.

**(b) Logistic regression + Platt** (`baselines.py`). One L2 logistic regression per type on the
standardised 29 features, calibrated with sigmoid (Platt) scaling via inner cross-validation on the
training folds. It learns the same signals as the rules, but weighted and combined. It can also
lean on correlations between types (e.g. stale graph often co-occurs with a missing reference).

**(c) LLM attributor** (`llm_attrib.py`). A small LLM reads a text *failure trace*: the instruction,
the graph's rooms, the retrieved candidates with scores, and the navigator's choice, reason and
confidences. It also reads a one-line definition of each error type, and answers for every type.
The variants form a grid:
- *prompt*: zero-shot, few-shot (solved examples from the training folds), evidence (the features
  of 5.1 rendered as text), or few-shot + evidence
- *readout*: `verbal` (a number in [0, 1] per type), or `logprob` (true/false per type, with
  P = p(true) / (p(true) + p(false)) read from the token log-probs)
- *calibration*: per-type Platt scaling on logit(raw p), fitted on the training folds.

**(d) Counterfactual oracle replay** (`oracle.py`). This asks the causal question directly:
*would the episode have succeeded if this stage had been perfect?* Each type gets an oracle that
replaces its stage with ground truth, then the navigator is re-run:

| Oracle | Replacement |
|---|---|
| stale graph | target/reference nodes moved to their current poses; added or removed as needed |
| missed detection | removed nodes restored; never-detected target/references get a node |
| misclassification | relabels undone |
| room segmentation | hand-labelled rooms (Hydra mode) or room edits undone (oracle mode) |
| ambiguous instruction | the original, unambiguous instruction |
| retrieval failure | the target's chunk forced into the top-k |
| LLM reasoning | greedy, no hint, and the highest-ranked retrieved node that fits the instruction |

- *Single-stage*: P(type) = 1 if fixing that type alone turns the failure into a success.
- *Shapley* (`--shapley N`): v(S) = success with the oracle set S. Exact Shapley values over all
  2⁷ = 128 subsets split the credit when only a combination of fixes helps.

It needs ground truth, so **it is not a deployable method**. It serves as an upper bound and as a
sanity check of the labels.

### 5.3 Evaluation protocol

- Failed episodes only, since the dataset has too few successes for failure detection.
- **Scene-grouped 4-fold cross-validation.** An episode's fold is the fold of the scene the robot is
  in. Everything that is fitted (rule precisions, logistic regression, Platt maps, few-shot
  examples) comes from the other folds, so test scenes and tasks are never seen.
- Metrics (`metrics.py`): ranking (mAP, mean AUROC), probability quality (Brier, NLL, ECE),
  thresholded at 0.5 (subset accuracy, Hamming loss, micro/macro-F1), and **top-1 hit** (is the
  most likely type one of the true ones, i.e. "would fixing the top suggestion address a real
  cause?").

### 5.4 What came out

| Method | mAP | AUROC | Brier | ECE | Top-1 hit |
|---|---|---|---|---|---|
| (a) rules | 0.523 | 0.667 | 0.160 | 0.013 | 0.710 |
| **(b) logistic + Platt** | **0.740** | **0.869** | **0.111** | 0.045 | **0.856** |
| (c) best LLM (`llama3.2:3b`, few-shot, logprob, calibrated) | 0.374 | 0.574 | 0.193 | 0.019 | 0.501 |
| (d) oracle replay, single stage | 0.491 | 0.660 | 0.246 | 0.246 | 0.733 |

- **The cheap evidence model wins.** Logistic regression on 29 features takes under 1 ms per
  episode and puts a true cause first in 86% of failures. Its per-type AUROC ranges from 0.69 (stale
  graph, the hardest) to 1.00 (retrieval failure). In the ablation, the retrieval features matter
  most (mAP drops 0.740 → 0.627 without them). The confidence features add nothing.
- **The 3B LLM attributor is near chance** (AUROC 0.50–0.57) for every prompt and readout. Platt
  scaling makes it well calibrated (ECE ≈ 0.01), but it only learns to predict the base rates.
  Its one real signal is LLM reasoning (AUROC 0.83). Adding the evidence text did not help it use
  the evidence, whereas the logistic model, given the same evidence, gets 0.87.
- **Oracle replay is strong on single-cause failures and weak on compound ones.** On 1-label episodes
  it reaches AUROC 0.895 and subset accuracy 0.72. With 2+ labels, usually no single fix is
  enough: replaying with *all* 7 oracles fixes 96% of failures, but each type's own oracle fixes
  only 17–72% of the episodes labelled with it. This is exactly the case Shapley credit is for.
  Replay with no oracle reproduces 95.7% of the logged failures, which confirms the logs are
  replayable.

## 6. A worked example: `ep00320`

Instruction *"Find the decoration beside the chair in the bedroom."*, robot in `v008`, Hydra rooms.

1. **Injected**: the graph comes from `v011` (stale graph), and the reference chair's node `O7` is
   removed (missed detection).
2. **Natural**: the room-segmentation check also fires (Hydra's merged rooms, not injected), so
   the true label set has 3 types.
3. The navigator picks `O9` with stated confidence 0.95 and fails.
4. The test-time evidence the attributors can use: whether a chair node is left near a decoration
   (points to missed detection), and whether the bedroom qualifier can be satisfied in Hydra's rooms
   (points to room segmentation). Stale graph leaves no direct trace in the robot's own data.
5. `diag-attrib demo --episode ep00320` runs every attributor live and reveals the labels last.
   `diag-attrib sim-demo` replays it in Gazebo with TIAGo: first it drives to the wrong choice,
   then the top-ranked error is fixed by its oracle, the navigator is re-run, and it drives to the
   new choice. Output: `docs/results/sim_demo_ep00320.gif`.

## 7. Limitations

- Semantics are ground truth, so misclassification and missed detection are mostly *injected*. A
  real segmentation network would cause them naturally, and they could look different.
- LLM-reasoning failures are rare (81) and artificially induced (misleading hint + T = 1.5).
- There are only 171 successful episodes, so this studies attribution *given* failure, not
  detecting failure.
- One house, one navigator family. Results for a different navigator (e.g. a cloud model) require
  rebuilding the dataset, not replaying `dataset_v2`.
