# Prompt: Error attribution for scene-graph-based language navigation

## Goal

Build and evaluate a pipeline that **explains why a language-guided navigation episode failed**. When an episode fails, it should output a **calibrated probability for each error type**. More than one error can happen in the same episode, so these probabilities are independent of each other. Every error is injected on purpose with a known label, so the attribution can be measured against ground truth.

**Error attribution is the research focus.** Keep navigation as simple as possible. A key question is whether a **lightweight local LLM (about 3B parameters)** can do the error attribution itself.

## What already works (check this first, don't rebuild it)

- `hydra_ws/src/hydra_aws_sim/` runs Hydra on ROS 2 Jazzy in the AWS small house in Gazebo Sim Harmonic.
- Semantics come from ground truth via `Label` plugins, using the 23 classes in `hydra_aws_sim/labels.py`.
- A tour driver runs A* over 12 waypoints.
- Outputs go to `~/.hydra/aws_small_house/backend/dsg.json`.
- `scripts/summarize_dsg.py` compares DSG objects against the ground-truth model poses parsed from the SDF.
- **Step 0:** rebuild, run one full tour, and confirm the README's reference numbers (about 44 objects, 3 rooms, 100% object precision, 67% recall). Report any differences before going further. Don't modify the Hydra submodules.

## Pipeline to build

### 1. Scene suite (variants of the small house) with ground truth

- Write a script that turns `small_house_hydra.sdf` into N variants by moving, removing, adding, duplicating, or swapping furniture and objects. Use a fixed seed for each variant.
- For each variant, store:
  - the true object list with IDs, classes, poses, and room assignment. Label the room polygons by hand once from the 2D map; they are shared by all variants.
  - the DSG Hydra produced from that variant, built in a batch run with the existing launch file.
- Validate every variant with `summarize_dsg.py`, adapted to work on any variant.

### 2. Navigation tasks with ground truth

- Generate instructions from templates covering class, attribute, room, and spatial relation, e.g. "go to the lamp next to the sofa in the bedroom". Optionally paraphrase them with the local LLM.
- Each task records:
  - instruction text
  - target object ID(s)
  - goal position
  - success radius (default 1.0 m)
  - the set of errors injected into it.

### 3. RAG navigator (kept simple on purpose)

- Serialize the DSG hierarchy (building → rooms → places → objects) into text chunks, one per object or room, including class, position, room, and nearby objects.
- Embed them with a small local embedding model and retrieve the top-k chunks.
- Have a local LLM of about 3B parameters, served through Ollama (e.g. Qwen2.5-3B or Llama-3.2-3B; justify the choice), pick a target node ID, using structured JSON output.
- **Execution is geometric only:** the episode succeeds if the chosen node's position is within the success radius of the ground-truth target in the *current* scene. No planner and no closed-loop simulation.
- Log every intermediate step: query, retrieved chunks with scores, the LLM's raw output, token log-probs or self-reported confidence, the chosen node, and the distance to the goal.

### 4. Error injection

Each error type must be **injectable on its own, able to combine with others, and checkable**, meaning there is a test that proves the injection really happened. Start with this taxonomy and refine it if needed:

| Error type | How to inject it | How to confirm it happened |
|---|---|---|
| Stale scene graph | Build the DSG in variant A, then evaluate in variant A′ where the target or its reference objects have moved or been removed | The target's position in the DSG differs from its true position by more than the radius |
| Missed detection | Remove the target or a reference object from the DSG | No DSG node matches the true object |
| Misclassification | Relabel the target or a reference node in the DSG | The matched node's class differs from the true class |
| Room segmentation error | Merge or split rooms in the DSG, or reassign nodes to other rooms | The node's DSG room differs from its true room |
| Ambiguous instruction | Leave out the qualifier, so more than one instance satisfies the instruction | Count of true matching instances > 1 |
| Retrieval failure | Lower k, add distractor chunks, or perturb the embeddings | The target is in the DSG but not in the top-k |
| LLM reasoning failure | Happens naturally; a confusing prompt is optional | The target was retrieved, but the LLM chose another node |

- Retrieval failures and LLM reasoning failures also happen without injection. Label those with the same checks, so every failed episode gets a **ground-truth label set**.
- Build a balanced dataset with single-error episodes, multi-error episodes (2–3 errors at once), and clean episodes. Report how many fall in each category.

### 5. Error attribution (the core of the project)

- **Literature review first.** Write 1–2 pages with citations covering:
  - Bayesian-network / noisy-OR diagnosis over pipeline stages
  - counterfactual / interventional attribution: swap a stage for its ground-truth oracle and re-run
  - Shapley-style credit assignment over components
  - LLM-as-judge diagnosis
  - recent work on failure attribution in LLM agents and multi-agent systems
  - multi-label calibration.

  Recommend which methods to implement and explain why.
- **Inputs available at test time.** Attribution may only use what the robot would actually have, not ground truth:
  - the instruction
  - the DSG, including node observation counts and last-seen timestamps
  - retrieval scores
  - LLM output and confidence
  - the number of DSG nodes that match the instruction
  - the failure signal.
- **Methods to implement:**
  - **(a) Rule-based baseline**
  - **(b) Probabilistic model:** noisy-OR / Bayesian network, or a calibrated multi-label classifier such as per-type logistic regression with temperature or isotonic calibration, trained on hand-built evidence features
  - **(c) Lightweight LLM attributor (main method):** the same ~3B local model reads a structured failure trace and outputs a probability for each error type. Try zero-shot, few-shot, and evidence-augmented prompting, i.e. giving it the features from (b). Turn its output into calibrated probabilities, e.g. from token log-probs or verbalized confidence, followed by post-hoc calibration.
  - **(d) Counterfactual oracle replay:** replace one stage at a time with its oracle (ground-truth DSG, oracle retrieval, unambiguous instruction) and re-run. Use this as an upper bound and as a check on the labels.
- **Output:** for each failed episode, a vector P(eₖ | trace) with one entry per error type k. The entries do not sum to 1.

### 6. Experiments and metrics

- **Navigation:** success rate overall and for each injected error combination.
- **Attribution, multi-label:**
  - mAP and per-type AUROC
  - per-type and mean Brier score, and per-type NLL
  - per-type ECE and reliability diagrams
  - after thresholding: exact-match (subset) accuracy, Hamming loss, and micro/macro F1
  - top-1 hit rate (is the highest-probability type in the true set?)
  - a co-occurrence confusion analysis.
- **Comparisons:** methods (a)–(d), split into single-error and multi-error episodes.
- **Ablations:**
  - evidence features
  - prompting strategy for the LLM attributor
  - LLM size (1B / 3B, plus a 7–8B reference if it fits in 16 GB)
  - retrieval k.
- Report accuracy against cost: latency and VRAM for each attribution method.
- Use fixed seeds. Make one command regenerate all tables and figures from the saved DSGs.

## Working agreements

- Go stage by stage and verify each stage with tests or a small demo before starting the next. Report what you actually ran and the actual numbers, including failures and any steps you skipped.
- Put new Python code in a new package (e.g. `diag/`), managed with `uv` and the existing `pyproject.toml`. Simulation glue stays in `hydra_aws_sim`.
- Use Gazebo and Hydra only to build the DSGs. All navigation and attribution experiments run offline on the saved DSGs.
- Run everything locally (Ollama, RTX 5080 16 GB). No cloud APIs.
- Ask before running long batch simulations, pulling large models, or making architecture decisions that are hard to undo.

## Deliverables

- Code with tests
- Scene variants and their DSGs
- Task and episode datasets with ground-truth error label sets
- Literature review notes
- Experiment report with tables and plots
- README updates
