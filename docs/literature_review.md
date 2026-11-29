# Literature review: attributing failures of a scene-graph language-navigation pipeline

**Setting.** A robot follows an instruction with a five-stage pipeline: a Hydra 3D scene graph →
room labels → text serialisation and embedding retrieval → a ~3B LLM grounding step → geometric
execution. When an episode fails, we want a probability for each of 7 error types: stale graph,
missed detection, misclassification, room segmentation, ambiguous instruction, retrieval failure,
and LLM reasoning failure. Several errors can occur together, so this is **multi-label**
probabilistic diagnosis. Ground truth comes from controlled injection plus checks on natural errors
(see README, Stage 4).

## 1. Probabilistic diagnosis: Bayesian networks and noisy-OR

Model-based diagnosis treats a system as components with fault modes and explains an abnormal
observation by the minimal or most probable set of faulty components. Reiter (1987) gave the
consistency-based formulation. de Kleer & Williams (1987) extended it to multiple simultaneous faults
with probabilistic ranking (GDE), which is the same "more than one error per episode" situation we have.

Bayesian networks (Pearl, 1988) represent faults → symptoms causally and give the posterior
P(fault | evidence) for every fault at once, i.e. exactly a multi-label output. When a symptom has
many possible causes, the **noisy-OR** gate keeps the network tractable. Each active cause
independently triggers the symptom with its own probability, plus a leak term for unmodelled
causes, so a symptom with n parents needs only n + 1 parameters instead of 2ⁿ. QMR-DT (Shwe et al.,
1991) is the classic large two-layer noisy-OR diagnosis network (diseases → findings); Henrion
(1989) discusses practical construction.

*Relevance.* Our error types act as causes and the test-time evidence as findings. Examples: "no
graph node of the instruction's class", "several graph nodes match", "low top retrieval score", "LLM
picked a node whose class differs from the instruction". A two-layer noisy-OR is a good fit for a
small dataset because it has few parameters and is interpretable. Its independence assumptions are
clearly wrong in places, though. Some evidence depends on combinations of causes, e.g. retrieval can
only be blamed if the graph supports the target. A discriminative per-type model is therefore a
natural strong baseline next to it.

## 2. Counterfactual / interventional attribution: oracle replay

A stage is a cause of a failure if *intervening* on it, i.e. replacing its output with the correct
one, changes the outcome. This is the interventional reading of causation (Pearl, 2009) and the
"but-for" core of actual causality (Halpern & Pearl, 2005). Delta debugging made the idea
operational in software: it isolates failure-inducing input differences and cause–effect chains by
systematically re-running variants (Zeller, 2002).

Modular robotics and driving stacks use the same trick under the name **ground-truth (oracle)
substitution**. Feeding a planner ground-truth obstacles instead of perceived ones shows whether
perception was to blame. Module-level oracles are needed because a module error does not always
cause a system failure (MoDitector, 2025). For vision-and-language navigation, CanTest (Chen et al.,
ACL Findings 2026) attributes failures to capabilities (perception, memory, planning, decision) by
counterfactually correcting a capability error and checking whether the trajectory then succeeds.
That is the closest prior work to our setting. In LLM agents, recent work estimates the average
causal effect of individual steps (Ma et al., 2025) or replays agents counterfactually.

*Relevance.* Our pipeline is offline and cheap to re-run (≈0.3 s per episode), and every stage has
a natural oracle:
- current-scene positions (stale)
- restored nodes (missed)
- true labels (misclassification)
- polygon rooms (room segmentation)
- the original unambiguous instruction (ambiguity)
- the target chunk forced into the top-k (retrieval)
- a reasoner that picks a graph-consistent node (LLM)

Oracle replay needs ground truth, so it is not deployable. It is the right **upper bound** and the
right **consistency check on the labels** (task §5d). One caveat from the multi-cause literature
(Halpern & Pearl, 2005): with two sufficient causes, fixing either one alone does not flip the
outcome. Single-stage replay therefore under-attributes overdetermined failures, which is
precisely what our 2–3-error episodes contain.

## 3. Shapley-style credit assignment over components

The Shapley value (Shapley, 1953) is the unique credit split that is efficient, symmetric, and
additive. It averages a player's marginal contribution over all coalitions, which handles
overdetermination: two jointly sufficient causes each get half. In ML it underlies feature
attribution (Štrumbelj & Kononenko, 2014; Lundberg & Lee, 2017) and data valuation, including over
whole ML pipelines (DataScope, Karlaš et al., ICLR 2024).

For LLM multi-agent systems, recent work treats agents as players in a removal game. It reports that
cheap leave-one-out attribution is often a good proxy for Shapley/Banzhaf values in hierarchical
systems (*Agent That Matters*, ICLR 2026), and uses Shapley credit for training signals (SHARP, 2026).

*Relevance.* With S = 7 oracle-able stages, exact Shapley needs 2⁷ = 128 replays per episode. That
is about 40 s per episode at our speed: affordable on a subset, not for every analysis. The value
function is v(C) = 1[success when the stages in C are replaced by oracles]. The Shapley vector turns
naturally into a soft label distribution and gives a principled way to split blame in
multi-error episodes.

## 4. LLM-as-judge diagnosis

Strong LLMs used as judges agree with human preferences at roughly human-human agreement levels on
open-ended tasks, though with position, verbosity, and self-enhancement biases (Zheng et al., 2023).
For failure diagnosis, REFLECT (Liu et al., CoRL 2023) summarises multisensory robot logs
hierarchically and asks an LLM to explain and correct failures. AHA (Duan et al., ICLR 2025)
fine-tunes a VLM on failures generated by perturbing successful demonstrations, the same
"inject-from-success" recipe we use. These works output free-text explanations, not calibrated
per-type probabilities.

## 5. Failure attribution in LLM agents and multi-agent systems

**Taxonomies.**
- MAST (Cemri et al., 2025): 14 failure modes in 3 categories, from multi-agent traces annotated
  with high inter-rater agreement.
- AgentErrorTaxonomy / AgentDebug (2025): errors by module (memory, reflection, planning, action,
  system). It shows that an early error in one module propagates into later ones, which is why it
  targets the *earliest critical* failure.

**Benchmarks.** Who&When (Zhang et al., ICML 2025) defines automated failure attribution as finding
the responsible agent and the decisive step. Its best LLM-based methods identify the agent far
better than the step, and overall accuracy is low. TRAIL (Deshpande et al., 2025) finds that even
frontier models localise errors in long agent traces poorly. Who&When Pro (2026) builds failures by
injecting controlled errors into successful runs, as we do.

**Takeaways for us:**
- Unaided LLM attribution is weak even for frontier models. A 3B model will need structured evidence.
- Attribution should follow error propagation. Our label rule (downstream stages are blamed only if
  the graph supported the target) is the module-level analogue of "earliest critical error".
- Controlled injection is now the accepted way to get attribution ground truth.

## 6. Multi-label calibration

Probabilities are only useful if calibrated. Standard post-hoc maps are:
- Platt / logistic scaling (Platt, 1999)
- isotonic regression (Zadrozny & Elkan, 2002)
- temperature scaling (Guo et al., 2017)

Metrics are ECE (Naeini et al., 2015) with reliability diagrams, and proper scoring rules (Brier,
1950; Gneiting & Raftery, 2007). Multi-label outputs are usually calibrated **per label**
(one-vs-rest), since our labels are not mutually exclusive. Temperature/Platt scaling is
data-efficient, while isotonic regression is more flexible but needs more data (Zhang et al., 2020,
Mix-n-Match). With roughly 100–300 positives per type, per-label Platt scaling is the safe default,
with isotonic as an ablation. Label dependencies can be modelled with classifier chains (Read et al.,
2011). Ours are partly structural, e.g. retrieval and LLM failure cannot co-occur.

For LLM-derived probabilities:
- LMs are reasonably calibrated on their own token probabilities in some formats (Kadavath et al., 2022).
- For RLHF/instruction-tuned models, *verbalised* confidence is often better calibrated than token
  probabilities (Tian et al., 2023).
- Verbalised confidence is typically over-confident without prompting strategies (Xiong et al., 2024).

Our Stage 3 measurements agree: the 3B navigator's token probability for its choice was 0.98–0.99 on
successes vs 0.87–0.95 on failures. Both signals need post-hoc calibration.

## 7. Recommendation: what to implement

| Method | Choice | Why |
|---|---|---|
| (a) Rule-based | Hand-written rules on test-time evidence, one per error type, outputting 0/1, or a smoothed rate per rule. Each rule mirrors the corresponding ground-truth check with test-time proxies, e.g. "no node of the instruction class" for missed detection. | Transparent floor. Shows how much is solvable by simple logic. |
| (b) Probabilistic | **Primary:** per-type logistic regression on ~20 hand-built evidence features + per-type Platt scaling on a held-out calibration split. **Secondary:** a two-layer noisy-OR network fitted by EM on the same binarised evidence. | LR is the strongest data-efficient option. Noisy-OR is the interpretable diagnostic model the literature recommends and tests whether a causal-structure prior helps at this data size. |
| (c) LLM attributor (main) | Same 3B model, one call per failed episode, JSON with one probability per type. Prompts: zero-shot / few-shot / evidence-augmented (the features from (b) rendered as text). Probabilities from (i) verbalised numbers and (ii) token log-probs of a per-type `true/false` field, each followed by per-type Platt scaling. | Answers the project's core question. Log-probs vs verbalised follows Tian et al. (2023). Evidence augmentation follows the weak unaided-LLM results of Who&When and TRAIL. |
| (d) Counterfactual oracle replay | Per-type oracle interventions, re-run the navigator, P(eₖ) = 1 if fixing k alone flips failure → success. Plus Shapley over the 7 oracles on a stratified subset, to handle multi-cause episodes. | Upper bound and label check (task §5d). Shapley addresses the overdetermination that single-stage replay misses. |

**Not recommended now:**
- Learning BN structure (too little data).
- Fine-tuning the 3B model as an attributor (a different research question, and the task asks
  whether the off-the-shelf model can do it).
- Free-text explanation quality (REFLECT/AHA-style). Our ground truth is per-type labels, not
  explanations.

**Data splits.** To avoid leakage, split by scene variant (train / calibration / test). Then a test
episode's scene, its tasks, and its stale-graph pairs are never seen in training.

## References

- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review* 78(1).
- Cemri, M., et al. (2025). Why Do Multi-Agent LLM Systems Fail? arXiv:2503.13657 (NeurIPS 2025 D&B).
- Chen, J., Wang, Y., Wang, J., Xie, X., Li, S., Wang, Q., Xu, F. (2026). Where Did It Go Wrong? Capability-Oriented Failure Attribution for Vision-and-Language Navigation Agents. *Findings of ACL 2026*; arXiv:2604.25161.
- de Kleer, J., Williams, B. C. (1987). Diagnosing multiple faults. *Artificial Intelligence* 32(1).
- Deshpande, D., et al. (2025). TRAIL: Trace Reasoning and Agentic Issue Localization. arXiv:2505.08638.
- Duan, J., et al. (2025). AHA: A Vision-Language-Model for Detecting and Reasoning Over Failures in Robotic Manipulation. *ICLR 2025*; arXiv:2410.00371.
- Gneiting, T., Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA* 102(477).
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML 2017*.
- Halpern, J. Y., Pearl, J. (2005). Causes and explanations: A structural-model approach. Part I: Causes. *BJPS* 56(4).
- Henrion, M. (1989). Some practical issues in constructing belief networks. *Uncertainty in AI 3*.
- Kadavath, S., et al. (2022). Language models (mostly) know what they know. arXiv:2207.05221.
- Karlaš, B., et al. (2024). Data debugging with Shapley importance over machine learning pipelines. *ICLR 2024*; arXiv:2204.11131.
- Liu, Z., Bahety, A., Song, S. (2023). REFLECT: Summarizing Robot Experiences for Failure Explanation and Correction. *CoRL 2023*, PMLR 229; arXiv:2306.15724.
- Lundberg, S. M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 2017*.
- Ma, G., et al. (2025). Automatic failure attribution and critical step prediction method for multi-agent systems based on causal inference. arXiv:2509.08682.
- MoDitector: Module-directed testing for autonomous driving systems (2025). arXiv:2502.08504.
- Naeini, M. P., Cooper, G., Hauskrecht, M. (2015). Obtaining well calibrated probabilities using Bayesian binning. *AAAI 2015*.
- Pearl, J. (1988). *Probabilistic Reasoning in Intelligent Systems*. Morgan Kaufmann.
- Pearl, J. (2009). *Causality* (2nd ed.). Cambridge University Press.
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*.
- Read, J., Pfahringer, B., Holmes, G., Frank, E. (2011). Classifier chains for multi-label classification. *Machine Learning* 85(3).
- Reiter, R. (1987). A theory of diagnosis from first principles. *Artificial Intelligence* 32(1).
- Shapley, L. S. (1953). A value for n-person games. *Contributions to the Theory of Games II*.
- Shwe, M. A., et al. (1991). Probabilistic diagnosis using a reformulation of the INTERNIST-1/QMR knowledge base. *Methods of Information in Medicine* 30(4).
- Štrumbelj, E., Kononenko, I. (2014). Explaining prediction models and individual predictions with feature contributions. *Knowledge and Information Systems* 41(3).
- Tian, K., Mitchell, E., et al. (2023). Just Ask for Calibration. *EMNLP 2023*; arXiv:2305.14975.
- Xiong, M., et al. (2024). Can LLMs express their uncertainty? An empirical evaluation of confidence elicitation in LLMs. *ICLR 2024*.
- Zadrozny, B., Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *KDD 2002*.
- Zhang, J., Kailkhura, B., Han, T. Y.-J. (2020). Mix-n-Match: Ensemble and compositional methods for uncertainty calibration in deep learning. *ICML 2020*; arXiv:2003.07329.
- Zhang, S., et al. (2025). Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems. *ICML 2025*; arXiv:2505.00212.
- Zheng, L., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *NeurIPS 2023 Datasets & Benchmarks*.
- AgentDebug: Where LLM Agents Fail and How They Can Learn From Failures (2025). arXiv:2509.25370.
- *Agent That Matters: An Attribution Framework for Multi-Agent LLMs* (ICLR 2026).
- SHARP: Shapley credit-based optimization for multi-agent systems (2026). arXiv:2602.08335.
- Who&When Pro: Can LLMs Really Attribute Failures in AI Agents? (2026, NeurIPS/ICML 2026 listings).
