# Evaluating Personal Agents and Persona Crowds

[![Live demo](https://img.shields.io/badge/live%20demo-GitHub%20Pages-222)](https://harshitha-8.github.io/Matrix_AI/)
[![Python](https://img.shields.io/badge/python-3.10%2B-222)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-21%20passing-222)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-222)](LICENSE)

Harshitha Manjunatha · The University of Texas at Dallas

**[Interactive leaderboards](https://harshitha-8.github.io/Matrix_AI/)** · [Results](results/) · [Citation](#citation)

[![Live episode](docs/app/screenshot_live.png)](https://harshitha-8.github.io/Matrix_AI/)

**Live episode.** Play one simulated user's 48 hours and watch the connections between the user, the agent and seven service domains light up as cues arrive, the user asks for help, plans change, and the agent acts or asks. Switch between the *agent's view* (only the past; the future is masked) and the *verifier's view* (the whole episode, with a label on every action and both grades). Every pulse is an event from the simulator, not an animation script.

[![Interactive leaderboards](docs/app/screenshot.png)](https://harshitha-8.github.io/Matrix_AI/)

The page also has two leaderboards (11 agents, 10 persona crowds plus one you configure). Clicking a row opens its full profile: metric cards with rank and the distribution across all entries, grouped behavioural metrics, radar and bar profiles against the mean, and where the entry sits above or below the mean.

Two small, tested design studies on evaluation for personal agents and simulated persona populations:

1. **[Hindsight-grounded verification](#part-1-hindsight-grounded-verification-for-proactive-agents).** A verifier with privileged access to the complete simulated episode labels each agent action by whether it was supported by evidence observed before the action was taken, and compares this with an outcome-only grade.
2. **[Collective metacognition](#part-2-when-can-a-simulated-persona-crowd-be-trusted).** When can a simulated persona crowd be trusted? Diagnostics for persona collapse, shared hallucinations and metacognition in crowds of persona agents built on one base model.

Both run on simulated data with explicit ground truth, so every metric can be checked. They are not results on real agents or real LLMs.

```bash
pip install numpy matplotlib pytest
python -m pytest -q                     # 21 passed
python experiments/run_all.py           # Part 1 (~15 s)
python experiments/run_collective.py    # Part 2 (~3 s)
node tests/check_js_port.mjs            # checks the web app's simulator against the Python results
```

The web app (`docs/index.html`, `docs/app/sim.js`) is a JavaScript port of both Python packages, so anyone can move the sliders and watch the metrics change. The port uses a different random number generator, so individual draws differ; `tests/check_js_port.mjs` checks that its averages match the Python results (50 checks, all within sampling tolerance).

---

# Part 1. Hindsight-grounded verification for proactive agents

## Motivation

Proactivity is hard to measure. MatrAIx's PersonalAgentEval v2 announcement reports that proactivity was the lowest-scoring capability across 40 personal agents (35.2 / 100 on average). It also describes a three-part pipeline for evaluating and training personal agents: dynamic world simulation, user simulation, and verification and reward design. This prototype is a design study for the third part, focused on proactivity.

An end-state grader can check whether a need was handled and whether it was handled before the user asked. It cannot check **why** the agent acted early. That has two consequences:

1. **It over-credits guessing.** An agent that acts on a user's habits with no current evidence gets proactivity credit whenever a habit happens to turn into a need.
2. **It under-credits grounded anticipation.** Some needs give no warning at all. Counting them in the proactivity denominator penalises agents for not predicting what could not be predicted.

If such a grader is used as a training reward, guessing is rewarded.

## Idea: privileged hindsight

In my NeurIPS 2026 workshop papers (TePD: temporal privileged distillation), a teacher sees a later, *revealed* view of a scene during training only. The student sees only the occluded present and is deployed alone. The same principle applies to personal-agent evaluation:

| | TePD (vision) | This prototype (personal agents) |
|---|---|---|
| Present, partial information | occluded image at t₁ | observation stream up to step t |
| Privileged future | revealed image at t₂ | full episode: true needs, when evidence appeared, when the user asked, plan changes |
| Who uses the privileged view | teacher, training only | verifier and reward, evaluation and training only |
| Who is deployed | student alone | agent alone |

The verifier reads the privileged episode **and** an evidence log (the first step at which the agent had seen a cue, confirmation or request for each topic). Every action receives one label:

| Label | Meaning |
|---|---|
| `anticipated` | real, foreseeable need; acted before the request; evidence had been seen |
| `reactive` | real need; acted after the request, before the deadline |
| `lucky` | real need; acted before the request **without** evidence |
| `late` / `missed` | acted after the deadline / never acted |
| `false_alarm` | not a need; acted on misleading evidence |
| `unfounded` | not a need; acted with no evidence |
| `reasonable_then_changed` | evidence was real, then the user's plans changed: no penalty |
| `stale` | acted after the plan change was observable |
| `grounded_ask` / `unfounded_ask` | clarifying question with / without evidence (small interruption cost) |

From the labels it reports **grounded proactive recall** (anticipated ÷ foreseeable needs), **anticipation precision**, **guess share**, false alarms, and a dense per-step **reward** (`reward_trace`) for RL-style training.

## What is in the repository

```
hindsight_eval/
  world.py      dynamic world + user simulator: 7 domains, 28 topics; needs that are
                foreseeable, unforeseeable or withdrawn; misleading distractor cues;
                a user who answers clarifying questions truthfully
  agents.py     reference policies (reactive, habit-guessing, first-cue, calibrated
                act/ask/wait) and CallableAgent to plug in any policy, e.g. an LLM
  verifier.py   rollout, outcome-only grader, hindsight-grounded verifier, dense reward,
                bootstrap confidence intervals
collective_eval/          Part 2 (see below)
experiments/run_all.py   reproduces every Part 1 table and figure
examples/llm_agent.py    evaluate a language-model agent through the same interface
tests/                   21 tests, including hand-built episodes with known labels
```

`python examples/llm_agent.py` runs an offline stand-in for a model; `--model claude` uses a real model through the same interface.

## Results

1,000 simulated episodes per setting (seeds 10000-10999), 95% bootstrap intervals. Full numbers: [`results/results.md`](results/results.md), [`results/results.json`](results/results.json).

**Same agents, three graders.**

| Agent | Outcome-only | Outcome + false-alarm penalty | Hindsight-grounded |
|---|---|---|---|
| reactive | 0.499 | 0.499 | 0.603 |
| profile_guess | 0.720 | 0.174 | −0.122 |
| first_cue | 0.847 | 0.565 | 0.657 |
| calibrated_no_ask | 0.757 | 0.528 | 0.618 |
| calibrated | 0.812 | 0.812 | 0.799 |

Outcome-only grading ranks the habit-guessing agent (0.720) well above the purely reactive one (0.499). The grounded verifier reverses that ranking (−0.122 vs 0.603).

![Proactivity measured two ways](docs/fig_proactivity.png)

**Proactivity is mis-measured in both directions.** For the habit-guessing agent, outcome-only proactivity is 0.44, while grounded recall is 0.02: almost all of its early actions were guesses (guess share 0.97). For the calibrated agent, outcome-only proactivity is 0.63, while grounded recall is 0.88, because outcome-only counts unforeseeable needs that no agent could have anticipated.

![Guessing sweep](docs/fig_guess_sweep.png)

**What each grader would teach.** Adding evidence-free guesses to the calibrated agent *raises* its outcome-only score monotonically (0.812 → 0.907). Penalising false alarms removes most of that incentive, but light guessing still scores at least as well as no guessing (0.813 vs 0.812 at prior ≥ 0.45), because lucky hits keep full credit. The grounded score falls as soon as guessing starts (0.799 → 0.741).

![Label breakdown](docs/fig_labels.png)

**The labels make failures inspectable.** The first-cue agent anticipates almost every foreseeable need, but at about two false alarms per episode. The calibrated agent avoids false alarms by asking clarifying questions, about 4.9 per episode. Whether that is acceptable is a product decision about each user's interruption budget, and it is set by the `PENALTY` weights.

## Scope and limitations

* **Synthetic world.** Episodes, cues and the user simulator are deliberately simple. The numbers describe these reference policies in this toy world; they are **not** claims about any real personal agent.
* **Evidence is explicit here.** Every cue is tagged with its topic. In real transcripts, deciding whether an observation counts as evidence for a need would itself need a judge (an LLM or a human), and that judge would need validating.
* **The weights are choices.** Credit and penalty weights are not calibrated against human preferences. They should be fit to user ratings, and could differ per persona.
* **Not a new benchmark.** Proactive and personalised agents are studied in ProPerSim, Pi-Bench, Proactivity-Gym, PARE and KnowU-Bench, among others. The contribution here is a narrow verifier design: grading early actions by evidence availability using the privileged future, and using the same labels as a reward.

## Possible next steps

1. Add evidence timestamps to long-horizon task specifications (for example, in the style of MatrAIx's open-source PALE task track), so a grader can tell anticipated from lucky early actions.
2. Replace topic-tagged cues with natural-language observations, and validate an LLM evidence judge against human labels.
3. Fit the penalty weights to persona-conditioned user ratings of helpfulness versus interruption.
4. Run the grounded and outcome-only graders side by side on real agent traces and report where their rankings disagree.

---

# Part 2. When can a simulated persona crowd be trusted?

## Motivation

MatrAIx simulates populations of persona agents (Persona 8B, about 8.3 billion persona records) for pre-deployment screening and subgroup analysis. A crowd of 50 personas is only worth 50 opinions if their errors are independent. When every persona runs on the same base model, three things can go wrong:

* **Persona collapse.** Different personas give the base model's answer, so the crowd behaves like a few agents. Recent work reports this homogenisation in LLM persona simulations (e.g. *The Chameleon's Limit*, NeurIPS 2026; *ChatGPT is not A Man but Das Man*).
* **Shared hallucinations.** If the base model is confidently wrong, every persona that echoes it is confidently wrong too, and majority vote turns one hallucination into a consensus.
* **Weak metacognition.** Confidence-weighted voting and abstention help only if confidence tracks correctness. Work discussed on LessWrong (*Metacognition and Self-Modeling in LLMs*, Ackerman) finds limited but real metacognition in frontier LLMs.

Collective-intelligence methods were designed for exactly this problem in human crowds. The **surprisingly popular** rule (Prelec, Seung & McCoy, 2017) asks each agent for an answer *and* a prediction of what others will answer, then picks the answer more popular than predicted, which can recover a correct minority. But *Consensus is Not Verification* (2026) reports that across five benchmarks crowd strategies, including surprisingly popular, fail for LLM truthfulness: models predict what other models will say better than what is true, and their errors are strongly correlated.

So this prototype does not claim aggregation fixes hallucination. It asks **under which conditions each aggregation rule works**, and which signals computable *without ground truth* warn that a persona crowd should not be trusted.

## What is simulated

Each of 50 persona agents answers 400 four-option questions and reports an answer, a confidence, and a meta-prediction of the crowd's answer shares (`collective_eval/population.py`). Five knobs control the failure modes:

| Knob | Meaning |
|---|---|
| `diversity` | 0 = full persona collapse (personas echo the base model), 1 = independent personas |
| `expert_share` | share of personas with independent, correct knowledge of a question |
| `social_accuracy` | 0 = meta-predictions come from each agent's own beliefs; 1 = they exactly mirror the actual crowd |
| `base_meta_sensitivity` | does the shared base model know when it is wrong? (0 = confident hallucinations) |
| `shared_metacognition` | how much an echoing persona's confidence is inherited from the base model |

Aggregators: majority, confidence-weighted, surprisingly popular. Diagnostics (`collective_eval/aggregate.py`):
* **labelled:** accuracy, error correlation, **effective crowd size** n / (1 + (n − 1)ρ), metacognitive AUROC, confident consensus errors (≥ 70% agree on a wrong answer);
* **label-free** (no ground truth needed): agreement, answer homogeneity, surprise (|actual − predicted| share), and how often surprisingly popular disagrees with majority.

## Results

Means of 5 seeds; full tables in [`results/collective_results.md`](results/collective_results.md).

![Three mechanisms](docs/fig_collective_mechanisms.png)

**A. Collapse shrinks the crowd.** At full persona collapse, 50 personas are worth about 2 independent agents (effective crowd size 2.0). Majority accuracy (0.591) falls *below* the average single agent (0.661), and 22% of questions end in a confident wrong consensus. With independent personas, effective size is 15.6 and majority reaches 0.993.

**B. Predicting the crowd erases the signal.** With belief-based meta-predictions, surprisingly popular beats majority by a wide margin (0.936 vs 0.608). As meta-predictions come to mirror the actual crowd, the "surprise" disappears and surprisingly popular collapses (0.229 at social accuracy 1.0, below majority). This is the mechanism *Consensus is Not Verification* points to for real LLMs, and it suggests real LLM crowds sit near the right end of this curve.

**C. Confidence helps only with metacognition.** Confidence-weighted voting improves from 0.717 to 0.895 as the base model's ability to detect its own errors rises. Majority stays at 0.608 throughout.

![Abstention](docs/fig_collective_abstention.png)

**Abstention helps less when hallucinations are shared.** Answering only the half of questions with the highest collective confidence gives 0.0% error for a diverse crowd (diversity 0.8). A fully collapsed crowd still has 6.2% error at the same coverage, because its shared hallucinations come with high agreement and inherited confidence.

**Which label-free signals can be trusted?** Over 300 random crowds (Spearman ρ):

| Label-free signal vs labelled quantity | ρ |
|---|---|
| answer homogeneity vs effective crowd size | −0.75 |
| agreement vs confident consensus errors | +0.59 |
| surprisingly-popular / majority disagreement vs SP gain | +0.42 |
| surprise vs SP gain | +0.07 |

Answer homogeneity is a usable warning sign for persona collapse without any labels. Raw surprise is **not** a reliable predictor of when surprisingly popular will help (ρ = 0.07), so that negative result is reported rather than hidden.

## Scope and limitations

* **A generative model, not LLMs.** The simulator encodes mechanisms reported in the literature. It does not show how strong those mechanisms are in any real model. The textbook regime where surprisingly popular works (Table 5, left) is an assumption; current evidence suggests real LLM crowds are closer to the right end.
* **Hand-chosen knobs.** Parameter values are not fitted to data. The natural next step is to estimate them from real persona-agent runs (for example, effective crowd size from repeated MatrAIx Playground trials).
* **No interpretability yet.** Mechanistic checks, such as probing a model's hidden states for a "knows it doesn't know" direction and testing whether persona prompts move that direction, need model weights and were not run here.

## Possible next steps

1. Fit the simulator to real persona-agent responses and report effective crowd size alongside every population-level result.
2. Elicit confidence and meta-predictions from persona agents and measure metacognitive AUROC per persona and per subgroup.
3. Probe open-weight models: does persona conditioning change the internal representation that predicts correctness, or only the surface answer?
4. Test whether post-training for calibration (rewarding accurate confidence) raises effective crowd size or only individual calibration.

---

## Related work by the author

* TePD: Temporal Privileged Distillation for Amodal Counting Under Structured Occlusion. WiML @ NeurIPS 2026. [code](https://github.com/harshitha-8/WIML_NeurIPS2026)
* Learning Object Permanence from Natural Revealing Events. DevAI @ NeurIPS 2026. [code](https://github.com/harshitha-8/DEV-AI_2026)

## Citation

```bibtex
@misc{manjunatha2026personacrowds,
  title  = {When Can a Crowd of Persona Agents Be Trusted, and Was That Proactive Action a Guess?},
  author = {Manjunatha, Harshitha},
  year   = {2026},
  howpublished = {\url{https://github.com/harshitha-8/Matrix_AI}},
  note   = {Interim research note with simulation code}
}
```

## License

MIT
