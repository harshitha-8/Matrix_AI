# Hindsight-Grounded Verification for Proactive Personal Agents

**Was it anticipation or a lucky guess?** A small, tested prototype of a verifier that uses the *revealed future* of a simulated episode to grade whether a personal agent's early actions were backed by evidence it had actually seen at the time.

Harshitha Manjunatha · PhD Candidate, Computer Engineering, The University of Texas at Dallas

---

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
experiments/run_all.py   reproduces every table and figure below
examples/llm_agent.py    evaluate a language-model agent through the same interface
tests/                   14 tests, including hand-built episodes with known labels
```

```bash
pip install numpy matplotlib pytest
python -m pytest -q                 # 14 passed
python experiments/run_all.py       # ~15 s, writes results/ and docs/
python examples/llm_agent.py        # offline stand-in; --model claude for a real model
```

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

## Related work by the author

* TePD: Temporal Privileged Distillation for Amodal Counting Under Structured Occlusion. WiML @ NeurIPS 2026. [code](https://github.com/harshitha-8/WIML_NeurIPS2026)
* Learning Object Permanence from Natural Revealing Events. DevAI @ NeurIPS 2026. [code](https://github.com/harshitha-8/DEV-AI_2026)

## License

MIT
