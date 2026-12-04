"""A simulated crowd of persona agents answering multiple-choice questions.

Every agent reports three things per question, as in surprisingly-popular
elicitation (Prelec, Seung & McCoy, 2017):

* an answer (first-order judgment),
* a confidence that the answer is right (metacognitive judgment),
* a meta-prediction: the share of other agents it expects to give each answer.

The generative model has the failure modes reported for LLM persona
populations built on a shared base model:

* shared errors - for some questions the base model has a confident wrong
  belief (an "attractor" option). Persona conditioning does not remove it.
* persona collapse - with low ``diversity`` an agent mostly repeats the base
  model's answer instead of drawing on its persona's own knowledge.
* hidden experts - a minority of personas carry independent, correct
  knowledge for a question (e.g. domain experience).
* social prediction - with high ``social_accuracy`` agents' meta-predictions
  match what the crowd actually says rather than an own-answer-conditioned
  belief, which removes the signal surprisingly-popular relies on.
* metacognition - confidence tracks correctness with sensitivity
  ``meta_sensitivity`` and an ``overconfidence`` shift. Agents that echo the
  base model inherit its shared self-assessment (``shared_metacognition``).

All of this is ground truth the simulator knows and the aggregator does not.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class CrowdConfig:
    n_agents: int = 50
    n_questions: int = 400
    n_options: int = 4
    base_accuracy: float = 0.6      # P(base model's belief is correct) per question
    attractor_strength: float = 0.85  # P(a non-expert follows the base belief) when diversity = 0
    diversity: float = 0.3          # 0 = full persona collapse, 1 = personas answer independently
    expert_share: float = 0.2       # share of personas with independent correct knowledge per question
    expert_accuracy: float = 0.9
    social_accuracy: float = 0.0    # 0 = Bayesian own-answer meta-predictions, 1 = perfect social prediction
    meta_sensitivity: float = 1.5   # how strongly confidence separates right from wrong (d-prime like)
    overconfidence: float = 0.5     # positive = confidence inflated
    base_meta_sensitivity: float = 0.4  # does the shared base model know when it is wrong? (low = confident hallucinations)
    shared_metacognition: float = 0.8  # for agents echoing the base model, share of confidence that is
                                       # the base model's own (shared) self-assessment
    seed: int = 0


@dataclass
class CrowdResponses:
    truth: np.ndarray           # (Q,)
    answers: np.ndarray         # (Q, N) int
    confidence: np.ndarray      # (Q, N) in (0, 1)
    meta: np.ndarray            # (Q, N, K) predicted answer shares, rows sum to 1
    base_belief: np.ndarray     # (Q,) the shared model's preferred option
    is_expert: np.ndarray       # (Q, N) bool


def simulate(cfg: CrowdConfig) -> CrowdResponses:
    rng = np.random.default_rng(cfg.seed)
    Q, N, K = cfg.n_questions, cfg.n_agents, cfg.n_options
    truth = rng.integers(0, K, Q)
    base_ok = rng.random(Q) < cfg.base_accuracy
    wrong = (truth + rng.integers(1, K, Q)) % K
    base = np.where(base_ok, truth, wrong)

    is_expert = rng.random((Q, N)) < cfg.expert_share
    # Non-experts: follow the base belief with prob p_follow, else draw from their own weak signal.
    p_follow = cfg.attractor_strength * (1 - cfg.diversity) + (1 / K) * cfg.diversity
    follow = rng.random((Q, N)) < p_follow
    own_ok = rng.random((Q, N)) < 0.5                       # an independent but weak persona signal
    own = np.where(own_ok, truth[:, None], rng.integers(0, K, (Q, N)))
    nonexpert_answer = np.where(follow, base[:, None], own)
    expert_answer = np.where(rng.random((Q, N)) < cfg.expert_accuracy, truth[:, None], rng.integers(0, K, (Q, N)))
    answers = np.where(is_expert, expert_answer, nonexpert_answer)
    correct = answers == truth[:, None]

    # Metacognition. Agents answering from their own knowledge get an individual signal
    # that tracks their own correctness. Agents echoing the base model inherit the base
    # model's self-assessment, which is shared: a confident hallucination is confidently
    # repeated by every persona that echoes it.
    indiv = rng.normal(size=(Q, N)) + cfg.meta_sensitivity * (correct - 0.5)
    shared = rng.normal(size=(Q, 1)) + cfg.base_meta_sensitivity * (base_ok[:, None] - 0.5)
    echo = ~is_expert & follow
    a = cfg.shared_metacognition
    z = np.where(echo, a * shared + (1 - a) * indiv, indiv) + cfg.overconfidence
    confidence = 1 / (1 + np.exp(-z))

    # Meta-predictions. Bayesian part: everyone expects the base model's answer to be popular
    # (it is what "people like me" would say); an agent who answered differently still expects
    # to be in the minority. Social part: the actual answer shares of the crowd.
    actual = np.stack([(answers == k).mean(1) for k in range(K)], 1)              # (Q, K)
    bayes = np.full((Q, N, K), (1 - p_follow) / K)
    bayes[np.arange(Q)[:, None], np.arange(N)[None, :], base[:, None]] += p_follow
    own_bump = np.zeros((Q, N, K)); own_bump[np.arange(Q)[:, None], np.arange(N)[None, :], answers] = 0.1
    bayes = bayes + own_bump
    bayes /= bayes.sum(-1, keepdims=True)
    meta = (1 - cfg.social_accuracy) * bayes + cfg.social_accuracy * actual[:, None, :]
    meta = np.clip(meta + rng.normal(0, 0.02, meta.shape), 1e-4, None)
    meta /= meta.sum(-1, keepdims=True)
    return CrowdResponses(truth, answers, confidence, meta, base, is_expert)
