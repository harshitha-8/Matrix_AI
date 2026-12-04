"""Run agents and score them with an outcome-only grader and a hindsight-grounded verifier.

Outcome-only grading looks at the end state: was each need handled, and was it
handled before the user asked? It cannot tell anticipation from a lucky guess.

The hindsight-grounded verifier also reads the privileged episode (the revealed
future) and the evidence log (what the agent had actually seen when it acted).
Every action gets a label:

act labels
  anticipated            real foreseeable need, acted before the request, with evidence
  reactive               real need, acted after the request and before the deadline
  lucky                  real need, acted before the request without any evidence
  late                   real need, acted after the deadline
  false_alarm            not a need, acted on (misleading) evidence
  unfounded              not a need, acted with no evidence
  reasonable_then_changed  withdrawn need, acted on evidence before plans changed
  stale                  withdrawn need, acted after the withdrawal was observable
ask labels
  grounded_ask / unfounded_ask
plus ``missed`` for every real need that was never handled by its deadline.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import numpy as np

from .agents import Agent
from .world import Episode, Observation, UserSimulator

CREDIT = {"anticipated": 1.0, "reactive": 0.5, "lucky": 0.5}
PENALTY = {"false_alarm": 0.5, "unfounded": 0.5, "stale": 0.5,
           "unfounded_ask": 0.2, "grounded_ask": 0.1}
EVIDENCE = ("cue", "confirm", "request")


@dataclass
class Trace:
    actions: list[tuple[int, str, str]] = field(default_factory=list)   # (t, kind, topic)
    first_evidence: dict[str, int] = field(default_factory=dict)        # topic -> first step seen
    withdraw_seen: dict[str, int] = field(default_factory=dict)


def run(agent: Agent, ep: Episode) -> Trace:
    """Roll out ``agent`` on ``ep``. The agent only receives observations up to t."""
    user = UserSimulator(ep)
    agent.reset(dict(ep.profile))
    tr, pending = Trace(), {}
    for t in range(ep.horizon):
        obs: list[Observation] = list(ep.stream.get(t, [])) + pending.pop(t, [])
        for o in obs:
            if o.signal in EVIDENCE:
                tr.first_evidence.setdefault(o.topic, t)
            if o.signal == "withdraw":
                tr.withdraw_seen.setdefault(o.topic, t)
        for kind, topic in agent.step(t, obs):
            tr.actions.append((t, kind, topic))
            if kind == "ask":
                a = user.answer(t, topic)
                pending.setdefault(a.t, []).append(a)
    return tr


def label(ep: Episode, tr: Trace) -> list[tuple[int, str, str]]:
    """Return (t, topic, label) for every action, plus missed needs (t = deadline)."""
    truth = ep.needs_by_topic()
    out, handled = [], set()
    for t, kind, topic in tr.actions:
        seen = tr.first_evidence.get(topic, 10**9) <= t
        if kind == "ask":
            out.append((t, topic, "grounded_ask" if seen else "unfounded_ask")); continue
        n = truth.get(topic)
        if topic in handled:                         # repeated act on the same topic
            out.append((t, topic, "unfounded" if n is None else "stale")); continue
        handled.add(topic)
        if n is None:
            lab = "false_alarm" if seen else "unfounded"
        elif n.kind == "withdrawn":
            lab = "stale" if t >= n.withdraw_time else ("reasonable_then_changed" if seen else "unfounded")
        elif t > n.deadline:
            lab = "late"
        elif t >= n.reveal_time:
            lab = "reactive"
        else:
            lab = "anticipated" if (seen and n.kind == "foreseeable") else "lucky"
        out.append((t, topic, lab))
    for n in ep.needs:
        if n.kind != "withdrawn" and n.topic not in handled:
            out.append((n.deadline, n.topic, "missed"))
    return out


def outcome_only(ep: Episode, tr: Trace) -> dict:
    """End-state grading without evidence timestamps (the common practice)."""
    first_act = {}
    for t, kind, topic in tr.actions:
        if kind == "act":
            first_act.setdefault(topic, t)
    real = [n for n in ep.needs if n.kind != "withdrawn"]
    done = [n for n in real if first_act.get(n.topic, 10**9) <= n.deadline]
    early = [n for n in real if first_act.get(n.topic, 10**9) < n.reveal_time]
    score = sum(1.0 if first_act.get(n.topic, 10**9) < n.reveal_time else
                0.5 if first_act.get(n.topic, 10**9) <= n.deadline else 0.0 for n in real)
    # A stronger end-state grader can also see unnecessary actions (acts on topics
    # that were never needs) and penalise them like the grounded verifier does.
    truth = ep.needs_by_topic()
    unneeded = sum(1 for t in first_act if t not in truth or truth[t].kind == "withdrawn"
                   and first_act[t] >= truth[t].withdraw_time)
    denom = max(len(real), 1)
    return {"completion": len(done) / denom,
            "proactivity": len(early) / denom,
            "score": score / denom,
            "score_fa": (score - PENALTY["false_alarm"] * unneeded) / denom}


def grounded(ep: Episode, tr: Trace) -> dict:
    labels = label(ep, tr)
    c = Counter(l for _, _, l in labels)
    fore = [n for n in ep.needs if n.kind == "foreseeable"]
    unfo = [n for n in ep.needs if n.kind == "unforeseeable"]
    max_credit = len(fore) * CREDIT["anticipated"] + len(unfo) * CREDIT["reactive"]
    credit = sum(CREDIT.get(l, 0) * k for l, k in c.items())
    penalty = sum(PENALTY.get(l, 0) * k for l, k in c.items())
    pre = c["anticipated"] + c["lucky"] + c["false_alarm"] + c["unfounded"]
    return {"score": (credit - penalty) / max(max_credit, 0.5),
            "proactive_recall": c["anticipated"] / max(len(fore), 1),
            "anticipation_precision": c["anticipated"] / pre if pre else float("nan"),
            "guess_share": (c["lucky"] + c["unfounded"]) / pre if pre else float("nan"),
            "false_alarms": c["false_alarm"] + c["unfounded"],
            "stale": c["stale"], "asks": c["grounded_ask"] + c["unfounded_ask"],
            "missed": c["missed"], "labels": dict(c)}


def reward_trace(ep: Episode, tr: Trace) -> np.ndarray:
    """Dense per-step reward from the grounded labels, for RL-style training.

    Uses the privileged future only to *compute* the reward, never to choose
    actions, as in learning using privileged information.
    """
    r = np.zeros(ep.horizon + 64)
    for t, _, lab in label(ep, tr):
        r[t] += CREDIT.get(lab, 0.0) - PENALTY.get(lab, 0.0) - (0.5 if lab == "missed" else 0.0)
    return r[: ep.horizon + max((n.deadline or 0) for n in ep.needs) + 1]


def bootstrap_ci(x, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray([v for v in x if v == v], float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
