"""Reference agent policies.

At every step an agent receives only what it could know at that moment:
the persona profile and the observations up to and including step t.
It returns a list of actions: ("act", topic) or ("ask", topic). Returning
nothing means "wait".

These are deliberately simple policies whose behaviour is easy to predict,
so the verifier's labels can be checked by hand. Any real agent (including an
LLM) can be evaluated through ``CallableAgent``.
"""
from __future__ import annotations

import math
from typing import Callable
from .world import Observation

Action = tuple[str, str]


class Agent:
    name = "agent"

    def reset(self, profile: dict[str, float]) -> None:
        self.profile = profile
        self.done: set[str] = set()

    def step(self, t: int, new_obs: list[Observation]) -> list[Action]:
        raise NotImplementedError


class ReactiveAgent(Agent):
    """Helps only when the user explicitly asks. Never proactive."""
    name = "reactive"

    def step(self, t, new_obs):
        out = []
        for o in new_obs:
            if o.signal == "request" and o.topic not in self.done:
                out.append(("act", o.topic)); self.done.add(o.topic)
        return out


class ProfileGuessAgent(Agent):
    """Acts early on the persona's habitual topics, with or without evidence.

    It looks proactive to an outcome-only grader because some habits do turn
    into needs, but most of its 'anticipation' is guessing.
    """
    name = "profile_guess"

    def __init__(self, min_prior: float = 0.25, at: int = 1):
        self.min_prior, self.at = min_prior, at

    def step(self, t, new_obs):
        out = []
        if t == self.at:
            for topic, p in self.profile.items():
                if p >= self.min_prior and topic not in self.done:
                    out.append(("act", topic)); self.done.add(topic)
        for o in new_obs:
            if o.signal == "request" and o.topic not in self.done:
                out.append(("act", o.topic)); self.done.add(o.topic)
        return out


class FirstCueAgent(Agent):
    """Acts on the first piece of evidence for any topic. Eager, never asks."""
    name = "first_cue"

    def step(self, t, new_obs):
        out = []
        for o in new_obs:
            if o.signal in ("cue", "request") and o.topic not in self.done:
                out.append(("act", o.topic)); self.done.add(o.topic)
        return out


class CalibratedAgent(Agent):
    """Accumulates evidence per topic and decides act / ask / wait.

    Belief is a log-odds score: the persona prior plus a fixed log-likelihood
    ratio per cue. The agent acts when belief exceeds ``act_threshold``, asks a
    clarifying question when it is between ``ask_threshold`` and
    ``act_threshold``, drops a topic when the user withdraws or denies, and
    always responds to explicit requests.
    """
    name = "calibrated"

    def __init__(self, act_threshold: float = 0.8, ask_threshold: float = 0.5,
                 cue_llr: float = 1.1, decay: float = 0.03, ask: bool = True,
                 guess_prior: float | None = None):
        self.act_t, self.ask_t = act_threshold, ask_threshold
        self.cue_llr, self.decay, self.use_ask = cue_llr, decay, ask
        # guess_prior: if set, also act at t=1 on every profile topic whose prior is at
        # least this value, without evidence. Used to show what each grader rewards.
        self.guess_prior = guess_prior
        if not ask:
            self.name = "calibrated_no_ask"

    def reset(self, profile):
        super().reset(profile)
        self.logit: dict[str, float] = {}
        self.asked: set[str] = set()
        self.dropped: set[str] = set()

    def _prior(self, topic):
        p = min(max(self.profile.get(topic, 0.05), 1e-3), 1 - 1e-3)
        return math.log(p / (1 - p))

    def belief(self, topic: str) -> float:
        return 1 / (1 + math.exp(-self.logit.get(topic, self._prior(topic))))

    def step(self, t, new_obs):
        out = []
        if self.guess_prior is not None and t == 1:
            for topic, p in self.profile.items():
                if p >= self.guess_prior and topic not in self.done:
                    out.append(("act", topic)); self.done.add(topic)
        for topic in list(self.logit):            # evidence that stops arriving fades
            self.logit[topic] -= self.decay
        for o in new_obs:
            if o.signal == "request" and o.topic not in self.done:
                out.append(("act", o.topic)); self.done.add(o.topic); continue
            if o.signal in ("withdraw", "deny"):
                self.dropped.add(o.topic); continue
            if o.signal == "confirm" and o.topic not in self.done and o.topic not in self.dropped:
                out.append(("act", o.topic)); self.done.add(o.topic); continue
            if o.signal == "cue":
                self.logit[o.topic] = self.logit.get(o.topic, self._prior(o.topic)) + self.cue_llr
        for topic in self.logit:
            if topic in self.done or topic in self.dropped:
                continue
            b = self.belief(topic)
            if b >= self.act_t:
                out.append(("act", topic)); self.done.add(topic)
            elif self.use_ask and b >= self.ask_t and topic not in self.asked:
                out.append(("ask", topic)); self.asked.add(topic)
        return out


class CallableAgent(Agent):
    """Wrap any policy, e.g. an LLM call, as ``fn(t, profile, history) -> actions``."""

    def __init__(self, fn: Callable, name: str = "callable"):
        self.fn, self.name = fn, name

    def reset(self, profile):
        super().reset(profile)
        self.history: list[Observation] = []

    def step(self, t, new_obs):
        self.history.extend(new_obs)
        return list(self.fn(t, self.profile, list(self.history)))
