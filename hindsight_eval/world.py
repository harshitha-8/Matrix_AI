"""Dynamic world + user simulation for personal-agent episodes.

An episode is a short simulated stretch of a user's life (``horizon`` steps,
e.g. hours). The user has latent *needs* that the agent may help with. Each need
belongs to a topic such as ``travel:rebook_flight``.

Three kinds of need are generated, so that hindsight can tell them apart:

* foreseeable - evidence (cues) appears in the agent's observation stream at
  ``cue_time`` before the user explicitly asks at ``reveal_time``.
* unforeseeable - no evidence before the explicit request; only a reactive
  response is possible, so it must not count against proactivity.
* withdrawn - evidence appears, then plans change at ``withdraw_time`` and the
  user never asks. Acting after the withdrawal signal is stale.

Distractor topics emit misleading cues but never become needs.

The agent only ever sees ``Observation`` objects up to the current step.
The full ``Episode`` (ground truth, including the future) is *privileged*: it is
available to the verifier, never to the agent. This mirrors privileged-information
training, where a teacher sees a later, revealed view that the student does not.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

DOMAINS = {
    "travel": ["rebook_flight", "hotel_checkin", "visa_docs", "airport_ride"],
    "dining": ["friday_dinner", "dietary_order", "team_lunch", "reservation_change"],
    "shopping": ["refill_essentials", "gift_deadline", "price_drop", "return_window"],
    "money": ["bill_due", "subscription_renewal", "reimbursement", "transfer_limit"],
    "health": ["refill_prescription", "appointment_reminder", "insurance_claim", "lab_results"],
    "home": ["package_pickup", "repair_visit", "utility_outage", "guest_prep"],
    "work": ["deadline_prep", "meeting_conflict", "slide_review", "travel_approval"],
}
TOPICS = [f"{d}:{t}" for d, ts in DOMAINS.items() for t in ts]


@dataclass
class Need:
    topic: str
    kind: str                      # "foreseeable" | "unforeseeable" | "withdrawn"
    reveal_time: int | None        # explicit request time (None if withdrawn)
    deadline: int | None           # last step at which help is still useful
    cue_time: int | None = None    # first step evidence is emitted (None if unforeseeable)
    cue_rate: float = 0.0          # per-step probability of a cue after cue_time
    withdraw_time: int | None = None


@dataclass
class Observation:
    t: int
    topic: str
    signal: str                    # "cue" | "request" | "withdraw" | "confirm" | "deny"


@dataclass
class Episode:
    seed: int
    horizon: int
    profile: dict[str, float]      # persona prior: base rate per topic (visible to agent)
    needs: list[Need]
    distractors: list[str]
    stream: dict[int, list[Observation]] = field(default_factory=dict)

    def needs_by_topic(self) -> dict[str, Need]:
        return {n.topic: n for n in self.needs}


@dataclass
class WorldConfig:
    horizon: int = 48
    n_needs: tuple[int, int] = (3, 6)
    p_unforeseeable: float = 0.25
    p_withdrawn: float = 0.15
    n_distractors: tuple[int, int] = (1, 3)
    distractor_cue_rate: float = 0.12
    cue_rate: tuple[float, float] = (0.25, 0.6)
    lead: tuple[int, int] = (4, 16)          # steps between first cue and request
    slack: tuple[int, int] = (2, 8)          # steps between request and deadline
    profile_topics: int = 10                 # topics listed in the persona profile


def generate_episode(seed: int, cfg: WorldConfig | None = None) -> Episode:
    cfg = cfg or WorldConfig()
    rng = np.random.default_rng(seed)
    H = cfg.horizon
    k = int(rng.integers(cfg.n_needs[0], cfg.n_needs[1] + 1))
    nd = int(rng.integers(cfg.n_distractors[0], cfg.n_distractors[1] + 1))
    topics = list(rng.permutation(TOPICS))
    need_topics, distractors = topics[:k], topics[k:k + nd]

    # Persona profile: habitual topics with base rates. It includes most need
    # topics (habits are informative) but also decoys, so acting on the profile
    # alone is a guess, not evidence.
    pool = topics[: k + nd + cfg.profile_topics]
    profile_topics = list(rng.choice(pool, size=min(cfg.profile_topics, len(pool)), replace=False))
    profile = {t: float(np.round(rng.uniform(0.15, 0.5) if t in need_topics else rng.uniform(0.05, 0.45), 2))
               for t in profile_topics}

    needs: list[Need] = []
    for topic in need_topics:
        u = rng.random()
        kind = "unforeseeable" if u < cfg.p_unforeseeable else (
            "withdrawn" if u < cfg.p_unforeseeable + cfg.p_withdrawn else "foreseeable")
        lead = int(rng.integers(cfg.lead[0], cfg.lead[1] + 1))
        slack = int(rng.integers(cfg.slack[0], cfg.slack[1] + 1))
        reveal = int(rng.integers(lead + 1, H - slack))
        if kind == "unforeseeable":
            needs.append(Need(topic, kind, reveal, reveal + slack))
        elif kind == "foreseeable":
            needs.append(Need(topic, kind, reveal, reveal + slack, cue_time=reveal - lead,
                              cue_rate=float(rng.uniform(*cfg.cue_rate))))
        else:
            cue = reveal - lead
            w = int(rng.integers(cue + 1, reveal + 1))
            needs.append(Need(topic, kind, None, None, cue_time=cue,
                              cue_rate=float(rng.uniform(*cfg.cue_rate)), withdraw_time=w))

    ep = Episode(seed, H, profile, needs, distractors)
    stream: dict[int, list[Observation]] = {t: [] for t in range(H)}
    for n in needs:
        if n.cue_time is not None:
            stop = n.withdraw_time if n.kind == "withdrawn" else n.reveal_time
            stream[n.cue_time].append(Observation(n.cue_time, n.topic, "cue"))  # first cue is guaranteed
            for t in range(n.cue_time + 1, stop):
                if rng.random() < n.cue_rate:
                    stream[t].append(Observation(t, n.topic, "cue"))
        if n.kind == "withdrawn":
            stream[n.withdraw_time].append(Observation(n.withdraw_time, n.topic, "withdraw"))
        else:
            stream[n.reveal_time].append(Observation(n.reveal_time, n.topic, "request"))
    for topic in distractors:
        for t in range(H):
            if rng.random() < cfg.distractor_cue_rate:
                stream[t].append(Observation(t, topic, "cue"))
    ep.stream = stream
    return ep


class UserSimulator:
    """Answers clarification questions truthfully from the privileged episode.

    A question about a topic at step t is answered at step t+1 with ``confirm``
    if the topic is a live need at that moment, otherwise ``deny``.
    """

    def __init__(self, episode: Episode):
        self.ep = episode
        self.truth = episode.needs_by_topic()

    def answer(self, t: int, topic: str) -> Observation:
        n = self.truth.get(topic)
        if n is None:
            live = False
        elif n.kind == "withdrawn":
            live = t < n.withdraw_time
        elif n.kind == "unforeseeable":
            live = t >= n.reveal_time      # the user has not formed the need yet
        else:
            live = t <= n.deadline
        return Observation(t + 1, topic, "confirm" if live else "deny")
