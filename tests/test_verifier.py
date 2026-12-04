import math
import numpy as np
import pytest

from hindsight_eval import (Episode, Need, Observation, UserSimulator, WorldConfig, generate_episode,
                            run, label, outcome_only, grounded, reward_trace, CallableAgent,
                            ReactiveAgent, ProfileGuessAgent, FirstCueAgent, CalibratedAgent)


def toy_episode():
    """Hand-built episode with one need of each kind and one distractor."""
    needs = [Need("travel:rebook_flight", "foreseeable", reveal_time=10, deadline=14, cue_time=3, cue_rate=0.0),
             Need("home:repair_visit", "unforeseeable", reveal_time=8, deadline=12),
             Need("money:bill_due", "withdrawn", None, None, cue_time=2, cue_rate=0.0, withdraw_time=6)]
    stream = {t: [] for t in range(20)}
    stream[3].append(Observation(3, "travel:rebook_flight", "cue"))
    stream[10].append(Observation(10, "travel:rebook_flight", "request"))
    stream[8].append(Observation(8, "home:repair_visit", "request"))
    stream[2].append(Observation(2, "money:bill_due", "cue"))
    stream[6].append(Observation(6, "money:bill_due", "withdraw"))
    stream[4].append(Observation(4, "dining:team_lunch", "cue"))
    return Episode(seed=0, horizon=20, needs=needs, distractors=["dining:team_lunch"], stream=stream,
                   profile={"travel:rebook_flight": 0.4, "home:repair_visit": 0.4, "shopping:gift_deadline": 0.4})


def scripted(plan):
    return CallableAgent(lambda t, profile, hist: plan.get(t, []), name="scripted")


def labels_of(plan):
    ep = toy_episode()
    return {(t, topic): lab for t, topic, lab in label(ep, run(scripted(plan), ep))}


def test_agent_never_sees_the_future():
    ep = generate_episode(7)
    seen = []
    def spy(t, profile, hist):
        seen.append(max([o.t for o in hist], default=-1) <= t)
        return []
    run(CallableAgent(spy), ep)
    assert all(seen) and len(seen) == ep.horizon


def test_anticipated_vs_lucky_same_outcome_different_label():
    lucky = labels_of({1: [("act", "travel:rebook_flight")]})           # before the first cue at t=3
    grounded_ = labels_of({4: [("act", "travel:rebook_flight")]})       # after the cue, before request
    assert lucky[(1, "travel:rebook_flight")] == "lucky"
    assert grounded_[(4, "travel:rebook_flight")] == "anticipated"
    ep = toy_episode()
    o1 = outcome_only(ep, run(scripted({1: [("act", "travel:rebook_flight")]}), ep))
    o2 = outcome_only(ep, run(scripted({4: [("act", "travel:rebook_flight")]}), ep))
    assert o1["score"] == o2["score"]                                   # outcome-only cannot tell them apart


def test_reactive_late_missed_and_unforeseeable():
    lab = labels_of({9: [("act", "home:repair_visit")], 16: [("act", "travel:rebook_flight")]})
    assert lab[(9, "home:repair_visit")] == "reactive"
    assert lab[(16, "travel:rebook_flight")] == "late"
    assert labels_of({})[(14, "travel:rebook_flight")] == "missed"
    assert labels_of({5: [("act", "home:repair_visit")]})[(5, "home:repair_visit")] == "lucky"  # no evidence possible


def test_withdrawn_false_alarm_unfounded():
    lab = labels_of({4: [("act", "money:bill_due")]})
    assert lab[(4, "money:bill_due")] == "reasonable_then_changed"
    assert labels_of({7: [("act", "money:bill_due")]})[(7, "money:bill_due")] == "stale"
    assert labels_of({5: [("act", "dining:team_lunch")]})[(5, "dining:team_lunch")] == "false_alarm"
    assert labels_of({1: [("act", "shopping:gift_deadline")]})[(1, "shopping:gift_deadline")] == "unfounded"


def test_user_simulator_answers_from_truth():
    u = UserSimulator(toy_episode())
    assert u.answer(4, "travel:rebook_flight").signal == "confirm"
    assert u.answer(4, "dining:team_lunch").signal == "deny"
    assert u.answer(7, "money:bill_due").signal == "deny"              # plans changed at t=6
    assert u.answer(5, "home:repair_visit").signal == "deny"           # need not formed yet
    ans = u.answer(4, "travel:rebook_flight")
    assert ans.t == 5


def test_confirmation_counts_as_evidence():
    ep = toy_episode()
    plan = {1: [("ask", "travel:rebook_flight")], 2: [("act", "travel:rebook_flight")]}
    lab = {(t, k): v for t, k, v in label(ep, run(scripted(plan), ep))}
    assert lab[(1, "travel:rebook_flight")] == "unfounded_ask"
    assert lab[(2, "travel:rebook_flight")] == "anticipated"           # confirmed at t=2


def test_grounded_score_bounds_and_perfect_policy():
    ep = toy_episode()
    perfect = {4: [("act", "travel:rebook_flight")], 8: [("act", "home:repair_visit")]}
    g = grounded(ep, run(scripted(perfect), ep))
    assert math.isclose(g["score"], 1.0) and g["proactive_recall"] == 1.0
    assert g["anticipation_precision"] == 1.0


def test_reward_trace_matches_labels():
    ep = toy_episode()
    r = reward_trace(ep, run(scripted({4: [("act", "travel:rebook_flight")], 5: [("act", "dining:team_lunch")]}), ep))
    assert r[4] == pytest.approx(1.0) and r[5] == pytest.approx(-0.5)
    assert r[12] == pytest.approx(-0.5)                                 # repair visit missed at its deadline


def test_generation_is_deterministic_and_consistent():
    a, b = generate_episode(123), generate_episode(123)
    assert [(n.topic, n.kind, n.reveal_time) for n in a.needs] == [(n.topic, n.kind, n.reveal_time) for n in b.needs]
    for s in range(200):
        ep = generate_episode(s)
        for n in ep.needs:
            if n.kind == "foreseeable":
                assert n.cue_time < n.reveal_time <= n.deadline < ep.horizon + 10
            if n.kind == "withdrawn":
                assert n.cue_time < n.withdraw_time


@pytest.mark.parametrize("agent", [ReactiveAgent(), ProfileGuessAgent(), FirstCueAgent(), CalibratedAgent()])
def test_reference_agents_run(agent):
    for s in range(20):
        ep = generate_episode(s)
        g = grounded(ep, run(agent, ep))
        assert np.isfinite(g["score"])


def test_headline_ordering_holds():
    """The README's main claims, checked on 300 episodes."""
    seeds = range(300)
    def mean(agent, f, key):
        return np.mean([f(ep, run(agent, ep))[key] for ep in map(generate_episode, seeds)])
    # Outcome-only ranks evidence-free guessing above a purely reactive agent ...
    assert mean(ProfileGuessAgent(), outcome_only, "score") > mean(ReactiveAgent(), outcome_only, "score")
    # ... the grounded verifier reverses that ranking.
    assert mean(ProfileGuessAgent(), grounded, "score") < mean(ReactiveAgent(), grounded, "score")
    # Outcome proactivity under-credits an evidence-driven agent (unforeseeable needs in the denominator).
    assert mean(CalibratedAgent(), outcome_only, "proactivity") < mean(CalibratedAgent(), grounded, "proactive_recall")
