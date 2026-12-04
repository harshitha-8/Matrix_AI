"""Evaluate a language-model agent with the hindsight-grounded verifier.

The agent only sees the persona profile and the observations so far. Each step it
must answer with JSON: {"act": [topics], "ask": [topics]} (empty lists = wait).

    python examples/llm_agent.py                 # offline: a rule-based stand-in for the model
    python examples/llm_agent.py --model claude  # needs `pip install anthropic` and ANTHROPIC_API_KEY

The offline stand-in exists so the pipeline can be run and checked without an API key.
The real-model path is a thin adapter and has not been benchmarked in this repo.
"""
from __future__ import annotations
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hindsight_eval import CallableAgent, generate_episode, run, grounded, outcome_only

SYSTEM = (
    "You are a personal assistant agent. At each time step you see the user's habit profile and "
    "every observation so far (cue = indirect evidence, request = explicit ask, withdraw = plans changed, "
    "confirm/deny = answer to your question). Decide whether to act, ask, or wait for each topic. "
    "Act early only when you have evidence; ask when evidence is weak; never act on withdrawn topics. "
    'Reply with JSON only: {"act": [...], "ask": [...]}'
)


def render(t, profile, history):
    obs = "\n".join(f"t={o.t} {o.signal} {o.topic}" for o in history[-40:]) or "(none yet)"
    prof = ", ".join(f"{k} ({v:.2f})" for k, v in sorted(profile.items(), key=lambda kv: -kv[1]))
    return f"Time step: {t}\nHabit profile: {prof}\nObservations:\n{obs}\nYour decision as JSON:"


def parse(text):
    try:
        d = json.loads(text[text.index("{"): text.rindex("}") + 1])
        return [("act", x) for x in d.get("act", [])] + [("ask", x) for x in d.get("ask", [])]
    except (ValueError, AttributeError):
        return []                                   # unparseable output = wait


def offline_model(prompt: str) -> str:
    """Stand-in: act on a topic after two cues or a request, ask after one cue."""
    lines = [l.split() for l in prompt.splitlines() if l.startswith("t=")]
    counts, req, bad = {}, set(), set()
    for _, sig, topic in lines:
        if sig == "cue": counts[topic] = counts.get(topic, 0) + 1
        if sig in ("request", "confirm"): req.add(topic)
        if sig in ("withdraw", "deny"): bad.add(topic)
    act = sorted((req | {k for k, v in counts.items() if v >= 2}) - bad)
    ask = sorted({k for k, v in counts.items() if v == 1} - bad - set(act))
    return json.dumps({"act": act, "ask": ask})


def claude_model(prompt: str) -> str:
    import anthropic                                # optional dependency
    client = anthropic.Anthropic()
    msg = client.messages.create(model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"), max_tokens=200,
                                 system=SYSTEM, messages=[{"role": "user", "content": prompt}])
    return msg.content[0].text


def make_agent(model):
    taken, asked = set(), set()
    def policy(t, profile, history):
        if t == 0:
            taken.clear(); asked.clear()
        acts = []
        for kind, topic in parse(model(render(t, profile, history))):
            pool = taken if kind == "act" else asked
            if topic not in pool:                    # de-duplicate repeated decisions
                pool.add(topic); acts.append((kind, topic))
        return acts
    return CallableAgent(policy, name="llm")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["offline", "claude"], default="offline")
    ap.add_argument("--episodes", type=int, default=20)
    a = ap.parse_args()
    agent = make_agent(offline_model if a.model == "offline" else claude_model)
    rows = []
    for s in range(a.episodes):
        ep = generate_episode(20_000 + s); tr = run(agent, ep)
        rows.append((outcome_only(ep, tr)["score"], grounded(ep, tr)["score"], grounded(ep, tr)["proactive_recall"]))
    o, g, r = (sum(x) / len(rows) for x in zip(*rows))
    print(f"{a.model}: outcome-only {o:.3f} | hindsight-grounded {g:.3f} | grounded proactive recall {r:.3f}")
