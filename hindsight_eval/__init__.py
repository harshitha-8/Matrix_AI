"""Hindsight-grounded verification for proactive personal agents."""
from .world import WorldConfig, Episode, Need, Observation, UserSimulator, generate_episode, TOPICS, DOMAINS
from .agents import (Agent, ReactiveAgent, ProfileGuessAgent, FirstCueAgent,
                     CalibratedAgent, CallableAgent)
from .verifier import run, label, outcome_only, grounded, reward_trace, bootstrap_ci

__all__ = ["WorldConfig", "Episode", "Need", "Observation", "UserSimulator", "generate_episode",
           "TOPICS", "DOMAINS", "Agent", "ReactiveAgent", "ProfileGuessAgent", "FirstCueAgent",
           "CalibratedAgent", "CallableAgent", "run", "label", "outcome_only", "grounded",
           "reward_trace", "bootstrap_ci"]
