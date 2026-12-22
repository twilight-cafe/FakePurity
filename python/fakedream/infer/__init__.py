"""Inference: input resolution, window replay, voting and result files."""

from .runner import InferenceOutcome, VOTING_STRATEGIES, run

__all__ = ["InferenceOutcome", "VOTING_STRATEGIES", "run"]
