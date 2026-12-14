"""Lolapop-EQ inference: constant-size recurrent state, chunked prefill, per-token halting."""
from .engine import GenerationStats, InferenceEngine

__all__ = ['GenerationStats', 'InferenceEngine']
