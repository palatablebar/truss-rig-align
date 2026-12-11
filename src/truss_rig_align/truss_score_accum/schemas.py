"""Typed contracts for micro-batch ranking weight gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScoreOptimConfig:
    """Optimizer hyperparameters scoped to a safety rule version."""

    rule_version: int = 1
    base_lr: float = 0.05
    decay_rate: float = 0.1
    max_grad_norm: float = 1.0
    l2_regularization: float = 0.01
    scale_factor: int = 1_000_000_000
    target_margin: float = 1.0


@dataclass(frozen=True)
class WeightVector:
    """Four-component truss-rigging ranking weight vector."""

    weight_fit: float
    weight_load_balance: float
    weight_moment_margin: float
    weight_eccentricity_penalty: float
    step: int = 0
    rule_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize ranking weights for checkpoints and API reporting."""
        return {
            "weight_fit": self.weight_fit,
            "weight_load_balance": self.weight_load_balance,
            "weight_moment_margin": self.weight_moment_margin,
            "weight_eccentricity_penalty": self.weight_eccentricity_penalty,
            "step": self.step,
            "rule_version": self.rule_version,
        }


@dataclass
class GradMicroBuffer:
    """Fixed-point micro-batch gradient buffer ensuring micro/full-batch parity."""

    rule_version: int
    scale_factor: int = 1_000_000_000
    g_fit_fp: int = 0
    g_load_fp: int = 0
    g_moment_fp: int = 0
    g_ecc_fp: int = 0
    sample_count: int = 0

    def reset(self, rule_version: int | None = None) -> int:
        """Clear accumulated gradients and return the number of discarded samples."""
        discarded = self.sample_count
        if rule_version is not None:
            self.rule_version = rule_version
        self.g_fit_fp = 0
        self.g_load_fp = 0
        self.g_moment_fp = 0
        self.g_ecc_fp = 0
        self.sample_count = 0
        return discarded


@dataclass(frozen=True)
class StepReceipt:
    """Diagnostic receipt emitted after applying one accumulated optimizer step."""

    rule_version: int
    step_before: int
    step_after: int
    samples_applied: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    weights_after: WeightVector

    def to_dict(self) -> dict[str, Any]:
        """Serialize optimizer step receipt."""
        return {
            "rule_version": self.rule_version,
            "step_before": self.step_before,
            "step_after": self.step_after,
            "samples_applied": self.samples_applied,
            "effective_lr": self.effective_lr,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "weights_after": self.weights_after.to_dict(),
        }
