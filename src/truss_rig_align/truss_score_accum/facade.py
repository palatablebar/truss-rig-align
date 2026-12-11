"""Micro-batch gradient accumulator with norm clipping, LR decay, and version isolation."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, getcontext
import math
from typing import Iterable

from truss_rig_align.span_rank_reducer.schemas import RankedCandidate

from .schemas import (
    GradMicroBuffer,
    ScoreOptimConfig,
    StepReceipt,
    WeightVector,
)

_PREC = 34


def _q_grad(val: Decimal, scale: int) -> int:
    getcontext().prec = _PREC
    return int((val * Decimal(scale)).quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))


class TrussScoreAccumulatorService:
    """Maintains order-independent micro-batch gradient buffers and weight updates."""

    def __init__(
        self,
        initial_weights: WeightVector,
        config: ScoreOptimConfig | None = None,
    ) -> None:
        self._config = config or ScoreOptimConfig(rule_version=initial_weights.rule_version)
        self._weights = initial_weights
        self._buffer = GradMicroBuffer(
            rule_version=self._config.rule_version,
            scale_factor=self._config.scale_factor,
        )
        self._discarded_stale_samples = 0

    @property
    def weights(self) -> WeightVector:
        return self._weights

    @property
    def buffer(self) -> GradMicroBuffer:
        return self._buffer

    @property
    def discarded_stale_samples(self) -> int:
        return self._discarded_stale_samples

    def restore_snapshot(
        self,
        weights: WeightVector,
        g_fit_fp: int,
        g_load_fp: int,
        g_moment_fp: int,
        g_ecc_fp: int,
        sample_count: int,
    ) -> None:
        """Restore optimizer weights and uncommitted gradients after an aborted commit."""
        self._weights = WeightVector(
            weight_fit=weights.weight_fit,
            weight_load_balance=weights.weight_load_balance,
            weight_moment_margin=weights.weight_moment_margin,
            weight_eccentricity_penalty=weights.weight_eccentricity_penalty,
            step=weights.step,
            rule_version=self._config.rule_version,
        )
        self._buffer.g_fit_fp = g_fit_fp
        self._buffer.g_load_fp = g_load_fp
        self._buffer.g_moment_fp = g_moment_fp
        self._buffer.g_ecc_fp = g_ecc_fp
        self._buffer.sample_count = sample_count

    def effective_learning_rate(self, step: int | None = None) -> float:
        """Inverse-time learning-rate decay schedule."""
        cur_step = self._weights.step if step is None else step
        return self._config.base_lr / (1.0 + self._config.decay_rate * max(0, cur_step))

    def sync_rule_version(
        self,
        new_rule_version: int,
        restored_weights: WeightVector,
        config: ScoreOptimConfig | None = None,
    ) -> int:
        """Switch active rule version and purge any uncommitted stale gradients."""
        discarded = self._buffer.reset(rule_version=new_rule_version)
        self._discarded_stale_samples += discarded
        if config is not None:
            self._config = config
        else:
            self._config = ScoreOptimConfig(
                rule_version=new_rule_version,
                base_lr=self._config.base_lr,
                decay_rate=self._config.decay_rate,
                max_grad_norm=self._config.max_grad_norm,
                l2_regularization=self._config.l2_regularization,
                scale_factor=self._config.scale_factor,
                target_margin=self._config.target_margin,
            )
        self._weights = WeightVector(
            weight_fit=restored_weights.weight_fit,
            weight_load_balance=restored_weights.weight_load_balance,
            weight_moment_margin=restored_weights.weight_moment_margin,
            weight_eccentricity_penalty=restored_weights.weight_eccentricity_penalty,
            step=restored_weights.step,
            rule_version=new_rule_version,
        )
        return discarded

    def accumulate_candidates(
        self,
        candidates: Iterable[RankedCandidate],
    ) -> int:
        """Accumulate exact fixed-point ranking gradients over a micro-batch."""
        getcontext().prec = _PREC
        added = 0
        scale = self._config.scale_factor
        target_margin = Decimal.from_float(self._config.target_margin)

        for cand in candidates:
            if cand.rule_version != self._config.rule_version:
                raise ValueError(
                    f"Stale candidate version {cand.rule_version} rejected by accumulator v{self._config.rule_version}"
                )
            # Smooth target margin residual: push safe candidates toward margin, penalize excess load.
            safe_target = target_margin if cand.utilization_ratio <= 0.85 else Decimal("-0.5")
            pred = Decimal.from_float(cand.aligned_score)
            err = pred - safe_target

            g_fit = err * Decimal.from_float(cand.base_fit_score)
            g_load = -err * abs(Decimal.from_float(cand.z_load))
            g_mom = -err * abs(Decimal.from_float(cand.z_moment))
            g_ecc = -err * Decimal.from_float(cand.eccentricity_ratio)

            self._buffer.g_fit_fp += _q_grad(g_fit, scale)
            self._buffer.g_load_fp += _q_grad(g_load, scale)
            self._buffer.g_moment_fp += _q_grad(g_mom, scale)
            self._buffer.g_ecc_fp += _q_grad(g_ecc, scale)
            self._buffer.sample_count += 1
            added += 1

        return added

    def apply_accumulated_step(self) -> StepReceipt:
        """Average accumulated fixed-point gradients, clip L2 norm, and update weights."""
        if self._buffer.rule_version != self._config.rule_version:
            raise ValueError("Gradient buffer rule version out of sync with optimizer config")

        n = self._buffer.sample_count
        step_before = self._weights.step
        lr = self.effective_learning_rate(step_before)
        if n == 0:
            return StepReceipt(
                rule_version=self._config.rule_version,
                step_before=step_before,
                step_after=step_before,
                samples_applied=0,
                effective_lr=lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                weights_after=self._weights,
            )

        denom = float(n * self._buffer.scale_factor)
        reg = self._config.l2_regularization
        g_fit = self._buffer.g_fit_fp / denom + reg * self._weights.weight_fit
        g_load = self._buffer.g_load_fp / denom + reg * self._weights.weight_load_balance
        g_mom = self._buffer.g_moment_fp / denom + reg * self._weights.weight_moment_margin
        g_ecc = self._buffer.g_ecc_fp / denom + reg * self._weights.weight_eccentricity_penalty

        raw_norm = math.sqrt(g_fit * g_fit + g_load * g_load + g_mom * g_mom + g_ecc * g_ecc)
        max_norm = max(1e-12, self._config.max_grad_norm)
        was_clipped = raw_norm > max_norm
        if was_clipped:
            clip_scale = max_norm / raw_norm
            g_fit *= clip_scale
            g_load *= clip_scale
            g_mom *= clip_scale
            g_ecc *= clip_scale
            clipped_norm = max_norm
        else:
            clipped_norm = raw_norm

        # Keep physical ranking weights strictly non-negative and bounded.
        new_weights = WeightVector(
            weight_fit=max(0.05, self._weights.weight_fit - lr * g_fit),
            weight_load_balance=max(0.01, self._weights.weight_load_balance - lr * g_load),
            weight_moment_margin=max(0.01, self._weights.weight_moment_margin - lr * g_mom),
            weight_eccentricity_penalty=max(0.01, self._weights.weight_eccentricity_penalty - lr * g_ecc),
            step=step_before + 1,
            rule_version=self._config.rule_version,
        )
        self._weights = new_weights
        self._buffer.reset()
        return StepReceipt(
            rule_version=self._config.rule_version,
            step_before=step_before,
            step_after=new_weights.step,
            samples_applied=n,
            effective_lr=lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            weights_after=new_weights,
        )
