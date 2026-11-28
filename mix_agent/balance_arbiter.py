"""Independent safety and whole-mix quality arbitration for local corrections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping

import numpy as np


@dataclass(frozen=True)
class Arbitration:
    """Decision and evidence for a candidate correction."""

    accepted: bool
    reason: str
    score_before: float
    score_after: float
    dimensions_before: Mapping[str, float]
    dimensions_after: Mapping[str, float]


class BalanceArbiter:
    """Apply hard technical vetoes before a cautious multi-metric score check."""

    def __init__(self, min_score_delta: float = 0.02, true_peak_ceiling_dbtp: float = -1.0):
        if min_score_delta < 0:
            raise ValueError("min_score_delta must be non-negative")
        if true_peak_ceiling_dbtp >= 0:
            raise ValueError("true-peak ceiling must remain below 0 dBTP")
        self.min_score_delta = float(min_score_delta)
        self.true_peak_ceiling_dbtp = float(true_peak_ceiling_dbtp)

    def decide(
        self,
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        mix: np.ndarray,
        source_count_before: int,
        source_count_after: int,
    ) -> Arbitration:
        """Accept only finite, full-duration, safe and measurable improvements."""
        data = np.asarray(mix)
        before_score = float(before["score"])
        after_score = float(after["score"])
        before_dims = {key: float(value) for key, value in before["dimensions"].items()}
        after_dims = {key: float(value) for key, value in after["dimensions"].items()}

        if source_count_before != source_count_after:
            return Arbitration(False, "source_count_changed", before_score, after_score, before_dims, after_dims)
        if data.ndim != 2 or data.shape[1] != 2:
            return Arbitration(False, "render_not_stereo", before_score, after_score, before_dims, after_dims)
        if not data.size or not np.isfinite(data).all():
            return Arbitration(False, "non_finite_or_empty_render", before_score, after_score, before_dims, after_dims)
        before_metrics = before.get("metrics", {})
        after_metrics = after.get("metrics", {})
        if int(before_metrics.get("sample_rate", 0)) != int(after_metrics.get("sample_rate", 0)):
            return Arbitration(False, "sample_rate_changed", before_score, after_score, before_dims, after_dims)
        if abs(float(before_metrics.get("duration_sec", 0.0)) - float(after_metrics.get("duration_sec", 0.0))) > 1e-6:
            return Arbitration(False, "duration_changed", before_score, after_score, before_dims, after_dims)
        if int(after_metrics.get("clip_count", 1)) > 0:
            return Arbitration(False, "sample_clipping", before_score, after_score, before_dims, after_dims)
        if float(after_metrics.get("true_peak_dbtp", 0.0)) > self.true_peak_ceiling_dbtp:
            return Arbitration(False, "true_peak_guard", before_score, after_score, before_dims, after_dims)
        before_attack = float(before_metrics.get("attack_p95_rise_db", 0.0))
        after_attack = float(after_metrics.get("attack_p95_rise_db", 0.0))
        before_transients = float(before_metrics.get("transient_density_per_sec", 0.0))
        after_transients = float(after_metrics.get("transient_density_per_sec", 0.0))
        if before_attack > 0 and after_attack < before_attack - 3.0 and after_transients < before_transients * 0.75:
            return Arbitration(False, "transient_preservation_guard", before_score, after_score, before_dims, after_dims)
        if float(after_metrics.get("mono_fold_down_loss_db", 0.0)) > 3.0:
            return Arbitration(False, "mono_fold_down_guard", before_score, after_score, before_dims, after_dims)
        if after_score < before_score + self.min_score_delta:
            return Arbitration(False, "no_independent_score_improvement", before_score, after_score, before_dims, after_dims)
        return Arbitration(True, "whole_mix_score_improved", before_score, after_score, before_dims, after_dims)
