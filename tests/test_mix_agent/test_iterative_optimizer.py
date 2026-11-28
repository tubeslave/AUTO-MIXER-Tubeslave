import numpy as np
import pytest

from mix_agent.balance_arbiter import BalanceArbiter
from mix_agent.iterative_optimizer import (
    CorrectionCandidate,
    IterativeMixOptimizer,
    apply_correction,
    convert_numpy_types,
)


def _source(samples=48_000):
    t = np.arange(samples, dtype=np.float32) / 48_000
    return (0.08 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)


def test_optimizer_state_is_immutable_and_gain_is_bounded(tmp_path):
    optimizer = IterativeMixOptimizer(48_000, tmp_path / "checkpoints", max_iterations=0)
    initial = optimizer.initialize({"guitar": _source()}, {"guitar": "guitars"})
    original = initial.stems["guitar"].copy()
    candidate = CorrectionCandidate("cut", "gain_adjustment", "guitar", {"gain_db": -0.75}, "test")

    updated = apply_correction(initial, candidate)

    assert np.array_equal(initial.stems["guitar"], original)
    assert not np.array_equal(updated.stems["guitar"], original)
    with pytest.raises(TypeError):
        initial.stems["new"] = _source()
    with pytest.raises(TypeError):
        candidate.parameters["gain_db"] = 3.0
    with pytest.raises(ValueError, match="bounded"):
        apply_correction(initial, CorrectionCandidate("boost", "gain_adjustment", "guitar", {"gain_db": 2.0}, "test"))


def test_numpy_metrics_are_converted_for_json():
    result = convert_numpy_types({"scalar": np.float32(1.25), "array": np.array([1, 2])})

    assert result == {"scalar": 1.25, "array": [1, 2]}


def test_checkpoint_replay_restores_previous_accepted_state(tmp_path):
    optimizer = IterativeMixOptimizer(48_000, tmp_path / "checkpoints", max_iterations=0)
    sources = {"lead_vocal": _source(), "guitar": _source() * 0.5}
    roles = {"lead_vocal": "lead_vocal", "guitar": "guitars"}
    initial = optimizer.initialize(sources, roles)
    candidate = CorrectionCandidate("cut", "gain_adjustment", "guitar", {"gain_db": -0.75}, "test")
    accepted = apply_correction(initial, candidate)
    optimizer._commit_checkpoint(
        accepted,
        {**optimizer.evaluator.evaluate(accepted), "numpy_probe": np.float32(1.25)},
        "accepted_001",
    )
    assert optimizer.checkpoints.load_metadata()["evaluation"]["numpy_probe"] == 1.25

    restored = optimizer.restore_state(sources, roles)

    assert restored.state_hash == accepted.state_hash
    assert restored.accepted_actions == accepted.accepted_actions
    assert np.allclose(restored.render(), accepted.render(), atol=1e-7)


def test_arbiter_vetoes_unsafe_or_non_improving_full_mix():
    arbiter = BalanceArbiter(min_score_delta=0.01)
    before = {"score": 50.0, "dimensions": {"balance": 0.5}, "metrics": {"clip_count": 0, "true_peak_dbtp": -2.0, "mono_fold_down_loss_db": 0.0}}
    after = {"score": 51.0, "dimensions": {"balance": 0.6}, "metrics": {"clip_count": 0, "true_peak_dbtp": -0.5, "mono_fold_down_loss_db": 0.0}}
    mix = np.zeros((100, 2), dtype=np.float32)

    decision = arbiter.decide(before, after, mix, 2, 2)

    assert not decision.accepted
    assert decision.reason == "true_peak_guard"
    safe_after = {"score": 50.0, "dimensions": {"balance": 0.5}, "metrics": {"clip_count": 0, "true_peak_dbtp": -2.0, "mono_fold_down_loss_db": 0.0}}
    assert arbiter.decide(before, safe_after, mix, 2, 2).reason == "no_independent_score_improvement"


def test_phase_action_is_reversible_polarity_flip(tmp_path):
    optimizer = IterativeMixOptimizer(48_000, tmp_path / "checkpoints", max_iterations=0)
    initial = optimizer.initialize({"mic": _source()}, {"mic": "kick"})
    candidate = CorrectionCandidate(
        "polarity", "phase_alignment", "mic",
        {"delay_samples": 0, "invert_polarity": True, "confidence": 0.0}, "test",
    )

    flipped = apply_correction(initial, candidate)

    assert np.allclose(flipped.stems["mic"], -initial.stems["mic"], atol=1e-7)
    assert np.array_equal(initial.stems["mic"], _source())


def test_rejected_candidate_is_logged_and_prior_state_is_restored(tmp_path):
    class NeutralEvaluator:
        def evaluate(self, state):
            return {
                "score": 10.0,
                "dimensions": {"balance": 0.5},
                "metrics": {
                    "sample_rate": state.sample_rate,
                    "duration_sec": len(next(iter(state.stems.values()))) / state.sample_rate,
                    "clip_count": 0,
                    "true_peak_dbtp": -6.0,
                    "mono_fold_down_loss_db": 0.0,
                },
                "stem_rms_dbfs": {name: -30.0 for name in state.stems},
                "lead_vocal_lufs": -40.0,
                "spectral": {"band_energy_ratios": {"low_mid": 0.0}},
                "dynamics": {"crest_factor_db": 0.0},
                "masking_matrix": {},
            }

    optimizer = IterativeMixOptimizer(48_000, tmp_path / "checkpoints", max_iterations=1)
    optimizer.evaluator = NeutralEvaluator()
    initial = optimizer.initialize({"lead_vocal": _source()}, {"lead_vocal": "lead_vocal"})
    optimized, summary = optimizer.optimize(initial)

    assert optimized.state_hash == initial.state_hash
    assert summary["accepted_candidates"] == 0
    assert any(item.get("event") == "rollback" for item in optimizer.journal)
