"""Guarded, deterministic offline optimization over full-mix renders.

Every proposed change is local and reversible. Candidate generation is separate
from whole-mix evaluation; unsafe or non-improving changes leave the prior state
untouched.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import soundfile as sf

from backend.auto_phase_gcc_phat import GCCPHATAnalyzer
from backend.ml.processing_graph import CompressorNode
from mix_agent.actions.base import (
    apply_gain,
    apply_parametric_eq,
    inferred_default_pan,
)
from mix_agent.analysis.loudness import compute_level_metrics
from mix_agent.analysis.masking import compute_masking_matrix
from mix_agent.analysis.dynamics import compute_dynamics_metrics
from mix_agent.analysis.spectral import compute_spectral_metrics
from mix_agent.analysis.stereo import compute_stereo_metrics
from mix_agent.balance_arbiter import Arbitration, BalanceArbiter
from mix_agent.offline_checkpoint import OfflineCheckpointStore, convert_numpy_types


ROLE_PLANES = {
    "lead_vocal": -22.0,
    "vocal": -22.0,
    "drums": -25.0,
    "kick": -25.0,
    "snare": -25.0,
    "bass": -25.0,
    "guitars": -25.0,
    "backing_vocal": -27.0,
    "keys": -30.0,
    "fx": -35.0,
}
ROLE_ALIASES = {
    "lead_vocal": "lead_vocal",
    "vocal": "lead_vocal",
    "backing_vocal": "backing_vocal",
    "kick": "drums",
    "snare": "drums",
    "drums": "drums",
    "bass": "bass",
    "guitars": "guitars",
    "keys": "keys",
    "fx": "fx",
}


def _canonical_role(role: str) -> str:
    return ROLE_ALIASES.get(role, role)


def _json_hash(value: Any) -> str:
    encoded = json.dumps(
        convert_numpy_types(value), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _array_hash(audio: np.ndarray) -> str:
    data = np.ascontiguousarray(audio)
    return hashlib.sha256(data.view(np.uint8)).hexdigest()


def _to_stereo(audio: np.ndarray, name: str, role: str) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    if data.shape[1] == 1:
        pan = inferred_default_pan(name, role)
        mono = data[:, 0]
        left_gain = math.cos((pan + 1.0) * math.pi / 4.0)
        right_gain = math.sin((pan + 1.0) * math.pi / 4.0)
        return np.column_stack((mono * left_gain, mono * right_gain)).astype(np.float32)
    if data.shape[1] == 2:
        return data.astype(np.float32, copy=False)
    raise ValueError(f"{name} has unsupported channel count {data.shape[1]}")


def render_full_mix(stems: Mapping[str, np.ndarray], roles: Mapping[str, str]) -> np.ndarray:
    """Sum every current stem to a stereo full-mix render."""
    if not stems:
        raise ValueError("At least one stem is required")
    length = max(len(audio) for audio in stems.values())
    mix = np.zeros((length, 2), dtype=np.float32)
    for name, audio in stems.items():
        rendered = _to_stereo(audio, name, roles.get(name, "unknown"))
        count = min(length, len(rendered))
        mix[:count] += rendered[:count]
    return mix


@dataclass(frozen=True)
class CorrectionCandidate:
    """One-factor local action proposed by the deterministic generator."""

    candidate_id: str
    action_type: str
    target: str
    parameters: Mapping[str, Any]
    rationale: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "action_type": self.action_type,
            "target": self.target,
            "parameters": dict(self.parameters),
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class MixState:
    """Immutable snapshot of processed stems and accepted correction history."""

    sample_rate: int
    stems: Mapping[str, np.ndarray]
    roles: Mapping[str, str]
    source_hashes: Mapping[str, str]
    accepted_actions: Tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    iteration: int = 0
    pretrim_db: float = 0.0

    def __post_init__(self) -> None:
        frozen_stems = {}
        for name, audio in self.stems.items():
            data = np.asarray(audio, dtype=np.float32)
            if data.flags.writeable:
                data = data.copy()
                data.setflags(write=False)
            frozen_stems[str(name)] = data
        frozen_actions = tuple(
            MappingProxyType({
                str(key): MappingProxyType(dict(value)) if isinstance(value, Mapping) else value
                for key, value in action.items()
            })
            for action in self.accepted_actions
        )
        object.__setattr__(self, "stems", MappingProxyType(frozen_stems))
        object.__setattr__(self, "roles", MappingProxyType(dict(self.roles)))
        object.__setattr__(self, "source_hashes", MappingProxyType(dict(self.source_hashes)))
        object.__setattr__(self, "accepted_actions", frozen_actions)

    @property
    def state_hash(self) -> str:
        return _json_hash(
            {
                "sample_rate": self.sample_rate,
                "source_hashes": dict(self.source_hashes),
                "accepted_actions": list(self.accepted_actions),
                "pretrim_db": round(self.pretrim_db, 6),
            }
        )

    def render(self) -> np.ndarray:
        return render_full_mix(self.stems, self.roles)


class CandidateGenerator:
    """Generate a bounded, score-independent set of useful local proposals."""

    def __init__(self, sample_rate: int, max_candidates: int = 8):
        self.sample_rate = int(sample_rate)
        self.max_candidates = int(max_candidates)
        self.phase_observations: List[Dict[str, Any]] = []

    @staticmethod
    def _candidate(action_type: str, target: str, parameters: Mapping[str, Any], rationale: str) -> CorrectionCandidate:
        payload = {"type": action_type, "target": target, "parameters": dict(parameters)}
        return CorrectionCandidate(_json_hash(payload)[:16], action_type, target, dict(parameters), rationale)

    def generate(self, state: MixState, metrics: Mapping[str, Any]) -> List[CorrectionCandidate]:
        self.phase_observations = []
        prior = {
            (str(item.get("action_type")), str(item.get("target")))
            for item in state.accepted_actions
            if item.get("action_type") != "gain_adjustment"
        }
        candidates: List[CorrectionCandidate] = []
        stem_levels = metrics.get("stem_rms_dbfs", {})
        role_groups: Dict[str, List[Tuple[str, float]]] = {}
        for name, role in state.roles.items():
            level = stem_levels.get(name)
            if level is None:
                continue
            canonical = _canonical_role(role)
            role_groups.setdefault(canonical, []).append((name, float(level)))

        # Correct a weak lead plane first with a small static stem-trim step.
        vocal_level = metrics.get("lead_vocal_lufs")
        accompaniment = [
            (name, level)
            for canonical, values in role_groups.items()
            if canonical != "lead_vocal"
            for name, level in values
        ]
        lead_sources = [
            (name, level) for name, level in role_groups.get("lead_vocal", [])
        ]
        if vocal_level is not None and vocal_level < -24.0 and lead_sources:
            name, _ = max(lead_sources, key=lambda item: item[1])
            accepted_gain = sum(
                float(item.get("parameters", {}).get("gain_db", 0.0))
                for item in state.accepted_actions
                if item.get("action_type") == "gain_adjustment" and item.get("target") == name
            )
            step = sum(
                1 for item in state.accepted_actions
                if item.get("action_type") == "gain_adjustment" and item.get("target") == name
            ) + 1
            if accepted_gain < 6.0:
                candidates.append(self._candidate(
                    "gain_adjustment", name, {"gain_db": 0.75, "step": step},
                    "Raise the static lead stem by 0.75 dB toward its level plane while preserving true-peak headroom.",
                ))
        elif vocal_level is not None and accompaniment:
            name, level = max(accompaniment, key=lambda item: item[1])
            if level >= float(vocal_level) - 7.0 and ("gain_adjustment", name) not in prior:
                candidates.append(self._candidate(
                    "gain_adjustment", name, {"gain_db": -0.75},
                    "Tuck the strongest accompaniment stem by 0.75 dB to test lead-vocal clearance.",
                ))

        # A static, broad low-mid cut only when the full mix shows excess low-mid energy.
        low_mid = float(metrics.get("spectral", {}).get("band_energy_ratios", {}).get("low_mid", 0.0))
        if low_mid > 0.22:
            targets = [name for name, role in state.roles.items() if _canonical_role(role) in {"guitars", "bass"}]
            for target in targets[:2]:
                if ("parametric_eq", target) not in prior:
                    candidates.append(self._candidate(
                        "parametric_eq", target,
                        {"frequency_hz": 350.0, "gain_db": -1.0, "q": 0.8},
                        "Probe a bounded 350 Hz cut because the full mix low-mid ratio is elevated.",
                    ))

        # Dynamics are limited to a single lead vocal source and reuse the existing processor.
        dynamics = metrics.get("dynamics", {})
        if float(dynamics.get("crest_factor_db", 0.0)) > 14.0:
            target = next((name for name, role in state.roles.items() if _canonical_role(role) == "lead_vocal"), None)
            if target and ("compression", target) not in prior:
                source_level = float(metrics.get("stem_rms_dbfs", {}).get(target, -36.0))
                threshold_db = max(-55.0, min(-6.0, source_level + 6.0))
                candidates.append(self._candidate(
                    "compression", target,
                    {"threshold_db": threshold_db, "ratio": 2.0, "attack_ms": 10.0,
                     "release_ms": 120.0, "knee_db": 6.0, "makeup_db": 0.0},
                    "Test gentle, measured compression on the lead source while preserving attack.",
                ))

        # Phase alignment uses the repository's GCC-PHAT analyzer and only emits
        # a proposal when analysis reports a bounded, usable delay estimate.
        for anchor, target in (("01_KICK_IN", "02_KICK_OUT"), ("03_SN_T", "04_SN_B"), ("09_OH_L", "10_OH_R")):
            a = self._find_name(state.stems, anchor)
            b = self._find_name(state.stems, target)
            if not a or not b or ("phase_alignment", b) in prior:
                continue
            delay = self._measure_delay(state.stems[a], state.stems[b], a, b)
            if delay is not None:
                candidates.append(self._candidate(
                    "phase_alignment", b, {"delay_samples": delay[0], "confidence": delay[1], "reference": a},
                    "Align a microphone pair only after high-confidence GCC-PHAT analysis.",
                ))
            else:
                candidates.append(self._candidate(
                    "phase_alignment", b,
                    {"delay_samples": 0, "invert_polarity": True, "confidence": 0.0, "reference": a},
                    "Probe a polarity flip on a known mic pair and retain it only if full-mix checks improve.",
                ))

        # Convert broad overlap into a local EQ probe, then still require the
        # independent whole-mix evaluator to show an improvement.
        masking = metrics.get("masking_matrix", {})
        if vocal_level is not None:
            guitar_names = [name for name, role in state.roles.items() if _canonical_role(role) == "guitars"]
            for name in guitar_names:
                overlap = float(masking.get("lead_vocal", {}).get(_canonical_role(state.roles[name]), 0.0))
                if overlap > 0.82 and ("spectral_masking", name) not in prior:
                    candidates.append(self._candidate(
                        "spectral_masking", name,
                        {"frequency_hz": 2800.0, "gain_db": -0.75, "q": 1.1,
                         "masking_overlap": overlap},
                        "Probe a small presence-band dip on a competing guitar after role-level overlap analysis.",
                    ))
                    break
        return candidates[: self.max_candidates]

    @staticmethod
    def _find_name(stems: Mapping[str, np.ndarray], prefix: str) -> str | None:
        return next((name for name in stems if name.startswith(prefix)), None)

    def _measure_delay(
        self,
        reference: np.ndarray,
        target: np.ndarray,
        reference_name: str = "reference",
        target_name: str = "target",
    ) -> Tuple[int, float] | None:
        ref = np.asarray(reference, dtype=np.float32)
        tgt = np.asarray(target, dtype=np.float32)
        if ref.ndim == 2:
            ref = ref.mean(axis=1)
        if tgt.ndim == 2:
            tgt = tgt.mean(axis=1)
        if len(ref) < 4096 or len(tgt) < 4096:
            return None
        window = 4096
        hop = window
        count = min(len(ref), len(tgt)) // hop
        if count <= 0:
            return None
        energies = np.asarray([
            np.mean(np.square(ref[index * hop:(index + 1) * hop]))
            + np.mean(np.square(tgt[index * hop:(index + 1) * hop]))
            for index in range(count)
        ])
        start = int(np.argmax(energies)) * hop
        if energies.max() < 1e-10:
            return None
        analyzer = GCCPHATAnalyzer(sample_rate=self.sample_rate, fft_size=window, hop_size=window, max_delay_ms=10.0)
        result = analyzer.compute_delay(ref[start:start + window], tgt[start:start + window])
        self.phase_observations.append({
            "reference": reference_name,
            "target": target_name,
            "correlation_peak": float(result.correlation_peak),
            "psr": float(result.psr),
            "snr_db": float(result.snr_db),
            "confidence": float(result.confidence),
            "coherence": float(result.coherence),
            "delay_samples": float(result.delay_samples),
            "delay_ms": float(result.delay_ms),
            "valid": bool(result.is_valid(min_correlation=0.5, min_psr=5.0)),
        })
        if not result.is_valid(min_correlation=0.5, min_psr=5.0):
            return None
        samples = int(round(float(result.delay_samples)))
        if samples == 0 or abs(samples) > int(0.010 * self.sample_rate):
            return None
        return samples, float(result.confidence)


class IndependentEvaluator:
    """Score the rendered full mix using metrics not consumed by the generator."""

    def __init__(self, sample_rate: int):
        self.sample_rate = int(sample_rate)

    def evaluate(self, state: MixState) -> Dict[str, Any]:
        mix = state.render()
        level, limitations = compute_level_metrics(mix, self.sample_rate)
        spectral = compute_spectral_metrics(mix, self.sample_rate)
        dynamics = compute_dynamics_metrics(mix, self.sample_rate)
        sample_rms = float(np.sqrt(np.mean(np.square(mix)) + 1e-12))
        sample_peak = float(np.max(np.abs(mix)) + 1e-12)
        dynamics["crest_factor_db"] = 20.0 * math.log10(sample_peak / max(sample_rms, 1e-12))
        stereo = compute_stereo_metrics(mix, self.sample_rate)
        role_audio = self._role_audio(state)
        role_lufs = {name: self._integrated_lufs(audio) for name, audio in role_audio.items()}
        stem_rms_dbfs = {
            name: 20.0 * math.log10(float(np.sqrt(np.mean(np.square(audio)) + 1e-12)))
            for name, audio in state.stems.items()
        }
        masking = compute_masking_matrix(role_audio, self.sample_rate) if role_audio else {}
        vocal_lufs = role_lufs.get("lead_vocal")

        target_errors = []
        for role, target in ROLE_PLANES.items():
            actual = role_lufs.get(role)
            if actual is not None and actual > -70.0:
                target_errors.append(min(abs(actual - target), 18.0))
        balance_error = float(np.mean(target_errors)) if target_errors else 18.0
        balance_score = max(0.0, 1.0 - balance_error / 18.0)

        low_mid_ratio = float(spectral.get("band_energy_ratios", {}).get("low_mid", 0.0))
        low_mid_excess = max(0.0, low_mid_ratio - 0.20)
        tonal_score = max(0.0, 1.0 - low_mid_excess / 0.30)

        crest = float(dynamics["crest_factor_db"])
        dynamics_score = max(0.0, 1.0 - max(0.0, 7.0 - crest, crest - 18.0) / 12.0)
        mono_loss = float(stereo.get("mono_fold_down_loss_db", 0.0))
        correlation = float(stereo.get("inter_channel_correlation", 1.0))
        stereo_score = max(0.0, 1.0 - max(0.0, mono_loss - 1.0) / 4.0 - max(0.0, -correlation) * 0.5)

        overlap_values = []
        for a, b in (("lead_vocal", "guitars"), ("drums", "bass")):
            if a in masking and b in masking:
                overlap_values.append(float(masking[a].get(b, 0.0)))
        masking_penalty = float(np.mean([max(0.0, value - 0.75) for value in overlap_values])) if overlap_values else 0.0
        masking_score = max(0.0, 1.0 - masking_penalty / 0.25)

        score = 100.0 * (
            0.60 * balance_score + 0.15 * tonal_score + 0.10 * dynamics_score
            + 0.07 * stereo_score + 0.08 * masking_score
        )
        dimensions = {
            "balance_score": round(balance_score, 6),
            "tonal_score": round(tonal_score, 6),
            "dynamics_score": round(dynamics_score, 6),
            "stereo_score": round(stereo_score, 6),
            "masking_score": round(masking_score, 6),
            "balance_error_lu": round(balance_error, 6),
            "low_mid_ratio": round(low_mid_ratio, 6),
            "crest_factor_db": round(crest, 6),
            "masking_overlap_mean": round(float(np.mean(overlap_values)) if overlap_values else 0.0, 6),
        }
        return {
            "score": round(float(score), 6),
            "dimensions": dimensions,
            "metrics": {
                **level,
                "duration_sec": round(len(mix) / self.sample_rate, 6),
                "sample_rate": self.sample_rate,
                "stereo_width": stereo.get("stereo_width", 0.0),
                "inter_channel_correlation": correlation,
                "mono_fold_down_loss_db": mono_loss,
                "attack_p95_rise_db": float(dynamics.get("attack_statistics", {}).get("p95_rise_db", 0.0)),
                "transient_density_per_sec": float(dynamics.get("transient_density", 0.0)),
                "limitations": limitations,
            },
            "spectral": spectral,
            "dynamics": dynamics,
            "role_lufs": role_lufs,
            "lead_vocal_lufs": vocal_lufs,
            "stem_rms_dbfs": stem_rms_dbfs,
            "masking_matrix": masking,
        }

    def _role_audio(self, state: MixState) -> Dict[str, np.ndarray]:
        groups: Dict[str, np.ndarray] = {}
        for name, audio in state.stems.items():
            role = _canonical_role(state.roles.get(name, "unknown"))
            if role not in ROLE_PLANES:
                continue
            data = _to_stereo(audio, name, state.roles.get(name, "unknown"))
            groups[role] = groups.get(role, np.zeros_like(data)) + data
        return groups

    def _integrated_lufs(self, audio: np.ndarray) -> float:
        try:
            import pyloudnorm as pyln

            value = float(pyln.Meter(self.sample_rate).integrated_loudness(audio))
            return value if math.isfinite(value) else -120.0
        except Exception:
            data = np.asarray(audio, dtype=np.float64)
            return 20.0 * math.log10(float(np.sqrt(np.mean(data * data)) + 1e-12))

def apply_correction(state: MixState, candidate: CorrectionCandidate) -> MixState:
    """Apply one reversible local correction to copied source buffers."""
    if candidate.target not in state.stems:
        raise KeyError(f"Unknown correction target {candidate.target}")
    stems = dict(state.stems)
    audio = np.asarray(stems[candidate.target], dtype=np.float32).copy()
    params = dict(candidate.parameters)
    role = state.roles.get(candidate.target, "unknown")
    if candidate.action_type == "gain_adjustment":
        gain = float(params["gain_db"])
        if not -1.5 <= gain <= 1.0:
            raise ValueError("gain correction is outside the bounded range")
        if gain <= 0.0:
            audio = apply_gain(audio, gain)
        else:
            audio *= 10.0 ** (gain / 20.0)
    elif candidate.action_type in {"parametric_eq", "spectral_masking"}:
        gain = float(params["gain_db"])
        if not -2.0 <= gain <= 0.75:
            raise ValueError("EQ correction is outside the bounded range")
        if not 20.0 <= float(params["frequency_hz"]) <= state.sample_rate * 0.45:
            raise ValueError("EQ frequency is outside the supported range")
        audio = apply_parametric_eq(
            audio, state.sample_rate, float(params["frequency_hz"]), gain, float(params["q"])
        )
    elif candidate.action_type == "compression":
        if role not in {"lead_vocal", "vocal", "bass", "kick", "snare", "drums"}:
            raise ValueError("compression candidate target has an unsupported role")
        node_params = {key: params[key] for key in (
            "threshold_db", "ratio", "attack_ms", "release_ms", "knee_db", "makeup_db"
        )}
        if not 1.0 <= float(node_params["ratio"]) <= 4.0 or not 5.0 <= float(node_params["attack_ms"]) <= 30.0:
            raise ValueError("compression parameters are outside bounded limits")
        if not 40.0 <= float(node_params["release_ms"]) <= 250.0 or abs(float(node_params["makeup_db"])) > 1.0:
            raise ValueError("compression parameters are outside bounded limits")
        channels = [audio] if audio.ndim == 1 else [audio[:, index] for index in range(audio.shape[1])]
        processed = []
        for channel in channels:
            node = CompressorNode(**node_params)
            processed.append(np.asarray(node.process(channel, sr=state.sample_rate), dtype=np.float32))
        audio = processed[0] if len(processed) == 1 else np.column_stack(processed)
    elif candidate.action_type == "phase_alignment":
        samples = int(params["delay_samples"])
        max_samples = int(0.010 * state.sample_rate)
        if not -max_samples <= samples <= max_samples:
            raise ValueError("phase delay exceeds 10 ms")
        if samples > 0:
            audio = np.pad(audio, ((samples, 0),) + ((0, 0),) * (audio.ndim - 1))[:len(audio)]
        elif samples < 0:
            audio = np.pad(audio[-samples:], ((0, -samples),) + ((0, 0),) * (audio.ndim - 1))[:len(audio)]
        if bool(params.get("invert_polarity", False)):
            audio = -audio
    else:
        raise ValueError(f"Unsupported correction type {candidate.action_type}")
    audio = np.asarray(audio, dtype=np.float32)
    audio.setflags(write=False)
    stems[candidate.target] = audio
    action = candidate.to_dict()
    action["iteration"] = state.iteration + 1
    return MixState(
        state.sample_rate, stems, state.roles, state.source_hashes,
        state.accepted_actions + (action,), state.iteration + 1, state.pretrim_db,
    )


class IterativeMixOptimizer:
    """Greedy bounded search with full-mix evaluation and automatic rollback."""

    def __init__(
        self,
        sample_rate: int,
        checkpoint_dir: str | Path,
        max_iterations: int = 8,
        min_score_delta: float = 0.02,
        true_peak_ceiling_dbtp: float = -1.0,
        max_candidates_per_iteration: int = 8,
    ):
        self.sample_rate = int(sample_rate)
        self.max_iterations = max(0, int(max_iterations))
        self.generator = CandidateGenerator(sample_rate, max_candidates_per_iteration)
        self.evaluator = IndependentEvaluator(sample_rate)
        self.arbiter = BalanceArbiter(min_score_delta, true_peak_ceiling_dbtp)
        self.checkpoints = OfflineCheckpointStore(checkpoint_dir)
        self.journal: List[Dict[str, Any]] = []

    def initialize(self, source_stems: Mapping[str, np.ndarray], roles: Mapping[str, str]) -> MixState:
        if not source_stems:
            raise ValueError("No source stems supplied")
        lengths = {len(audio) for audio in source_stems.values()}
        if len(lengths) != 1:
            raise ValueError("Source stems must share the same excerpt duration")
        hashes = {name: _array_hash(audio) for name, audio in source_stems.items()}
        safe_sources: Dict[str, np.ndarray] = {}
        for name, audio in source_stems.items():
            data = np.asarray(audio, dtype=np.float32).copy()
            data.setflags(write=False)
            safe_sources[name] = data
        initial = MixState(self.sample_rate, safe_sources, dict(roles), hashes)
        initial_metrics = self.evaluator.evaluate(initial)
        mix = initial.render()
        true_peak = float(initial_metrics["metrics"]["true_peak_dbtp"])
        # A fixed static bus trim establishes safe working headroom before proposals.
        trim_db = min(0.0, -6.0 - true_peak)
        if trim_db:
            trim = 10.0 ** (trim_db / 20.0)
            safe_sources = {name: np.asarray(audio * trim, dtype=np.float32) for name, audio in safe_sources.items()}
            for audio in safe_sources.values():
                audio.setflags(write=False)
        state = MixState(
            self.sample_rate, safe_sources, dict(roles), hashes,
            ({"action_type": "static_headroom_trim", "target": "mix", "gain_db": round(trim_db, 6)},),
            0, trim_db,
        )
        # Candidate identity remains based on immutable original source bytes.
        state_metrics = self.evaluator.evaluate(state)
        self._commit_checkpoint(state, state_metrics, "initial")
        self.journal.append({
            "event": "initialize", "source_hashes": hashes, "source_count": len(source_stems),
            "duration_sec": len(next(iter(source_stems.values()))) / self.sample_rate,
            "pretrim_db": round(trim_db, 6), "initial_peak_dbfs": float(np.max(np.abs(mix))),
            "initial_score_after_headroom": state_metrics["score"],
            "metrics": state_metrics,
        })
        return state

    def optimize(self, initial: MixState) -> Tuple[MixState, Dict[str, Any]]:
        current = initial
        current_evaluation = self.evaluator.evaluate(current)
        attempts = 0
        accepted = 0
        attempted: set[str] = set()
        for iteration in range(self.max_iterations):
            proposals = [item for item in self.generator.generate(current, current_evaluation) if item.candidate_id not in attempted]
            for observation in self.generator.phase_observations:
                self.journal.append({"event": "phase_analysis", "iteration": iteration + 1, **observation})
            if not proposals:
                break
            best: Tuple[CorrectionCandidate, MixState, Dict[str, Any], Arbitration] | None = None
            accepted_records = []
            for proposal in proposals:
                attempted.add(proposal.candidate_id)
                candidate_state = apply_correction(current, proposal)
                candidate_mix = candidate_state.render()
                candidate_evaluation = self.evaluator.evaluate(candidate_state)
                decision = self.arbiter.decide(
                    current_evaluation, candidate_evaluation, candidate_mix,
                    len(current.stems), len(candidate_state.stems),
                )
                attempts += 1
                entry = {
                    "event": "candidate_evaluated", "iteration": iteration + 1,
                    "candidate": proposal.to_dict(), "decision": decision.__dict__,
                    "state_before": current.state_hash, "state_after": candidate_state.state_hash,
                    "metrics_after": candidate_evaluation,
                }
                self.journal.append(entry)
                if decision.accepted:
                    accepted_records.append((proposal, candidate_state, candidate_evaluation, decision))
                    if best is None or decision.score_after > best[3].score_after:
                        best = (proposal, candidate_state, candidate_evaluation, decision)
                else:
                    self.journal.append({
                        "event": "rollback", "iteration": iteration + 1,
                        "candidate_id": proposal.candidate_id,
                        "restored_state": current.state_hash,
                        "reason": decision.reason,
                    })
            if best is not None:
                for proposal, _, _, decision in accepted_records:
                    if proposal.candidate_id != best[0].candidate_id:
                        self.journal.append({
                            "event": "rollback", "iteration": iteration + 1,
                            "candidate_id": proposal.candidate_id,
                            "restored_state": current.state_hash,
                            "reason": "another full-mix candidate scored higher",
                            "score": decision.score_after,
                        })
            if best is None:
                self.journal.append({
                    "event": "rollback", "iteration": iteration + 1,
                    "restored_state": current.state_hash,
                    "reason": "all candidates rejected by safety or independent score",
                })
                break
            proposal, candidate_state, candidate_evaluation, decision = best
            current = candidate_state
            current_evaluation = candidate_evaluation
            accepted += 1
            self._commit_checkpoint(current, current_evaluation, f"accepted_{accepted:03d}")
            self.journal.append({
                "event": "accepted", "iteration": iteration + 1,
                "candidate": proposal.to_dict(), "state_hash": current.state_hash,
                "score_delta": round(decision.score_after - decision.score_before, 6),
            })
        summary = {
            "attempted_candidates": attempts,
            "accepted_candidates": accepted,
            "rolled_back_candidates": attempts - accepted,
            "initial_score": self.journal[0]["initial_score_after_headroom"],
            "initial_dimensions": self.journal[0]["metrics"]["dimensions"],
            "final_score": current_evaluation["score"],
            "final_metrics": current_evaluation,
            "accepted_actions": list(current.accepted_actions[1:]),
            "source_count": len(current.stems),
            "duration_sec": len(next(iter(current.stems.values()))) / self.sample_rate,
            "final_state_hash": current.state_hash,
        }
        return current, summary

    def restore_state(
        self,
        source_stems: Mapping[str, np.ndarray],
        roles: Mapping[str, str],
        checkpoint_id: str | None = None,
    ) -> MixState:
        """Rebuild a persisted state from immutable sources and its action log."""
        metadata = self.checkpoints.load_metadata(checkpoint_id)
        hashes = {name: _array_hash(audio) for name, audio in source_stems.items()}
        if hashes != metadata.get("source_hashes"):
            raise ValueError("Checkpoint source hashes do not match the supplied stems")
        if dict(roles) != metadata.get("roles"):
            raise ValueError("Checkpoint roles do not match the supplied stems")
        trim_db = float(metadata.get("pretrim_db", 0.0))
        trim = 10.0 ** (trim_db / 20.0)
        restored_stems = {}
        for name, audio in source_stems.items():
            data = np.asarray(audio, dtype=np.float32).copy() * trim
            data.setflags(write=False)
            restored_stems[name] = data
        state = MixState(
            self.sample_rate,
            restored_stems,
            dict(roles),
            hashes,
            ({"action_type": "static_headroom_trim", "target": "mix", "gain_db": round(trim_db, 6)},),
            0,
            trim_db,
        )
        for item in metadata.get("accepted_actions", [])[1:]:
            candidate = CorrectionCandidate(
                candidate_id=str(item["candidate_id"]),
                action_type=str(item["action_type"]),
                target=str(item["target"]),
                parameters=dict(item["parameters"]),
                rationale=str(item.get("rationale", "restored checkpoint action")),
            )
            state = apply_correction(state, candidate)
        if state.state_hash != metadata.get("state_hash"):
            raise ValueError("Replayed checkpoint state hash does not match saved state")
        return state

    def _commit_checkpoint(self, state: MixState, evaluation: Mapping[str, Any], label: str) -> None:
        checkpoint_id = f"{label}_{state.state_hash[:12]}"
        mix = state.render()
        self.checkpoints.save(
            checkpoint_id,
            {
                "checkpoint_id": checkpoint_id,
                "state_hash": state.state_hash,
                "sample_rate": state.sample_rate,
                "source_hashes": dict(state.source_hashes),
                "roles": dict(state.roles),
                "accepted_actions": list(state.accepted_actions),
                "iteration": state.iteration,
                "pretrim_db": state.pretrim_db,
                "evaluation": evaluation,
            },
            mix,
            self.sample_rate,
        )

    def write_journal(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "".join(
                json.dumps(convert_numpy_types(item), ensure_ascii=False, sort_keys=True) + "\n"
                for item in self.journal
            ),
            encoding="utf-8",
        )


def load_stems(stem_dir: str | Path, start_sec: float, duration_sec: float) -> Tuple[Dict[str, np.ndarray], Dict[str, str], int]:
    """Load and crop synchronized stems without modifying their source files."""
    root = Path(stem_dir)
    paths = sorted(path for path in root.iterdir() if path.suffix.lower() in {".wav", ".wave"})
    if not paths:
        raise ValueError(f"No WAV stems found in {root}")
    stems: Dict[str, np.ndarray] = {}
    roles: Dict[str, str] = {}
    sample_rate = 0
    expected_frames = None
    for path in paths:
        with sf.SoundFile(str(path)) as handle:
            sample_rate = sample_rate or int(handle.samplerate)
            if int(handle.samplerate) != sample_rate:
                raise ValueError(f"Sample rate mismatch in {path.name}")
            start_frame = int(round(start_sec * sample_rate))
            count = int(round(duration_sec * sample_rate))
            if start_frame + count > len(handle):
                raise ValueError(f"Excerpt exceeds source duration for {path.name}")
            handle.seek(start_frame)
            data = handle.read(count, dtype="float32", always_2d=True)
            if len(data) != count:
                raise ValueError(f"Inconsistent excerpt length for {path.name}")
            expected_frames = expected_frames or len(data)
            if len(data) != expected_frames:
                raise ValueError("All source stems must share the selected duration")
            stems[path.stem] = np.asarray(data, dtype=np.float32)
            roles[path.stem] = _infer_role(path.stem)
    return stems, roles, sample_rate


def _infer_role(name: str) -> str:
    label = name.lower().replace("-", "_").replace(" ", "_")
    if "lead_vox" in label or "lead_vocal" in label:
        return "lead_vocal"
    if "back" in label:
        return "backing_vocal"
    if "kick" in label:
        return "kick"
    if "sn" in label or "snare" in label:
        return "snare"
    if "tom" in label or "hat" in label or "ride" in label or "oh_" in label:
        return "drums"
    if "bass" in label:
        return "bass"
    if "gtr" in label or "guitar" in label:
        return "guitars"
    if "vox" in label or "vocal" in label:
        return "lead_vocal"
    if "swist" in label or "свист" in label or label.startswith(("47_", "48_")):
        return "fx"
    return "unknown"
