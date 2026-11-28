#!/usr/bin/env python3
"""Run the existing offline pipeline and guarded iterative optimizer on WAV stems."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "backend"))

from mix_agent.analysis.loudness import compute_level_metrics
from mix_agent.analysis.dynamics import compute_dynamics_metrics
from mix_agent.analysis.spectral import compute_spectral_metrics
from mix_agent.analysis.stereo import compute_stereo_metrics
from mix_agent.iterative_optimizer import (
    IterativeMixOptimizer,
    convert_numpy_types,
    load_stems,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_stereo(path: Path) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), always_2d=True, dtype="float32")
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    if audio.shape[1] != 2:
        raise ValueError(f"Expected mono or stereo render, received {audio.shape[1]} channels")
    return audio, int(sr)


def _match_loudness(
    baseline: np.ndarray,
    iterative: np.ndarray,
    sample_rate: int,
    target_lufs: float,
    ceiling_dbtp: float = -1.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    meter = pyln.Meter(sample_rate)
    levels = [float(meter.integrated_loudness(audio)) for audio in (baseline, iterative)]
    peaks = [float(compute_level_metrics(audio, sample_rate)[0]["true_peak_dbtp"]) for audio in (baseline, iterative)]
    max_targets = [levels[index] + ceiling_dbtp - peaks[index] for index in range(2)]
    common_target = min(float(target_lufs), *max_targets)
    gains = [common_target - value for value in levels]
    matched = [
        np.asarray(audio * (10.0 ** (gains[index] / 20.0)), dtype=np.float32)
        for index, audio in enumerate((baseline, iterative))
    ]
    measured = [float(meter.integrated_loudness(audio)) for audio in matched]
    peak_after = [float(compute_level_metrics(audio, sample_rate)[0]["true_peak_dbtp"]) for audio in matched]
    return matched[0], matched[1], {
        "requested_target_lufs": target_lufs,
        "common_target_lufs": round(common_target, 3),
        "ceiling_dbtp": ceiling_dbtp,
        "raw_integrated_lufs": [round(value, 3) for value in levels],
        "raw_true_peak_dbtp": [round(value, 3) for value in peaks],
        "gain_db": [round(value, 3) for value in gains],
        "matched_integrated_lufs": [round(value, 3) for value in measured],
        "matched_true_peak_dbtp": [round(value, 3) for value in peak_after],
        "loudness_delta_lu": round(abs(measured[0] - measured[1]), 3),
    }


def _encode_mp3(source: Path, target: Path, bitrate: str) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(source),
         "-codec:a", "libmp3lame", "-b:a", bitrate, str(target)],
        check=True,
    )


def run(args: argparse.Namespace) -> Dict[str, Any]:
    stems_dir = Path(args.stems_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_raw = out_dir / "baseline_existing_pipeline_raw.wav"
    baseline_report_path = out_dir / "baseline_existing_pipeline.json"
    optimizer_raw = out_dir / "iterative_optimizer_raw.wav"
    optimizer_report_path = out_dir / "iterative_optimizer.json"
    journal_path = out_dir / "correction_journal.jsonl"
    checkpoint_dir = out_dir / "checkpoints"

    baseline_command = [
        sys.executable, str((REPO_ROOT / args.baseline_script).resolve()),
        "--input-dir", str(stems_dir), "--output", str(baseline_raw),
        "--report", str(baseline_report_path), "--no-llm",
        "--tempo-bpm", str(args.tempo_bpm), "--genre", args.genre,
        "--master-target-lufs", str(args.target_lufs),
    ]
    if args.disable_fx:
        baseline_command.append("--disable-fx")
    baseline_run = subprocess.run(baseline_command, check=False, capture_output=True, text=True)
    if baseline_run.returncode != 0:
        failure_log = out_dir / "baseline_process_failure.log"
        failure_log.write_text(
            f"exit_code={baseline_run.returncode}\n\nSTDERR:\n{baseline_run.stderr[-12000:]}"
            f"\n\nSTDOUT (tail):\n{baseline_run.stdout[-12000:]}\n",
            encoding="utf-8",
        )
        raise RuntimeError(
            f"Existing offline pipeline failed with exit code {baseline_run.returncode}; "
            f"see {failure_log}"
        )

    stems, roles, sample_rate = load_stems(stems_dir, args.start_sec, args.duration_sec)
    optimizer = IterativeMixOptimizer(
        sample_rate=sample_rate,
        checkpoint_dir=checkpoint_dir,
        max_iterations=args.max_iterations,
        min_score_delta=args.min_score_delta,
    )
    initial = optimizer.initialize(stems, roles)
    best, summary = optimizer.optimize(initial)
    sf.write(str(optimizer_raw), best.render(), sample_rate, subtype="PCM_24")
    optimizer.write_journal(journal_path)

    baseline_audio, baseline_sr = _read_stereo(baseline_raw)
    optimizer_audio, optimizer_sr = _read_stereo(optimizer_raw)
    if baseline_sr != sample_rate or optimizer_sr != sample_rate:
        raise ValueError("Pipeline sample rates differ from the source stems")
    if baseline_audio.shape != optimizer_audio.shape:
        raise ValueError(
            f"A/B render dimensions differ: {baseline_audio.shape} vs {optimizer_audio.shape}"
        )
    matched_baseline, matched_optimizer, loudness_match = _match_loudness(
        baseline_audio, optimizer_audio, sample_rate, args.target_lufs
    )
    if loudness_match["loudness_delta_lu"] > 0.15:
        raise RuntimeError("A/B loudness match exceeded 0.15 LU")
    if max(loudness_match["matched_true_peak_dbtp"]) > -0.95:
        raise RuntimeError("A/B render exceeded the -1 dBTP safety ceiling")

    baseline_wav = out_dir / "baseline_loudness_matched.wav"
    iterative_wav = out_dir / "iterative_loudness_matched.wav"
    baseline_mp3 = out_dir / "baseline_loudness_matched.mp3"
    iterative_mp3 = out_dir / "iterative_loudness_matched.mp3"
    sf.write(str(baseline_wav), matched_baseline, sample_rate, subtype="PCM_24")
    sf.write(str(iterative_wav), matched_optimizer, sample_rate, subtype="PCM_24")
    _encode_mp3(baseline_wav, baseline_mp3, args.mp3_bitrate)
    _encode_mp3(iterative_wav, iterative_mp3, args.mp3_bitrate)

    matched_metrics = {
        "baseline": _technical_metrics(matched_baseline, sample_rate),
        "iterative": _technical_metrics(matched_optimizer, sample_rate),
    }

    baseline_manifest = json.loads(baseline_report_path.read_text(encoding="utf-8"))
    experiment = {
        "experiment": "iterative_mix_optimizer",
        "branch_base": args.branch_base,
        "source": {
            "stems_dir": str(stems_dir),
            "input_start_sec": args.start_sec,
            "source_label": args.source_label,
            "source_excerpt_start_sec": args.source_excerpt_start_sec,
            "duration_sec": args.duration_sec,
            "sample_rate": sample_rate,
            "frame_count": len(next(iter(stems.values()))),
            "stem_count": len(stems),
            "source_hashes": {path.name: _sha256(path) for path in sorted(stems_dir.glob("*.wav"))},
            "roles": roles,
        },
        "baseline": {
            "command": baseline_command,
            "raw_audio": str(baseline_raw),
            "report": baseline_report_path.name,
            "pipeline_score_report": baseline_manifest,
        },
        "optimizer": {
            "raw_audio": str(optimizer_raw),
            "summary": summary,
            "journal": journal_path.name,
            "checkpoint_dir": checkpoint_dir.name,
            "phase_diagnostics": [
                item for item in optimizer.journal if item.get("event") == "phase_analysis"
            ],
            "candidate_outcomes": [
                {
                    "candidate": item["candidate"],
                    "decision": item["decision"],
                    "rolled_back": not bool(item["decision"]["accepted"]),
                }
                for item in optimizer.journal if item.get("event") == "candidate_evaluated"
            ],
        },
        "ab_loudness_match": loudness_match,
        "matched_mix_metrics": matched_metrics,
        "outputs": {
            "baseline_wav": baseline_wav.name,
            "iterative_wav": iterative_wav.name,
            "baseline_mp3": baseline_mp3.name,
            "iterative_mp3": iterative_mp3.name,
        },
        "subjective_preference": "not assessed by automated metrics; requires level-matched listening",
    }
    retained_ids = {
        str(item.get("candidate_id"))
        for item in summary.get("accepted_actions", [])
    }
    evaluated = [item for item in optimizer.journal if item.get("event") == "candidate_evaluated"]
    experiment["optimizer"]["candidate_outcomes"] = []
    for item in evaluated:
        candidate = item["candidate"]
        decision = item["decision"]
        retained = str(candidate.get("candidate_id")) in retained_ids
        reason = decision.get("reason", "unknown")
        if decision.get("accepted") and not retained:
            reason = "another full-mix candidate scored higher"
        experiment["optimizer"]["candidate_outcomes"].append({
            "candidate": candidate,
            "decision": decision,
            "retained": retained,
            "rolled_back": not retained,
            "rollback_reason": None if retained else reason,
        })
    optimizer_report_path.write_text(
        json.dumps(convert_numpy_types(experiment), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report_md = out_dir / "comparison_report.md"
    report_md.write_text(_markdown_report(experiment), encoding="utf-8")
    experiment["output_hashes"] = {
        path.name: _sha256(path)
        for path in (baseline_raw, optimizer_raw, baseline_wav, iterative_wav, baseline_mp3, iterative_mp3)
    }
    optimizer_report_path.write_text(
        json.dumps(convert_numpy_types(experiment), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report_md.write_text(_markdown_report(experiment), encoding="utf-8")
    return experiment


def _markdown_report(data: Dict[str, Any]) -> str:
    match = data["ab_loudness_match"]
    summary = data["optimizer"]["summary"]
    actions = summary.get("accepted_actions", [])
    action_lines = [
        f"- `{item.get('action_type')}` on `{item.get('target')}`: "
        f"{json.dumps(convert_numpy_types(item.get('parameters', {})), ensure_ascii=False, sort_keys=True)}"
        for item in actions
    ] or ["- No local correction passed the independent score and safety checks."]
    before_dims = summary.get("initial_dimensions", {})
    after_dims = summary["final_metrics"].get("dimensions", {})
    dimension_lines = [
        f"| {name} | {before_dims.get(name, 0.0):.4f} | {after_dims.get(name, 0.0):.4f} |"
        for name in ("balance_score", "tonal_score", "dynamics_score", "stereo_score", "masking_score")
    ]
    phase_by_pair = {}
    for item in data["optimizer"].get("phase_diagnostics", []):
        phase_by_pair[(item.get("reference"), item.get("target"))] = item
    phase_lines = [
        f"- `{item.get('reference')}` → `{item.get('target')}`: "
        f"valid={item.get('valid')}, delay={item.get('delay_ms', 0.0):.3f} ms, "
        f"confidence={item.get('confidence', 0.0):.3f}, PSR={item.get('psr', 0.0):.2f} dB."
        for item in phase_by_pair.values()
    ] or ["- No mic pair had enough active signal for GCC-PHAT diagnostics."]
    rejection_counts = {}
    for item in data["optimizer"].get("candidate_outcomes", []):
        if item["rolled_back"]:
            action_type = item["candidate"].get("action_type", "unknown")
            reason = item.get("rollback_reason") or item["decision"].get("reason", "unknown")
            rejection_counts[(action_type, reason)] = rejection_counts.get((action_type, reason), 0) + 1
    rejection_lines = [
        f"- `{action_type}` rolled back {count}×: `{reason}`."
        for (action_type, reason), count in sorted(rejection_counts.items())
    ] or ["- No candidates were rolled back."]
    b_level = data["matched_mix_metrics"]["baseline"]["level"]
    i_level = data["matched_mix_metrics"]["iterative"]["level"]
    return "\n".join([
        "# Iterative mix optimization — A/B report",
        "",
        "## Experiment",
        "",
        f"- Source: `{data['source']['stem_count']}` synchronized stems, "
        f"{data['source']['sample_rate']} Hz, {data['source']['duration_sec']:.1f} s, "
        f"source excerpt start {data['source']['source_excerpt_start_sec']:.1f} s "
        f"({data['source']['source_label']}).",
        f"- Optimizer: {summary['accepted_candidates']} accepted / "
        f"{summary['attempted_candidates']} candidate evaluations.",
        f"- Proxy score: {summary['initial_score']:.3f} → {summary['final_score']:.3f}.",
        "- The proxy score is an engineering acceptance filter, not a listener preference model.",
        "- Automated scores are technical proxies. Listener preference has not been assessed.",
        "",
        "## Accepted local corrections",
        "",
        *action_lines,
        "",
        "## Rejected or superseded candidates",
        "",
        f"- {summary['rolled_back_candidates']} of {summary['attempted_candidates']} evaluated candidates were not retained.",
        *rejection_lines,
        "",
        "## Phase diagnostics",
        "",
        *phase_lines,
        "",
        "## Independent score dimensions",
        "",
        "| Dimension | Before | After |",
        "|---|---:|---:|",
        *dimension_lines,
        "",
        "## Matched-render measurements",
        "",
        f"| Metric | Existing pipeline | Iterative |",
        "|---|---:|---:|",
        f"| Integrated loudness | {b_level['integrated_lufs']:.2f} LUFS | {i_level['integrated_lufs']:.2f} LUFS |",
        f"| True peak | {b_level['true_peak_dbtp']:.2f} dBTP | {i_level['true_peak_dbtp']:.2f} dBTP |",
        f"| Crest factor | {data['matched_mix_metrics']['baseline']['dynamics']['crest_factor_db']:.2f} dB | "
        f"{data['matched_mix_metrics']['iterative']['dynamics']['crest_factor_db']:.2f} dB |",
        f"| Spectral centroid | {data['matched_mix_metrics']['baseline']['spectral']['spectral_centroid_hz']:.0f} Hz | "
        f"{data['matched_mix_metrics']['iterative']['spectral']['spectral_centroid_hz']:.0f} Hz |",
        f"| Mono fold-down loss | {data['matched_mix_metrics']['baseline']['stereo']['mono_fold_down_loss_db']:.2f} dB | "
        f"{data['matched_mix_metrics']['iterative']['stereo']['mono_fold_down_loss_db']:.2f} dB |",
        "",
        "## Loudness-matched exports",
        "",
        f"- Common target: {match['common_target_lufs']:.2f} LUFS; measured delta "
        f"{match['loudness_delta_lu']:.3f} LU.",
        f"- True peak: baseline {match['matched_true_peak_dbtp'][0]:.2f} dBTP; "
        f"iterative {match['matched_true_peak_dbtp'][1]:.2f} dBTP.",
        f"- WAV: `{data['outputs']['baseline_wav']}` vs `{data['outputs']['iterative_wav']}`.",
        f"- MP3: `{data['outputs']['baseline_mp3']}` vs `{data['outputs']['iterative_mp3']}`.",
        "",
        "## Evidence and replay",
        "",
        f"- Candidate journal: `{data['optimizer']['journal']}`.",
        f"- Checkpoints: `{data['optimizer']['checkpoint_dir']}/`.",
        "- Baseline is the unmodified `tools/offline_agent_mix.py` pipeline.",
        "- Each accepted candidate was re-rendered and independently scored on the full mix.",
        "- Rejected candidates restore the previous best checkpoint; source files were not modified.",
        "",
    ])


def _technical_metrics(audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
    level, limitations = compute_level_metrics(audio, sample_rate)
    dynamics = compute_dynamics_metrics(audio, sample_rate)
    peak = float(np.max(np.abs(audio)) + 1e-12)
    rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))
    dynamics["crest_factor_db"] = 20.0 * np.log10(peak / max(rms, 1e-12))
    return {
        "level": level,
        "spectral": compute_spectral_metrics(audio, sample_rate),
        "dynamics": dynamics,
        "stereo": compute_stereo_metrics(audio, sample_rate),
        "limitations": limitations,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stems-dir", required=True, help="Directory containing aligned source WAVs")
    parser.add_argument("--output-dir", required=True, help="Directory for renders, journal and reports")
    parser.add_argument("--baseline-script", default="tools/offline_agent_mix.py")
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--source-excerpt-start-sec", type=float, default=0.0,
                        help="Offset of this excerpt in the original multitrack")
    parser.add_argument("--source-label", default="local multitrack")
    parser.add_argument("--duration-sec", type=float, default=60.0)
    parser.add_argument("--tempo-bpm", type=float, default=150.0)
    parser.add_argument("--genre", default="rock")
    parser.add_argument("--target-lufs", type=float, default=-16.0)
    parser.add_argument("--max-iterations", type=int, default=8)
    parser.add_argument("--min-score-delta", type=float, default=0.02)
    parser.add_argument("--mp3-bitrate", default="320k")
    parser.add_argument("--disable-fx", action="store_true")
    parser.add_argument("--branch-base", default="ad96685639ffad5254a84af362564f17ae63fb66")
    return parser.parse_args()


if __name__ == "__main__":
    result = run(parse_args())
    print(json.dumps(convert_numpy_types({
        "source": result["source"],
        "optimizer": {
            "attempted_candidates": result["optimizer"]["summary"]["attempted_candidates"],
            "accepted_candidates": result["optimizer"]["summary"]["accepted_candidates"],
            "final_score": result["optimizer"]["summary"]["final_score"],
        },
        "ab_loudness_match": result["ab_loudness_match"],
        "outputs": result["outputs"],
        "output_hashes": result["output_hashes"],
    }), indent=2, ensure_ascii=False))
