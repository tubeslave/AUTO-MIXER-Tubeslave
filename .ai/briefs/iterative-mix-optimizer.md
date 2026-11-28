# Iterative Offline Mix Optimizer

## Goal

Add a deterministic, offline-only optimizer that proposes one bounded, reversible
change at a time, renders and independently evaluates the complete mix, keeps only
guardrail-safe improvements, and can restore the previous best checkpoint.

## Scope

- Operate on copied audio buffers; never connect to a live mixer or write to a console.
- Reuse the existing offline action processors and analysis/evaluation modules.
- Cover static balance, EQ, dynamics, microphone phase/time relationships, and
  broad spectral-masking proxies.
- Record accepted and rejected candidates, scores, metrics, parameters, and hashes.
- Compare the current offline pipeline with the iterative pipeline on a real,
  synchronized 60-second Logoped excerpt; export loudness-matched WAV/MP3.

## Acceptance

- No source stem is overwritten.
- Each candidate is rendered and scored against the complete stereo sum.
- A candidate is rolled back if it violates headroom/finite-sample guardrails or
  fails the independent score-improvement threshold.
- Checkpoint recovery reproduces the previous accepted state.
- Synthetic tests cover deterministic behavior and safety; a real 48-stem render
  provides the musical experiment, with subjective preference clearly separated
  from technical QC.

## Baseline

At task start, `feature/iterative-mix-optimizer` is based on `ad96685639ffad5254a84af362564f17ae63fb66`.
The unmodified standard suite passed: 888 passed, 65 skipped, one warning.
The baseline artifact is rendered by `tools/offline_agent_mix.py` using the same
60-second, 48 kHz/24-bit source excerpt as the optimizer.

## Constraints and open limitations

- The requested `balance_arbiter` and `offline_checkpoint` modules do not exist in
  the current checkout; this task introduces offline equivalents under `mix_agent`.
- The connected Yandex folder documents 48 synchronized dry-edited tracks,
  48 kHz/24-bit, 14:04.8, tempo 150 BPM. The excerpt must be verified after fetch.
- Automatic scoring is a proxy, not an independent human listening verdict.
- No live OSC/MIDI/mixer commands, volume rides, external AI, or source-file edits.
