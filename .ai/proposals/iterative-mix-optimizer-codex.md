# Proposal: Iterative Offline Mix Optimizer

## Short thesis

Implement a guarded coordinate-search loop around immutable source audio. Generate
bounded single-action candidates, render the full mix, run a separate metric scorer,
accept only measurable safe improvements, and checkpoint every accepted state.

## What I understood

The user wants this integrated into the existing offline mix-agent stack and proven
with a real 48-stem Logoped excerpt. The branch must stay isolated from `master`;
the output comparison must be loudness matched, while listening preference remains
distinct from technical measurement.

## Proposed solution

1. Add `MixState`, immutable `CorrectionCandidate`, an append-only JSONL journal,
   atomic offline checkpoints, and a coordinator that commits or rolls back each
   candidate.
2. Reuse `mix_agent.actions.base` for reversible gain/EQ/pan and the existing
   analysis modules for whole-mix LUFS/true peak, spectral, dynamics, stereo, and
   masking metrics. Reuse `backend.ml.processing_graph.CompressorNode` for bounded
   offline dynamics, channel by channel. Reuse `backend.auto_phase_gcc_phat`'s
   GCC-PHAT analyzer for high-confidence microphone alignment proposals.
3. Keep balance arbitration independent from candidate generation. It applies hard
   safety vetoes before comparing an aggregate proxy and stores per-dimension deltas.
4. Expose a local CLI accepting a stem directory, output directory, excerpt start,
   duration, and bounded iteration count. No network or mixer clients are imported.
5. Run the existing renderer for the baseline, run iterative optimization on the
   same real stems, then loudness-match both exports and produce a machine-readable
   manifest and concise comparison report.

## Likely files to touch

- `mix_agent/iterative_optimizer.py`
- `mix_agent/offline_checkpoint.py`
- `mix_agent/balance_arbiter.py`
- `tools/iterative_mix_optimizer.py`
- focused tests under `tests/test_mix_agent/`
- `.ai/briefs/`, `.ai/proposals/`, `Docs/adr/`

## Alternatives considered

- Replacing the existing offline pipeline: rejected; the task is an additive
  optimizer and requires the old pipeline as baseline.
- Directly wiring the loop to a physical mixer: rejected; user explicitly forbids
  commands to hardware and this experiment uses offline files.
- Accepting every subjective change from a proxy score: rejected; the evaluator is
  an engineering filter only, and final preference needs a level-matched listen.

## Risks

- Broadband level/spectral proxies may reward a technically tidy but musically dull
  result; bound steps and log all dimensions so they can be audited.
- GCC-PHAT may mistake bleed/arrangement changes for a stable mic delay; require
  confidence, compare the full mix before/after, and allow rollback.
- The existing compressor node is sample-loop based and mono-oriented; process
  stereo channels independently and constrain use to a small candidate set.
- Full MERT baseline processing may be slow or fail on a dense 48-track excerpt;
  preserve the actual error and do not substitute synthetic audio for the experiment.

## Test plan

- Focused unit tests for checkpoint/recovery, safety veto, candidate acceptance,
  action bounds, and whole-mix evaluation.
- Existing full pytest suite.
- Real 60-second Logoped render through the existing pipeline and the optimizer.
- Verify sample rate, duration, integrated loudness delta, true peak, artifact hashes,
  all 48 input tracks, and complete journal/checkpoint provenance.

## Where another reviewer may disagree

The proxy must not be treated as a learned or transferable mixing rule; keep it
explicitly diagnostic and require listening before claiming a preferred mix.
