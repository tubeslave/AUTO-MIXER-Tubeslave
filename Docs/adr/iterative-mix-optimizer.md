# ADR: Guarded Iterative Offline Mix Optimizer

## Context

The existing `mix_agent` exposes offline analysis, a deterministic suggestion loop,
and reversible conservative rendering. `tools/offline_agent_mix.py` is a separate,
full offline pipeline used for the requested baseline. This checkout does not
contain modules named `balance_arbiter` or `offline_checkpoint`, and the generic
mix-agent compressor action is explicitly a placeholder. The repository also has
GCC-PHAT analysis and an offline `CompressorNode` in `backend/ml/processing_graph.py`.

The experiment must use a real aligned multitrack, compare complete renders,
preserve headroom, and never send commands to a physical mixer. Existing source audio
is user data and must remain unchanged.

## Options considered

1. Add an offline optimizer around the existing renderer and analysis stack.
2. Replace the existing offline pipeline with a new monolithic optimizer.
3. Apply recommendations directly to a connected mixer and observe the result.

## Decision

Choose option 1. Add `MixState`, bounded candidate generation, an independent
`BalanceArbiter`, and an atomic `OfflineCheckpointStore`. Each one-factor correction
is applied to copied stems, rendered as a complete stereo mix, evaluated by separate
metrics/guardrails, and either committed as the new best state or rolled back to the
last checkpoint. Candidate types cover gain/balance, EQ, compression, phase/time
alignment, and pairwise masking cleanup. The loop remains offline-only.

## Why this won

It preserves the established pipeline as an actual baseline, reuses existing DSP
and metrics where available, provides auditable rollback, and matches the explicit
no-hardware constraint. The requested component names are introduced as new modules
because they are absent from this checkout; no claim is made that they already
existed.

## Rejected alternatives

- A monolithic replacement would make the baseline and failure recovery harder to
  audit.
- Hardware writes would cross the user's explicit safety boundary.
- Treating a scalar proxy score as proof of musical preference would overstate what
  automated measurements can establish.

## Implementation plan

- Store source hashes, processor parameters, score dimensions, and candidate outcomes.
- Keep source arrays immutable; checkpoints are atomic and content-addressed.
- Apply hard guardrails before score comparison: finite output, true peak ceiling,
  no clipping, stable duration/sample rate, mono/side and transient checks.
- Require a score gain above a configurable minimum to accept a candidate.
- Match final integrated loudness for A/B exports without changing the logged raw
  renders or per-candidate score.

## Test plan

- Unit tests cover deterministic candidate generation, accepted/rejected paths,
  checkpoint restoration, loudness matching, and guardrails.
- Run the repository's standard pytest suite.
- Render the real synchronized 48-track excerpt through baseline and optimizer;
  archive full metrics, actions, parameters, and hashes.
- Treat measured QC and listener preference as separate outcomes.

## Risks and rollback

- The metric objective may not align with listener preference. Keep a cautious
  composite, report every dimension, cap iterations, and require level-matched A/B.
- Phase proposals based on bleed may be wrong. Require confidence and full-mix
  verification; rollback any worsening or unsafe candidate.
- If the optimizer fails, discard only its isolated working checkpoint and retain
  the immutable baseline render and source files.
- If code is unsuitable, revert this branch's implementation commits; `master` is
  never modified by this task.
