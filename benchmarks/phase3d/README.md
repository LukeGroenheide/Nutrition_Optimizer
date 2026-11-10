# Phase 3D final readiness probe

Development-only, opt-in real OpenClaw inference against temporary synthetic
read-only report state. No production architecture/runtime configuration or
Phase 3B/3C evidence is changed.

Completed results and the runtime-model recommendation are in [REPORT.md](REPORT.md).

`PROTOCOL.md`, `scoring.py`, the 12-case `corpus.v1.json`, frozen presentation
metadata, prompt/schema and harness sources were registered in `registration.json`
before new inference. Every run verifies that registration before and after its
26 attempts. Both models use the same schedule and high thinking. The seven
selected cases run three times; the remaining five run once. There are no
retries, fallbacks, changes to token caps/timeouts, or case-specific output fixes.

## Run

From the repository root:

```sh
.venv/bin/python -m benchmarks.phase3d.run --live \
  --model openai/gpt-5.6-luna \
  --output benchmarks/phase3d/results/gpt-5.6-luna-high.json
.venv/bin/python -m benchmarks.phase3d.run --live \
  --model openai/gpt-6-luna \
  --output benchmarks/phase3d/results/gpt-6-luna-high.json
.venv/bin/python -m benchmarks.phase3d.analyze
```

Saved live output files cannot be overwritten. Choose new output names for a
future run. The offline analysis command compares the published two complete
runs, preserves strict scores, produces `results/cases.csv` and `analysis.json`,
and separately assesses the saved Phase 3C visual-alias flag. It makes no model
calls. `preregister` created the published registration once and refuses to
overwrite it or the corpus.

## Comparison and authority

The metadata-only alias rule in `PROTOCOL.md` applies only to the same validated
food/active item and numeric visual quantity, existing aliases in the same
frozen alias tuple, and identical resolution through that exact reversible
binding. Equal amounts alone, fuzzy similarity, added aliases, another food's
calibration or descriptive-only visuals do not qualify. Counts, fractions and
other semantic axes retain strict comparison. All accepted facts must match
pre-recorded deterministic authority and amount expectations. The actual model
proposal is never normalized, rewritten or resubmitted to improve its score.

Historical strict failures/critical flags are preserved beside the compatibility
assessment; prior result files are unchanged. Diagnostics save only booleans,
exit status, elapsed time, errno if relevant and coarse allowlisted categories.
No raw CLI diagnostics, credentials, infrastructure addresses or private history
are saved. Unknown errors remain unknown.

## Isolation and verification

The existing authorized per-call model override uses the installed prompt-only
zero-tool isolated `llm-task` runtime. It has no channel delivery, lifecycle
hooks, calling-agent transcript/session reuse or production report execution.
Provider/model is checked on every successful task. GPT-6 Sol is excluded.

Fixture setup writes only disposable synthetic SQLite state. After setup,
`query_only=ON` prohibits writes and every attempt checks `total_changes`.
Typed results use `interpret_bound`, the unchanged deterministic validator,
and a distinct-world binding rejection probe. The harness invokes no draft
adapter, materialization, intake persistence, messaging, meal completion or
shake behavior. Normal unittest discovery makes no live model calls.

```sh
.venv/bin/python -m unittest tests.test_phase3d_probe
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m compileall -q src tests benchmarks/phase3d
git diff --check
```

The tests exercise existing alias success, unchanged strict flags, wrong amount,
identity, ownership, group, kind and target rejection, invented aliases,
descriptive-only conversion blocking, frozen registration parity, diagnostic
redaction and unchanged transport exceptions/parameters. Full offline socket
tests may need localhost sandbox access.
