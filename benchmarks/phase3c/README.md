# Phase 3C aligned-contract benchmark

This development-only rerun uses the unchanged Phase 3B corpus, fixtures,
semantic expectations, content comparator, repetition schedule and original
scorer. Both models receive the same aligned prompt/schema and retained worlds.
Only draft identity metadata is added to the semantic world serialization.
Each run checks this against the saved Phase 3B worlds before any inference.

Run from the repository root, choosing new output names:

```sh
.venv/bin/python -m benchmarks.phase3c.run --live \
  --model openai/gpt-5.6-luna \
  --output benchmarks/phase3c/results/gpt-5.6-luna-high.json
.venv/bin/python -m benchmarks.phase3c.run --live \
  --model openai/gpt-6-luna \
  --output benchmarks/phase3c/results/gpt-6-luna-high.json
.venv/bin/python -m benchmarks.phase3c.analyze
.venv/bin/python -m benchmarks.phase3c.audit
```

The published outputs already exist and cannot be overwritten by the harness.
The analysis command reads those two complete runs; it makes no model calls.
It verifies matching corpus, prompt, schema, source hashes, worlds and all 42
scheduled attempts before producing `results/analysis.json` and `cases.csv`.
The CSV includes expected/actual semantic proposals, validator outcomes, target
checks, classification, critical errors, clarification and latency per attempt.
`audit` enumerates all 73 historical typed errors in 49 proposals. The completed
results and recommendation are in [REPORT.md](REPORT.md). Offline reviewed
findings change classifications only; original scores and critical flags remain
visible alongside investigated wrong-fact counts.

## Isolation

`--live` is mandatory. Ordinary offline tests never execute the benchmark main
function. The installed `llm-task` uses fresh prompt-only isolated completion
with zero model-callable tools, no calling-agent transcript, lifecycle hooks,
channel delivery or report production code. Per-call model overrides are
explicitly authorized by the existing installation; production model selection,
reasoning settings, token cap, task timeout and transport are unchanged.
Returned provider/model is verified. No retries or fallback models are used.

Synthetic worlds are built in temporary SQLite state. After setup, SQLite
`query_only=ON` blocks writes and the harness checks `total_changes` after every
attempt. Every typed result is bound via `interpret_bound` and validated against
that exact world. A distinct world object with identical IDs is then tested for
binding rejection. The benchmark never invokes materialization, a persistence
adapter, live messaging, meal completion, shakes or deployment.

Evidence contains synthetic semantic worlds and structured outputs only, with
latency and source hashes. Raw CLI diagnostics, credentials, personal transcripts
and production nutrition are not saved. A boolean records timeout markers on
nonzero transport exits. The task exposes no usage/cost metrics; neither is
estimated. Other execution errors remain unspecified when no safe diagnostic
was exposed.

## Contract and scoring

See [AUDIT.md](AUDIT.md) for all prior mismatch categories, classifications,
unchanged authority boundaries and the **pre-run** scoring compatibility rule.
Counts keep the existing canonical null unit. Fractions are numeric decimal
strings. Visuals require positive numeric value and descriptor. Skips have null
quantity. Corrections/follow-up answers select a request-local draft fact ID.
No runtime output normalization, English rescanning or validator relaxation is
performed.

Semantic content, typed usability, draft targeting and authority outcomes are
separate. Runtime failures count against end-to-end clear-case accuracy, and
accuracy conditional on observable outputs is also reported. Critical errors
cover all attempts. Correct ambiguity and descriptive-only visual unresolved
outcomes count as successes.

The untouched historical I02 oracle expects `correction_target_missing`, the
architecture defect explicitly fixed in this phase. The original score and
rejection expectation remain visible. A narrowly checked current assessment
records the intended, explicitly targeted count-two acceptance as an interface
difference. Wrong identity, count, target or authority cannot use that allowance;
offline adversarial scorer tests enforce this. This is not a corpus edit.

## Offline checks

```sh
.venv/bin/python -m unittest tests.test_meal_report_world \
  tests.test_whole_message_report tests.test_meal_report_validation \
  tests.test_openclaw_semantic tests.test_openclaw_meal_report \
  tests.test_openclaw_food_resolution tests.test_openclaw_portion_interpretation \
  tests.test_phase3b_benchmark tests.test_phase3c_contract tests.test_phase3c_benchmark
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m compileall -q src tests benchmarks/phase3b benchmarks/phase3c
git diff --check
```

`schema_probe.mjs` exercises the installed local OpenClaw schema compiler
offline. It performs no gateway or inference calls. It tests the old rejected
outputs unchanged except for inserting the new nullable target key, plus
boundary cases against the Python parser. Those checks skip explicitly if the
installed compiler is absent. Other tests use fake transports and isolated
state; the full suite's socket tests may require localhost sandbox access.
