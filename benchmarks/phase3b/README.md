# Phase 3B whole-message semantic benchmark

This development-only harness explicitly calls the real OpenClaw `llm-task`
route. It never imports the live handler, reconciliation, draft adapter, or
materialization helper. The corpus contains synthetic fixtures and no private
message history. Run from the repository root:

```sh
.venv/bin/python -m benchmarks.phase3b.run --live \
  --model openai/gpt-5.6-luna \
  --output benchmarks/phase3b/results/current-new-run.json
```

`--live` is required. Ordinary unittest discovery makes no model calls.
`--cases A01 C01` selects a diagnostic subset; `--repetitions 1` disables
repeats. The default executes 30 cases and then two additional attempts for
six tagged cases (42 total). Existing result files cannot be overwritten.
An output must be a JSON artifact under this directory's `results/`.

GPT-6 comparison, only when the installed gateway authorizes and implements it:

```sh
.venv/bin/python -m benchmarks.phase3b.run --live \
  --model openai/gpt-6-luna \
  --output benchmarks/phase3b/results/comparison-new-run.json
```

Both models use high thinking, the identical frozen corpus, prompt, schema,
validator, request-world binding and scoring. The benchmark-local task adapter
uses the existing transport's command construction and schema-in-prompt helper.
It validates the actual returned provider/model against the requested selector;
the production extractor's GPT-5.6 pin is unchanged. It changes no token caps,
timeouts, auth selection, temperatures, production configuration or prompts.
Installed plugin defaults (including any output cap) remain in effect.

Fixtures are assembled in a temporary SQLite database using Phase 1's synthetic
menu builders, delivered recommendation lineage and isolated draft setup. After
setup `PRAGMA query_only=ON` prohibits writes. Every successful live result uses
`interpret_bound` followed by `validate_report_claims` against that same retained
world, and a second, distinct world is checked for binding rejection. Database
`total_changes` is checked after each attempt. No production database is opened.
OpenClaw's installed task runtime must guarantee prompt-only, zero-tool isolated
completion without channel delivery; otherwise do not run this harness.

## Corpus and scoring

`corpus.v1.json` defines all messages, setup selectors, expectations, category,
clarity and repetition flags. IDs in expected results are expressed as names and
active-plan relationships; actual request-local IDs are resolved against each
exact world. Results save the entire nutrition-free semantic worlds, their hashes,
corpus/prompt/schema/source hashes, expectations, structured model proposals,
validation summaries, failure classifications, latency and actual model selector.
Raw CLI stdout/stderr, credentials, production nutrition or transcripts are never
saved. The installed plugin exposes no usage or price fields, so tokens and cost
are recorded as unavailable.

Semantic comparisons ignore claim order and wording, normalize decimal values,
and permit predeclared equivalent ounce/visual units. "Both biscuits" permits
count two or `as_recommended` when both are the plan amount. Known-food missing
quantity permits an `unspecified` claim or an explicit `missing_quantity`
unresolved record. Neither alternative may gain quantity authority. Scope is
recorded, but not exact-scored where completion is unclear. Do not change these
expectations after seeing a model response to improve its score.

Semantic and deterministic outcomes are scored separately. Correct visual
semantics followed by DESCRIPTIVE_ONLY unresolved validation is a semantic
success. Critical accepted errors include wrong identity, action, quantity
ownership, active plan relationship or operation, and gaining authority where
the expectation explicitly requires unresolved/rejected validation. A malformed
or contract-invalid result never reaches the accepted production-facing path.

Offline `content.py` also compares semantic interpretation independently of
protocol usability: extra count-unit labels and skipped quantity placeholders
remain contract failures but do not change food/count ownership or skipped
action meaning. Physical units and stated numeric values remain exact; absent
visual fields and nondecimal fraction values fail this content comparison.
No altered proposal is constructed or submitted to validation. Both models use
the same comparison and frozen expectations. In evidence, `semantic_pass`
denotes exact usable typed output; `semantic_content_pass` is the separate
content score. `passed` additionally requires expected validation and no known
capability gap. This supplementary comparison was added during offline analysis
after both live runs; original pass/fail scoring is preserved.

The clear-case denominator includes explicit visual reports and corrections;
normal clear-report performance can additionally be broken out in analysis.
Unnecessary clarification is counted on clear cases when the model emits
unresolved or unspecified quantities. Correct identity ambiguity is a success.
Repeated attempts are reported separately from first-pass corpus accuracy;
critical errors cover **all** attempts.

I02 deliberately exposes a current architectural limitation: correction of an
unresolved draft identity has no stable target-fact field in the contract, and
the validator cannot match the corrected food to the unidentified pending fact.
The expected deterministic rejection is frozen, but the case cannot qualify as
an end-to-end pass merely because that known rejection is reproduced.

## Validation

```sh
.venv/bin/python -m unittest tests.test_phase3b_benchmark \
  tests.test_meal_report_world tests.test_whole_message_report \
  tests.test_meal_report_validation tests.test_openclaw_semantic \
  tests.test_openclaw_meal_report tests.test_openclaw_food_resolution \
  tests.test_openclaw_portion_interpretation
.venv/bin/python -m compileall -q src tests benchmarks/phase3b
git diff --check
```

The scorer tests include deliberate wrong accepted identity/quantity mutations,
visual authority violations, harmless visual rejection, ambiguity, missing
quantity alternatives, stale predecessor exclusion, runtime model mismatch and
cross-world binding. They are offline checks of the harness, not benchmark
results from a model.
