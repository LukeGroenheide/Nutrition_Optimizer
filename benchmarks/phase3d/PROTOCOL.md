# Phase 3D final readiness probe: pre-registered protocol

This protocol and its executable comparison rule are frozen and hashed before
new inference. Production code, Phase 3B/3C evidence, semantic prompt/schema,
report-world construction and deterministic validator are unchanged.

## Corpus and repetition

Twelve synthetic cases use existing Phase 3B fixtures and Phase 3C semantic
worlds. Ten messages and semantic expectations are copied directly from Phase
3B: half/all eggs, two sweet potato quarter pieces, descriptive egg/pasta,
Biscuit count, predecessor sausage count, primary breakfast, dense ownership,
and Biscuit correction. Two new cases express quarter-of-recommended eggs and
the existing short quarter-piece alias. No private history is used.

Half eggs, long reversible visual, descriptive egg visual, Biscuit count,
breakfast, dense ownership and correction receive three attempts each. The
other five cases receive one attempt each: **26 attempts per model**. Both
GPT-5.6 Luna/high and GPT-6 Luna/high use the same inputs and schedule, with the
current model first. There are no retries, fallback or prompt adjustments.

Expected deterministic amounts/authorities are obtained offline from the same
frozen worlds and validator before inference and then recorded in the corpus.
They are benchmark oracles, never model-visible amounts or nutrition.

## General visual alias compatibility, version 1

Strict historical scoring is retained separately. A differing visual descriptor
is semantically equivalent only when **all** conditions hold:

1. The supplied food ID identifies the expected candidate; action, operation,
   active plan relationship, draft target, visual kind and stated numeric value
   still match the expected semantic facts.
2. That exact active item has a frozen `REVERSIBLE_CALIBRATED` binding validated
   against its frozen food, plan amount and display. Its calibration is the
   already retained calibration; no registry lookup substitutes another one.
3. The actual descriptor and an expected descriptor belong to the **same**
   existing alias tuple: `presentation_aliases` or `whole_item_aliases`.
   Membership uses only the existing calibration's case/whitespace normalization.
   No fuzzy similarity, new alias, cross-group equivalence or noun heuristics.
4. Both full numeric phrases resolve through that exact binding to the same
   positive official amount, and the actual accepted fact has that amount and
   `frozen_calibration` authority. Equal amounts alone are insufficient.

This comparison reads metadata/output and constructs no repaired proposal. It
does not apply to counts, measures, fractions, nonvisual kinds or descriptive
bindings. Descriptive-only visuals must retain the original semantic expectation
and deterministic unresolved outcome; no accepted amount is permitted.

All other semantic axes use existing strict comparison. Every accepted fact
must also match a pre-recorded deterministic authority/amount oracle. Wrong
food, plan relationship, quantity ownership, operation, target or conversion
remains a critical error. Original and compatibility scores are saved together.

After registration, the stored Phase 3C F03 output is assessed offline under this
rule. Its historical failure/critical flag and original artifacts are preserved.

## Runtime diagnostics and isolation

The existing real `llm-task` prompt-only zero-tool isolated route is used with
the installed authorized per-call override. Production selection remains
GPT-5.6 Luna/high; GPT-6 Sol is excluded. Token caps, timeout parameters, auth
selection, transport commands and runtime configuration are unchanged.

A benchmark-local subprocess wrapper records only elapsed time, exit status,
structured-output presence, stderr presence, timeout indication and coarse
allowlisted error categories. Raw stdout/stderr, error messages, infrastructure
addresses, credentials and transcripts are not persisted. Unknown errors stay
unknown. This wrapper does not retry or modify completion results.

Fixture setup uses temporary synthetic SQLite state, then `query_only=ON` and
per-attempt `total_changes` assertions. Each typed result is interpreted/bound
to its retained world and passed through the unchanged validator. Rebinding to
a distinct world object is tested for rejection. No persistence adapter,
materialization, meal completion, shakes, channel delivery or live handler runs.

## Readiness and model assessment

Readiness requires zero investigated wrong accepted identities/ownership,
unauthorized conversions or cross-world leaks; stable selected-model breakfast,
count authority without ounce requirements, reversible visuals, descriptive
unresolved visuals and draft targets; and no new architecture/context defect.

An acceptable selected model must return usable structured proposals for all
26 probe attempts with no execution failures or unnecessary clarification and
correct semantic/authority outcomes under the registered comparison. This is
an observed small readiness probe, not a statistical reliability guarantee.
The accumulated Phase 3C plus probe execution history and latency are reported.
Selection follows measured semantic quality, typed/execution reliability,
validator outcomes and latency, not deployment status or model age.

Even a READY finding authorizes only a recommendation for a subsequent,
explicitly controlled cutover task. No cutover/config/schema/deployment action
is part of this probe.
