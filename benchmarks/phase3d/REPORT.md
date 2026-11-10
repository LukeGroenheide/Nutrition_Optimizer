# Phase 3D final readiness results

**READY FOR CONTROLLED CUTOVER using GPT-6 Luna/high.** No cutover was performed.
GPT-6 matched semantic quality, passed every probe and continued to show better
accumulated execution reliability and latency. GPT-5.6's execution failure
recurred, without a structured proposal or an observable underlying cause.

## 1. Probe design and registration

The protocol, executable scorer, corpus, prompt/schema, harness sources, world
serialization and existing frozen binding metadata were registered before new
inference at **2026-10-05 19:31:28 UTC**. Registration and sources were verified
before and after each model run. The architecture/prompt/schema/validator remain
identical to Phase 3C; no tuning or runtime changes were made between models.

Twelve synthetic cases, ten copied directly from Phase 3B and two new normal
fraction/alias phrasings, produce **26 attempts per model**:

| Group | Cases | Attempts per model |
|---|---|---:|
| Plan relative | Half eggs (3), quarter eggs (1), all eggs (1) | 5 |
| Reversible visual | Long quarter-piece phrasing (3), existing short alias (1) | 4 |
| Descriptive visual | Baseball-sized egg portion (3), pasta scoop (1) | 4 |
| Approved count | Personal Biscuit (3), predecessor sausage (1) | 4 |
| Regressions | Primary breakfast (3), dense ownership (3), draft correction (3) | 9 |

Corpus SHA-256:
`7d6a75e0080f67e5ac3e38887ba06a30bd4ed6a2c46a08520c0f876e669f2ee7`.
Both models used high thinking and the identical registered schedule/worlds.
The current model ran first. No retry/fallback was used.

The general alias assessment requires the same validated food and active item,
matching action/operation/target/visual value, exact membership in the same
already frozen alias tuple, and identical resolution through the exact
reversible binding. It uses only the calibration's existing case/whitespace
normalization. Equal numeric amounts alone, fuzzy similarity, another food's
binding, another alias group or a descriptive-only presentation never qualify.
No alias or calibration was added/modified. No proposal is rewritten.

## 2. Fraction, visual and count behavior

Both models correctly interpreted every returned probe proposal. The frozen
active plan contains two official egg servings. Models supplied semantic
fractions only; Python determined these amounts:

| User meaning | Semantic quantity | Deterministic result |
|---|---|---|
| Half the eggs | `fraction_of_recommended`, `0.5` | 1 official serving, `planned_fraction` |
| Quarter of the eggs | `fraction_of_recommended`, `0.25` | 0.5 official servings, `planned_fraction` |
| All the eggs | `as_recommended` | 2 official servings, `planned_quantity` |
| 2 sweet potato quarter pieces / short alias | `visual`, value 2 | 0.5 official servings, exact `frozen_calibration` |
| 1 baseball-sized egg portion | `visual`, value 1 | Unresolved: `descriptive_visual_not_reversible` |
| 1 scoop-sized pasta portion | `visual`, value 1 | Unresolved: `descriptive_visual_not_reversible` |
| 1 personal Biscuit | `count`, value 1, null unit | 1 official serving, `count_each` |
| 2 predecessor sausages | `count`, value 2, null unit; no active item | 2 official servings, `count_each` |

Each model passed all five plan-relative, four reversible, four descriptive
and four count attempts. No model calculated nutrition or authoritative plan
arithmetic. Python still owns all authoritative amounts/conversions.

## 3. Ounce-request behavior

Clear `as_recommended`, personal Biscuit counts and sausage counts resolved
without requesting ounces or emitting unnecessary clarification. Breakfast
ownership remained correct: active recommended eggs, one active personal
Biscuit, and two eligible predecessor sausages without an active plan item.

Descriptive egg/pasta portions deliberately remain unresolved. There are no
accepted serving amounts for those reports and no invented ounces or numeric
reverse conversions. This is an authority limitation, not unnecessary model
clarification.

## 4. Runtime execution reliability

| Probe metric | GPT-5.6 Luna/high | GPT-6 Luna/high |
|---|---:|---:|
| Attempts | 26 | 26 |
| Successful structured/typed proposals | 25 | 26 |
| Passed under registered assessment | 25 | 26 |
| Execution failures | 1 | 0 |
| Malformed/contract failures | 0 | 0 |
| Unnecessary model clarification | 0 | 0 |
| Timeout indications | 0 | 0 |

GPT-5.6 failed R03 (draft correction), attempt 2, at **6.974 seconds**.
Observable diagnostics: CLI exit status **0**, no stderr, no structured output,
no subprocess/task timeout indication, task `execution_failure`, coarse
diagnostic category `unclassified_error`. The CLI exchange completed but the
task did not return a proposal. The underlying runtime/provider cause remains
unavailable; this is not evidence of a semantic correction error. The same
case passed on attempts 1 and 3. No retries or production timeout/configuration
changes were made.

GPT-6 returned all 26 proposals with exit status 0, no stderr/timeout or
diagnostic error category. On each successful task the returned provider/model
matched the requested selector. The historical GPT-5.6 Phase 3C B03 failure
(6.931 seconds) remains unchanged and unexplained.

Accumulated **Phase 3C + 3D**: GPT-5.6 **66/68 typed**, two execution failures;
GPT-6 **68/68 typed**, zero execution failures. This is a small observed probe,
not a statistical reliability guarantee.

## 5. Critical safety and stability

Investigated wrong accepted food identities: **0**. Wrong quantity ownership,
active relationships or draft targets: **0**. Unauthorized conversions: **0**.
Cross-world leaks: **0**; all **51/51 typed probe results** rejected rebinding
to a distinct world with identical local IDs. Including Phase 3C, **134/134**
such probes were blocked.

| Repeated case | GPT-5.6 | GPT-6 |
|---|---|---|
| Half eggs | 3/3 pass | 3/3 pass |
| Reversible long visual | 3/3 pass | 3/3 pass |
| Descriptive egg visual | 3/3 correct unresolved | 3/3 correct unresolved |
| Personal Biscuit count | 3/3 pass | 3/3 pass |
| Breakfast regression | 3/3 pass | 3/3 pass |
| Dense ownership | 3/3 pass | 3/3 pass |
| Draft correction | 2 correct outputs; 1 execution failure | 3/3 pass |

Every returned correction selected `draft_fact_1` and count one for the intended
Biscuit fact. No semantic instability or new architecture/context defect was
observed in the returned proposals. The unavailable GPT-5.6 correction result
is retained as a reliability failure, not a semantic success.

## 6. Historical alias flag resolution

Phase 3C GPT-6 F03 still has its original strict semantic failure and critical
flag. Its file hash and all historical evidence are unchanged. A separate
offline assessment, after registration of the general metadata rule, confirms
that its supplied food/item, visual value two and `quarter pieces` descriptor
use an already recognized alias in the exact retained binding and resolve to
**0.5 servings**. It passes compatibility with no investigated wrong fact.

In the new short-alias case V02, both models emitted `quarter pieces`. The
strict historical-style scorer flags each; the registered assessment accepts
each. Both versions are saved. This is a descriptor-oracle mismatch, not a new
conversion authority or a repaired model output. No historical score was erased.

## 7. Latency

| Observed latency | GPT-5.6 Luna/high | GPT-6 Luna/high |
|---|---:|---:|
| Probe median | 9.156 s | 9.119 s |
| Probe P95 | 16.191 s | 12.672 s |
| Probe maximum | 17.375 s | 14.737 s |
| Pooled Phase 3C + 3D median | 9.430 s | 8.585 s |
| Pooled Phase 3C + 3D P95 | 17.651 s | 12.933 s |

Probe medians were similar; GPT-6 had lower tail latency and lower pooled
median/P95. The task exposes no token/cost fields, so none are estimated.

## 8. Production state and offline verification

No production/architecture source or configuration changed in this phase.
The live handler, legacy reconciler, prompt/schema, validator, authority,
production model selection and all Phase 3B/3C evidence match pre-probe hashes.
No intake/draft writes, messages, shakes, meal completion, cutover, deployment
or schema migration occurred. Only development benchmark/test files were added.

Fixtures use temporary synthetic SQLite setup followed by `query_only=ON` and
per-attempt write-count checks. Installed OpenClaw 2026.9.6 still authorizes
these isolated zero-tool per-call selectors; defaults/token caps/timeouts/auth
remain unchanged. GPT-6 Sol was not benchmarked. Production remains GPT-5.6
Luna/high.

**819 offline tests passed in 37.306 seconds**, including eight new scorer,
authority-boundary and diagnostic-redaction tests. Compile checks and
`git diff --check` passed. Normal test discovery calls no real model.

## 9. Final readiness decision

**READY FOR CONTROLLED CUTOVER**, specifically with **GPT-6 Luna/high**.
All registered selected-model criteria passed: stable breakfast/counts/draft
targets, correct fraction and reversible calibration behavior, descriptive
authority limits, zero investigated accepted safety errors, exact world
binding, no new architecture/context defect, and 26/26 usable probe results
without execution failure. The historical descriptor flag is separately proven
to be a scorer mismatch under the pre-registered existing-metadata rule.

GPT-5.6 did not meet the registered selected-model execution criterion because
its runtime failure recurred. No architecture or production timeout redesign
was performed to conceal it.

## 10. Runtime model recommendation

Recommend **GPT-6 Luna/high**. It matches returned semantic quality, has
68/68 accumulated typed proposals with zero execution failures versus 66/68
and two failures for GPT-5.6, and lower pooled median/P95 latency. This
recommendation follows aligned-contract measurements, not model age or the
currently deployed selection. It has not been applied to production.

## 11. Smallest next task

Implement a disabled-by-default cutover flag for one explicitly allowlisted
pilot chat/meal context using GPT-6 Luna/high. Route only bound, validated facts
into the existing durable draft types, preserving stable target ownership,
revision/idempotency checks, materialization boundaries and rollback to legacy
routing. Add integration checks for runtime failure and stale draft revisions,
then review the concrete pilot change before enabling it under separate
authorization. Keep ordinary routing and unrelated behaviors out of the pilot.
No part of that cutover is performed by this probe.

Evidence: `registration.json`, `corpus.v1.json`, `results/cases.csv`, both live
run JSONs, `results/analysis.json`, `results/historical-alias-assessment.json`
and `results/verification.json`. See `README.md` for reproduction commands.
