# Phase 3C results

**NOT READY — MORE EVIDENCE NEEDED.** Contract alignment and stable draft
targeting succeeded. The remaining evidence questions are a current-model
execution failure and a frozen visual-descriptor oracle mismatch. No cutover or
production model recommendation is made in this phase.

## 1. Contract defects fixed

The original 49 blocked proposals contain 73 typed errors. Every individual
error, original location, observed structure and classification is recorded in
`results/contract-audit.json`; the pre-run design is in `AUDIT.md`.

| Original defect | Errors | Classification and change |
|---|---:|---|
| Non-null count/fraction units | 57 | Permissive schema/convention mismatch. Existing canonical unit remains null. |
| Free-form fractions `half` / `1/2` | 3 | Permissive schema/underspecified prompt. Positive decimal fraction at most one; half is `0.5`. |
| Incomplete visual quantities | 5 | Permissive schema/underspecified prompt. Positive numeric string and nonblank descriptor required. |
| Quantity object on skipped action | 6 | Permissive schema. Conditional null quantity. |
| Unsupported intent with unresolved record | 1 | Permissive schema/underspecified prompt. Both arrays empty. |
| Plan-relative active-item omission | 1 | Semantic error plus permissive schema. Active ID mandatory for plan-relative quantities. |

The measured active-food omission in GPT-6 C01 was also investigated. The prompt
now explains the supplied active link for explicit counts/measures/skips, and
preserves null for predecessor-only/current-menu additional food or a targeted
additional draft fact. No authority-preserving reason to loosen Python was found.
The pronoun and visual-piece rules are general context/quantity-kind rules.

## 2. Draft targeting design

`ReportDraftFact` enumerates the retained immutable draft as `draft_fact_1`,
`draft_fact_2`, etc., in resolved planned, unresolved planned, resolved additional,
unresolved additional order. Each pointer maps to exactly one existing Python
fact. The semantic view exposes planned/additional kind, identity/quantity
status, supplied food/plan IDs and existing wording, without durable UUIDs.

Claims carry required nullable `target_draft_fact_id`. Corrections and bare
follow-up answers select an appropriate supplied fact. Python verifies world
membership, resolved identity and planned/additional link equality. An
unidentified additional target grants ownership only; identity must still come
from a supplied candidate and every amount uses existing authority rules.
`same_as_draft` uses only that target's already resolved quantity. The pure
adapter preserves the target pointer and an existing additional fact's UUID
without applying or writing it. There is no English rescanning.

## 3. Final semantic schema

Quantity branches express the Python shape rules directly. Count/fraction unit
is null; numeric values are positive decimal strings; fractions cannot exceed
one; visual/measure have a nonblank unit. Non-numeric kinds have null value/unit.
Visual text is nullable diagnostic wording. Eaten claims require quantity;
skipped claims require null. Plan-relative claims require an active item ID.
IDs are patterned, unresolved candidate IDs are unique, unsupported arrays are
empty, and every claim includes nullable `target_draft_fact_id`.

The prompt explains these forms with small semantic normalization examples,
supplied relationships and target ownership. It requests no nutrition, plan
arithmetic or authoritative conversion. No runtime output repair was added.

## 4. Validator impact

**No authority weakening.** Candidate/source/snapshot checks, exact world
binding, active plan equality, predecessor restrictions, frozen plan arithmetic,
Each count authority, supported direct ounce measures, reversible presentations,
Biscuit materialization and software invariant errors remain in place.
External corrections now require explicit supplied targets instead of implicit
food matching. All 83 typed live results also blocked rebinding to a distinct
world object with identical local ID strings.

## 5. Offline tests

Full unittest discovery passed **811 tests in 35.415 seconds**, including
12 new Phase 3C tests and existing world, contract, validator and OpenClaw tests.
The actual installed local schema compiler rejects all 49 original invalid
proposals, with only the new nullable target key inserted for shape comparison.
Boundary schema/parser parity, fraction arithmetic, descriptive and calibrated
visuals, skip nulls, wrong/unknown/cross-world targets, unresolved identity,
adapter ownership and a multi-fact bare sausage answer are covered.
Compile checks and `git diff --check` passed. Offline tests call no live model.

## 6. Frozen benchmark rerun

The unchanged 30 cases plus two additional attempts for six selected cases
yield **42 attempts per model**, high thinking. The current model ran first.
Corpus distribution remains A3 B4 C3 D3 E2 F3 G2 H1 I4 J2 K3. There are 23 clear
cases, including three visual cases, and 20 normal clear cases.

Corpus file SHA-256:
`7abe0be8bd7e9e2e07745bb8f20a3c8b3cf2b5d77537a7c0b103958d32d0e7e0`.
Both models used identical prompt/schema/source/world hashes. Worlds differ
from Phase 3B only by the declared draft identity serialization additions.
Messages, expectations, fixtures, content comparator and original scorer remain
unchanged. Results, 84-row CSV and offline analysis are under `results/`.

| Metric | GPT-5.6 Luna/high | GPT-6 Luna/high |
|---|---:|---:|
| Frozen clear semantic-content score | 22/23 (95.7%) | 22/23 (95.7%) |
| Normal clear content score | 19/20 (95.0%) | 20/20 (100%) |
| Structurally usable typed proposals, all attempts | 41/42 | 42/42 |
| Exact usable clear proposals, including correct target | 22/23 | 22/23 |
| Current frozen scoring critical flags | 0 | **1** |
| Investigated wrong accepted facts | 0 | 0 |
| Unnecessary clarifications | 0/23 | 0/23 |
| Validator-rejected model errors | 0 | 0 |
| Typed-contract / malformed-output failures | 0 / 0 | 0 / 0 |
| Execution failures | 1 | 0 |
| Passed attempts under predeclared target compatibility | 41/42 | 41/42 |

GPT-5.6 content was correct on 22/22 observable clear outputs; the unavailable
execution counts against end-to-end accuracy. GPT-6's strict content/critical
flag is the existing visual-alias issue below; its scores are **not corrected**.

I02's frozen historical oracle requires `correction_target_missing`, the exact
gap this task fixes. Both intended targeted count-two results now validate.
The original scorer's rejection expectation and critical flag remain recorded
under `legacy_phase3b_score`. The narrow compatibility assessment was declared
in `AUDIT.md` before either run and is tested against wrong food/count/target
mutations. Each model has one historical oracle difference. This is distinct
from GPT-6 F03's unmodified failure/critical flag.

## 7. Breakfast regression

Every live breakfast attempt passed the typed contract and deterministic
validation with correct ownership: active eggs + `as_recommended`, active
personal Biscuit + count one, eligible predecessor sausage + count two with no
active plan item. No unresolved state.

| Attempt | GPT-5.6 result / seconds | GPT-6 result / seconds |
|---|---:|---:|
| A01 primary, 1 | Pass / 14.764 | Pass / 9.081 |
| A02 reordered variant, 1 | Pass / 13.021 | Pass / 9.641 |
| A03 punctuation variant, 1 | Pass / 16.041 | Pass / 10.974 |
| A01 primary, 2 | Pass / 13.499 | Pass / 9.272 |
| A01 primary, 3 | Pass / 14.512 | Pass / 9.713 |

## 8. Draft corrections and stability

Both models passed I01 `Actually make that 1 biscuit`, I02 `I meant sausage`,
I03 `2`, and I04 `No, I didn't eat the rolls`, using `draft_fact_1` for the
intended retained fact. I02 carries explicit semantic count two from existing
draft wording and still uses normal Each authority. The bare answer resolves
the missing-quantity Biscuit fact. The offline multi-fact sausage test targets
`draft_fact_2` and blocks targeting the Biscuit fact instead.

For each model, A01 breakfast, C01 dense ownership, E01 prior sausage, F01
descriptive visual, G01 genuine ambiguity and I01 correction passed **3/3**.
Each repeat set had one distinct semantic output after ignoring diagnostic
wording and claim order. Correct ambiguity stayed unresolved; descriptive
visuals stayed unauthoritative. There was no observed semantic instability.

## 9. Remaining failures and validator effectiveness

**GPT-5.6 B03: runtime issue.** Execution failed at 6.931 seconds without a
structured result. No timeout marker appeared; the sanitized evidence does not
identify the underlying runtime error. It cannot be classified as a model
fraction mistake. The prior approximately 30-second failure pattern did not
recur in these runs; timeout behavior/configuration was unchanged.

**GPT-6 F03: benchmark issue.** The model returned visual value `2`, unit
`quarter pieces`, correct food ID and active item, and literal quantity text
`2 sweet potato quarter pieces`. The corpus accepts only the longer descriptor
or its singular, so the unchanged scorer marks semantic failure and a critical
flag. `quarter pieces` is already an explicit alias in the unchanged retained
`phelps-baked-sweet-potato-quarter` calibration. Offline inspection confirms
both phrases yield exactly **0.5 official servings** for that supplied food;
`2 Each` as a visual and baseball wording yield no reverse authority. There is
no wrong accepted identity, ownership, amount or unauthorized conversion.
This investigation changes classification only; the failure and flag remain.

The I02 historical target-oracle differences are documented above. No remaining
model-content, context, typed-interface or validator defect was confirmed from
the returned proposals. There were no live model mistakes for deterministic
rejection to catch after alignment. Authority still blocked eight descriptive
visual attempts, kept identity ambiguity/missing quantity/stale predecessor
reports unresolved, and rejected all 83 cross-world probes. Offline adversarial
tests continue exercising unsupported units, wrong identities/targets and
software invariants.

## 10. Model comparison and performance

Phase 3B exact usable clear scores were 2/23 and 4/23; aligned scores are 22/23
for both. Typed failures dropped from 23/26 per model to zero. GPT-6 provided
42/42 typed outputs and no execution failures; current GPT-5.6 provided 41/42.
This comparison uses the aligned contract, not the former mismatched interface.

| Latency, including failures | GPT-5.6 | GPT-6 |
|---|---:|---:|
| Median | 11.019 s | 8.297 s |
| P95 | 17.923 s | 12.933 s |
| Maximum | 21.470 s | 15.003 s |
| Total observed call time | 483.747 s | 354.265 s |

Tokens/cost are unavailable from the task result and are not estimated.
Installed OpenClaw 2026.9.6 supports the existing authorized isolated per-call
overrides used here. Returned models were verified. Production remains
GPT-5.6 Luna/high. GPT-6 Sol was not benchmarked.

## 11. Production state

The live handler, legacy reconciler authority, persistence code and production
OpenClaw configuration match their pre-task hashes. No production intake/draft
writes, messages, shake behavior, meal completion, routing cutover, deployment,
schema migration or model/config change occurred. Only the five isolated
architecture source modules changed. Preexisting catalog/test changes were
preserved. All frozen Phase 3B JSON evidence is unchanged. See
`results/verification.json` for the checks.

## 12. Readiness recommendation

**NOT READY — MORE EVIDENCE NEEDED.** The architecture/context gaps requested
in this phase are fixed, and the inspected facts meet the safety boundary.
However, the unmodified benchmark retains a critical scoring flag, and the
current model still has an unexplained execution failure. Preserve those
findings rather than declare cutover readiness from an adjusted aggregate.

## 13. Recommended next task

Resolve the evidence gate before any cutover: pre-register a general visual
descriptor comparison using already frozen, food-scoped presentation aliases
while retaining these original scores, and run a small isolated fraction/visual
probe with sanitized runtime diagnostics. Do not add aliases, loosen authority,
change the production timeout/model or tune case wording. This can determine
whether the remaining blockers are solely oracle/runtime evidence questions.
