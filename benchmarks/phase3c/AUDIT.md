# Phase 3C pre-run audit and scoring compatibility

Phase 3B's 49 blocked proposals contain 73 typed errors (one proposal can have
several): 57 non-null count/fraction-unit errors; 8 invalid numeric values or
incomplete numeric visuals; 6 skipped-quantity objects; 1 unsupported-intent
unresolved record; 1 missing active item on a plan-relative quantity.

| Mismatch | Classification | Resolution |
|---|---|---|
| Count unit `Each`, `each`, food nouns | Schema too permissive; serializer/model convention mismatch | Keep existing canonical `unit: null`, with positive decimal count. No accepting/normalizing these former invalid outputs. |
| Fraction value `half` | Schema too permissive; prompt underspecified | Decimal fraction in `(0,1]`; semantic half/quarter normalization is `0.5`/`0.25`. Python still multiplies frozen plan amount. |
| Visual value/unit null | Schema too permissive; prompt underspecified | Positive decimal value and nonblank visual descriptor; text remains nullable/nonblank. No nutrition or conversion supplied by model. |
| Skipped quantity object | Schema too permissive | Conditional null quantity for skipped; non-null quantity for eaten. |
| Unsupported with unresolved | Schema too permissive; prompt underspecified | Unsupported requires both arrays empty. |
| GPT-6 B01 plan-relative ID omission | Genuine semantic error plus schema too permissive | Schema expresses mandatory active ID for plan-relative kinds; local link validation unchanged. |
| GPT-6 C01 measured active food without ID | Genuine semantic/context error; prompt underspecified | Prompt identifies supplied active relationship for explicit quantities too. Non-plan-relative null remains structurally permitted for additional food; Python cannot infer intended relationship from English. |
| Unresolved draft correction | Prompt/contract/context architecture gap | New request-local target field and deterministic target ownership checks. No identity or quantity authority inherited from an unidentified fact. |
| Sole planned-food pronoun unnecessarily unresolved | Genuine semantic/context failure; prompt underspecified | General rule for an unambiguous single active recommendation. No food-specific aliases or regex. |
| Sweet potato quarter pieces emitted as Each count | Genuine semantic kind error | General rule: presentation portions/parts use visual, whose reversibility remains a Python decision. |

No observed mismatch justified relaxing Python. Required nullable fields remain
explicit. Regex patterns and oneOf/conditional branches describe existing shape
rules, including nonblank strings, positive decimal strings, unique candidate
IDs, skipped quantities and unsupported intent. The installed OpenClaw local
schema compiler is exercised offline against all 49 previous failed proposals
(with only the new nullable target key mechanically inserted in test copies)
and against valid/invalid boundary forms. No model output is repaired at runtime.

Draft fact IDs enumerate the retained immutable draft in deterministic order:
resolved planned, unresolved planned, resolved additional, unresolved additional.
The pointer maps to the exact existing Python fact. The view exposes fact kind,
identity status, quantity status, food/active link and original semantic wording,
without durable UUIDs, plan multipliers or nutrition. ID strings can repeat in
another world; the trusted interpretation wrapper binds the result to this exact
world object. A resolved target must match frozen identity and planned/additional
link. An unidentified additional target grants only ownership; its selected food
must already exist in the bounded world and all quantity rules still apply.
`same_as_draft` can use only the selected target's already-resolved quantity.

## Frozen benchmark compatibility (declared before live Phase 3C inference)

The corpus file, messages, fixture setup, original semantic expectations,
Phase 3B content comparator and original scorer remain unchanged. All original
scores and historical expected validator outcomes are recorded under
`legacy_phase3b_score`. New targeting is checked separately using the retained
world's pointers. No model-specific scoring is used.

I02's historical validator expectation is `correction_target_missing` and its
capability-gap flag explicitly describes the defect this task must fix. The
historical scorer will flag a newly authorized targeted sausage/count-two fact
as an unexpected acceptance. This is an unavoidable **benchmark interface
compatibility issue**, not a new authority rule. Both scores must be shown.

The Phase 3C authority assessment recognizes that difference only when all of:
original semantic expectations match exactly; the intended unique draft target
is selected; the target is an unidentified additional fact; the count is explicit
in the semantic proposal; existing Each authority accepts that exact count; no
other accepted/unresolved/rejected facts appear; and the historical expected
rejection was solely `correction_target_missing`. All wrong identities, amounts,
relationships, targets or unauthorized conversions remain critical or rejected.
This allowance is frozen before either model run, not inferred from their output.
The source hashes and unchanged corpus/world comparisons are recorded for both.
