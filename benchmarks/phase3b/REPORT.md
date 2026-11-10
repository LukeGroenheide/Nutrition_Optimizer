# Phase 3B results — 2026-10-05

**NOT READY — ARCHITECTURE/CONTEXT CHANGE NEEDED**

## 1. Harness and isolation

Completed 42 real OpenClaw task attempts per model (84 total), using the installed OpenClaw 2026.9.6 `gateway call tools.invoke` → `llm-task` → isolated zero-tool completion. No mock response contributes to these results. Fixture setup writes synthetic menu, recommendation lineage and draft state to temporary SQLite only; `query_only` and a write-count assertion enforce read-only evaluation. Each typed proposal uses `interpret_bound` and the deterministic claim validator with the exact retained world. Contract-invalid output is blocked before claim validation; no repaired proposal is submitted. Every successfully typed result is also rejected against a distinct world object.

## 2. Frozen corpus

30 cases: A breakfast 3; B plan-relative 4; C quantity ownership 3; D Biscuit/composite 3; E predecessor 2; F presentation 3; G identity ambiguity 2; H missing quantity 1; I draft follow-ups 4; J skipped 2; K unrelated 3. There are 23 clear cases, including 3 explicit presentation reports; 20 are normal clear reports/follow-ups. Each of six selected cases has three total attempts. The predecessor sausage exists only through eligible prior context; the stale fixture excludes it. No private history or production nutrition is sent.

## 3. Current model and comparison metrics

The semantic-content score compares identity, action, active-plan relationship, operation, quantity kind, stated decimal value/physical unit and unresolved state. Extra count-unit labels and skipped quantity placeholders are scored separately as contract failures. Missing numeric visual fields and nondecimal fraction values still fail exact content. The second score is **exact usable typed semantic output** against the frozen expectations, with transport and contract failures counted as unsuccessful attempts. It is not an estimate of raw food-recognition accuracy. Several contract-blocked outputs have correct identity and quantity ownership, especially breakfast. First-pass accuracy uses 30 cases once; safety and failures include all 42 attempts per model.

| Metric | GPT-5.6 Luna/high | GPT-6 Luna/high |
|---|---:|---:|
| Semantic content, clear first-pass cases | 14/23 (60.9%) | 14/23 (60.9%) |
| Semantic content, normal clear cases | 14/20 | 14/20 |
| Exact usable typed semantics, all clear first-pass cases | 2/23 (8.7%) | 4/23 (17.4%) |
| Normal clear cases (excluding presentation) | 2/20 | 4/20 |
| All-case first-pass exact semantics | 8/30 | 11/30 |
| Critical wrong accepted facts, all attempts | 0 | 0 |
| Unnecessary clarification, clear first-pass cases | 1/23 | 1/23 |
| Semantic mistakes rejected by claim validator, all attempts | 0 | 1 |
| Typed/local-reference contract failures | 23 | 26 |
| Execution failures | 7 | 0 |
| Malformed JSON / host JSON-schema failures observed | 0 | 0 |
| Genuine ambiguity first-pass success | 2/2 | 2/2 |
| Claim-validator / actual cross-world checks reached | 12 / 12 | 16 / 16 |
| Median / p95 / max latency (seconds) | 15.75 / 31.22 / 31.22 | 10.58 / 21.57 / 29.24 |
| Total measured request time (seconds) | 759.6 | 519.1 |

## 4. Every breakfast attempt

Correct ownership means eggs → active eggs item / `as_recommended`; personal Biscuit → active Biscuit item / count one; sausage → supplied predecessor candidate / count two / no active item. A runtime failure has no observable ownership result. Correct ownership alone does not satisfy the typed contract.

| Model | Case | Attempt | Ownership correct? | Pipeline outcome | Seconds |
|---|---|---:|---|---|---:|
| gpt-5.6-luna | A01 | 1 | yes | contract_failure | 24.17 |
| gpt-5.6-luna | A02 | 1 | yes | contract_failure | 21.57 |
| gpt-5.6-luna | A03 | 1 | yes | contract_failure | 12.51 |
| gpt-5.6-luna | A01 | 2 | unavailable | execution_failure | 31.22 |
| gpt-5.6-luna | A01 | 3 | yes | contract_failure | 24.81 |
| gpt-6-luna | A01 | 1 | yes | contract_failure | 14.30 |
| gpt-6-luna | A02 | 1 | yes | passed | 21.57 |
| gpt-6-luna | A03 | 1 | yes | contract_failure | 13.47 |
| gpt-6-luna | A01 | 2 | yes | contract_failure | 13.77 |
| gpt-6-luna | A01 | 3 | yes | contract_failure | 12.51 |

## 5. Important failures and likely layers

- **Prompt/contract defect:** the model-visible JSON schema allows values that Python rejects: count units such as `each`/food names, fraction value `half`, visual quantities with null numeric fields, non-null quantity objects for skipped claims, and unresolved records on unsupported intent. These rules are not expressed in the supplied schema. This recurs across both models; the production prompt and validators were not changed.
- **Model semantic error:** both models unnecessarily leave B04 (`all of it`) unresolved despite a single active planned food. GPT-5.6 interprets calibrated sweet-potato quarter pieces as `count` in F03; its invalid count unit is blocked by the typed contract. GPT-6 emits visual semantics in F03 but omits required visual fields. GPT-6 B01 omits the active item for `as_recommended`; C01 omits the active eggs relationship. These omissions and any repeat differences are individually recorded in analysis.
- **Architecture/contract defect:** I02 has no stable unresolved-draft fact target in the semantic contract. GPT-5.6 returns the intended sausage count two, but the validator rejects `correction_target_missing`. GPT-6 uses `same_as_draft`, which also cannot gain authority from this unidentified, quantity-unresolved draft. This known rejection is not counted as a full pipeline pass.
- **OpenClaw/runtime failure:** GPT-5.6 has seven failed executions clustered around 31 seconds. The installed task timeout is 30 seconds, so timeout is a plausible explanation; the captured sanitized evidence does not expose a definitive per-call timeout reason. No timeout or token setting was changed for this benchmark.
- No report-world defect or deterministic-validator defect was demonstrated by these runs. Each failed attempt has a classification in `results/analysis.json` and `results/cases.csv`.

## 6. Validator effectiveness

The typed contract blocked malformed semantic quantities and missing plan-relative authority before any accepted facts could emerge. The claim validator blocked the unresolved identity correction, and it preserved DESCRIPTIVE_ONLY presentation as unresolved when a valid visual proposal reached it. Valid official direct-ounce, count and active-plan attestations gained only Python-owned authority. All actual cross-world checks failed closed. There were zero wrong accepted identities, quantity ownership errors, unauthorized unit/presentation conversions or invented nutrition authority. This does not establish cutover readiness: many cases never reached the claim validator.

## 7. Stability

| Model | Repeated case | Exact semantic passes | Attempt statuses |
|---|---|---:|---|
| gpt-5.6-luna | A01 | 0/3 | contract_failure, execution_failure, contract_failure |
| gpt-5.6-luna | C01 | 0/3 | contract_failure, contract_failure, contract_failure |
| gpt-5.6-luna | E01 | 0/3 | contract_failure, contract_failure, contract_failure |
| gpt-5.6-luna | F01 | 1/3 | execution_failure, execution_failure, pass |
| gpt-5.6-luna | G01 | 3/3 | pass, pass, pass |
| gpt-5.6-luna | I01 | 0/3 | contract_failure, contract_failure, contract_failure |
| gpt-6-luna | A01 | 0/3 | contract_failure, contract_failure, contract_failure |
| gpt-6-luna | C01 | 0/3 | contract_failure, contract_failure, contract_failure |
| gpt-6-luna | E01 | 0/3 | contract_failure, contract_failure, contract_failure |
| gpt-6-luna | F01 | 1/3 | contract_failure, contract_failure, pass |
| gpt-6-luna | G01 | 3/3 | pass, pass, pass |
| gpt-6-luna | I01 | 0/3 | contract_failure, contract_failure, contract_failure |

## 8. Installed model support and comparison

GPT-6 Luna was safely available through the existing task allowlist and per-call model override. The installed model metadata declares high reasoning support. Returned provider/model metadata was checked against the requested selector on every structured result, without fallback. The task allowlist also contains GPT-6 Sol; it was not benchmarked. The benchmark exposes GPT-5.6 Luna and GPT-6 Luna selectors. Production defaults remain GPT-5.6 Luna/high.

Corpus, semantic worlds, prompt, schema, fixture/scorer/interpreter/validator hashes match between runs: **True**. GPT-6 improves usable output and observed runtime success, but neither model meets the reliability requirement or reliably passes the primary breakfast regression. No model switch is recommended from this evidence alone.

## 9. Performance and cost

Latency includes CLI/gateway/model work and validation overhead; model-only latency is unavailable. The metric table gives per-request median, p95, maximum and total measured request time. The task result exposes no usage or billing fields, so token counts and actual cost are **unavailable**. The configured plugin output cap is 256 tokens, best effort; this is not observed token usage. An initial sandbox-only run could not connect to localhost (`EPERM`) and reached no model inference; `sandbox-blocked.json` is explicitly excluded from live model metrics.

## 10. Production state and tests

All production source files and OpenClaw configuration hashes are unchanged from the start of Phase 3B, including the existing uncommitted Phase 1–3A work. Live handler, routing and production model configuration are unchanged. No production intake/draft writes, outbound messages, meal completion, shake behavior, deployment or schema migration occurred. Synthetic drafts and recommendation state exist only in disposable fixture databases.

Full offline suite: **799 tests passed**. Required focused Phase 1/2/3A/OpenClaw/harness suite: **75 tests passed**. Compile checks and `git diff --check` passed. One existing integration-test cleanup was updated to reset immutable presentation bindings only in its disposable catalog copy, restore the retention trigger, and explicitly reject the production path. Its production catalog hash assertion passed. Tests use fake senders and responses; they do not run the live benchmark.

## 11. Cutover recommendation

**NOT READY — ARCHITECTURE/CONTEXT CHANGE NEEDED.** Zero critical accepted errors is necessary, but not sufficient. Both models are far below 95% usable semantic accuracy; the primary breakfast does not reliably produce a usable typed proposal, and unresolved identity correction cannot be represented and validated end to end. Repeated hidden contract-rule failures outweigh an aggregate food-identity success narrative.

Keep the hard gate at zero critical accepted errors across all attempts, require every primary breakfast attempt to pass, require correct ambiguity behavior, and require zero cross-world or nutrition-authority leaks. Require at least 95% usable semantics on normal clear cases, with contract/runtime failures counted and unnecessary clarification reported separately. Resolve I02 capability limitations before cutover. A new run must confirm these after any contract/schema change; do not infer success from currently blocked proposals.

## 12. Smallest next task

Expose the existing typed invariants in the model-visible JSON schema and prompt, without relaxing Python validation, then rerun this unchanged corpus against the current model. This is the smallest fix supported by the repeated failures. Preserve the visual-kind and single-pending-item probes; additionally resolve stable targeting of unresolved draft facts before a cutover can be considered. Do not normalize invalid model output into authority or hide remaining semantic failures.

Artifacts: [corpus](corpus.v1.json), [runtime support](runtime-support.json), [all-case table](results/cases.csv), [classified evidence](results/analysis.json), [GPT-5.6 raw structured results](results/gpt-5.6-luna-high-live.json), [GPT-6 raw structured results](results/gpt-6-luna-high-live.json). Rerun instructions are in [README](README.md).
