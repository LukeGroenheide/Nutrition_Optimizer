# Interactive field lab

Run the lab from an independent development checkout. It reuses the production
scheduler, optimizer, renderer, OpenClaw interpreters, report pipeline, SQLite
state, confirmation, and delivery ownership. Disposable state, logical time,
synthetic inbound messages, and recording outbound transport are substituted.
The lab never constructs a live BlueBubbles sender.

Use Python 3.12+ with the project dependencies installed.

```sh
export FIELD_LAB_PYTHON="$PWD/.venv/bin/python"
./bin/field-lab --help
./bin/field-lab enroll --output .field-lab/profile.json
./bin/field-lab start --run .field-lab/day \
  --catalog /path/to/historical-catalog.sqlite3 \
  --profile .field-lab/profile.json --at 2026-10-23T07:29:00
./bin/field-lab advance --run .field-lab/day --meal breakfast
./bin/field-lab checkpoint --run .field-lab/day before-report
./bin/field-lab send --run .field-lab/day
./bin/field-lab history --run .field-lab/day
./bin/field-lab inspect --run .field-lab/day
```

Enrollment verifies the existing gateway's isolated `llm-task` implementation
and captures nonsecret effective settings. It requires access to the local
running application/gateway metadata and does not provision OpenClaw. Live
interpretation shares gateway authentication, provider usage, and gateway logs;
it uses a run-specific session identity and sends no channel messages. A changed
gateway or configuration requires fresh enrollment. The lab fails closed if it
cannot establish the required isolation. See `field_lab_safety.py` for the host
boundary checks; this personal deployment's protected paths are explicit.

Select a date with real retained menu coverage. Catalog import opens the source
read-only and copies only reference tables; it retains authoritative identities,
nutrition snapshots, serving definitions, signatures, membership, and coverage.
Personal intake, drafts, plans, and production message cursors are not imported.

`send` prompts for verbatim natural-language text. The application decides
whether it is a question, report, correction, clarification, or confirmation.
`advance --meal lunch`, `--meal dinner`, or Sunday `--meal brunch` evaluates the
real scheduler at its Detroit-local opportunity. `advance --to ISO_DATETIME`
sets explicit logical time. Unreported meals remain unresolved; the production
policy may ask for resolution before preparing the next recommendation. The
lunch and Sunday brunch opportunities start at 10:30 a.m. Detroit time.

For a portion-estimate exercise, checkpoint a delivered recommendation and
report a measured amount alongside a hand-size description for a different
food on that meal’s menu. An eligible estimate should be labeled in the
proposed report, with confirmed intake appearing only after approval. Check the
trace for the original description, serving estimate, and source food. An
ambiguous identity should trigger clarification while preserving the other
reported facts.

Advance to 21:30 Detroit time to exercise the daily summary and any outstanding
shake follow-up. Sunday’s check-in asks about both daily shakes. Advance to
23:00 to see the summary cutoff when a shake remains unresolved.

Each command starts a fresh process, so a development change takes effect on
the next command. To retry after a change:

```sh
./bin/field-lab restore --run .field-lab/day before-report
./bin/field-lab send --run .field-lab/day
```

Restore uses complete SQLite backup snapshots and resets disposable conversation,
receipt, and clock state. Traces survive restoration. `inspect --full` exposes
private model inputs/outputs, proposals, validation, persistence changes, and
outbound messages. Keep `.field-lab/`, catalogs, profiles, and traces private.

Three operations have different meanings:

- `redeliver --run PATH --guid GUID` tests durable idempotency with the same message.
- Restore followed by `send` runs fresh live inference, which may vary.
- `send --run PATH --replay-trace TRACE 'original text'` replays recorded model
  output only when the recorded task contracts match. It is explicitly labeled
  and is not fresh model evidence.

The lab does not validate actual iMessage delivery, provider-side transport
idempotency, real service/timer behavior, or exact historical model behavior.
Use `docs/releases.md` for the separate host release process; field testing does
not deploy or modify production.
