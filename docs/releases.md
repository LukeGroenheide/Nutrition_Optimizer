# Application releases

This documents the host-specific controller in `ops/release.py`. It depends on an independently enrolled host, privileged sandbox acceptance, reviewed service configuration, and separate backup storage. It is not a portable installer. The public repository is a curated source snapshot; private deployment evidence and the original release history remain local. Do not reuse private release SHAs or receipts to authorize a different public commit.

## Supported boundary

One operator, the existing `luke` service account, Python environment, SQLite database, cursor and five systemd units. A release may fast-forward application source and apply an additive migration that preserves every existing row and schema object. Existing schema must be v24 at initial adoption. No dependency installation, environment edits, unit changes, model changes, provider changes, live test messages, cursor resets or intake writes belong to this command.

Dependency/unit/configuration changes, non-additive migrations and unresolved message outcomes require a separate change review. The runtime fingerprint follows virtual-environment interpreter symlinks, so a system Python patch can require a reviewed baseline update before an application release. There is no force flag. The catalog still owns migration logic; this tool invokes it explicitly, in an isolated subprocess, only if schema version changes. Changing application constructor behavior is outside this release-only change.

## Ordinary deployment

After one-time adoption, make the reviewed commit available in the production repository using the usual source transfer. Then:

```bash
sudo /usr/local/sbin/nutrition-release deploy FULL_40_CHARACTER_COMMIT_SHA
```

The command tests the immutable staged source before stopping anything. It uses one confirmation, `DEPLOY`, covering backup, installation, applicable migration and activation. Before confirming, hold new user input, freeze administrative application commands/configuration edits, and establish that current webhook/poller handlers, model subprocesses and transport requests finished naturally. **A quiet cursor or stopped PID alone does not establish drain.** Ordinary replies lack a durable send ledger and the webhook has no maintenance endpoint; this is the remaining necessary human boundary. A provider-side hold must preserve history, and history queries must remain available. Do not clear queues to pass a check.

The command then:

1. Stops activation timers, waits up to 180 seconds for oneshots, checks delivery state and provider history, stops the drained webhook, and verifies empty units/cgroups and absence of unmanaged application commands.
2. Makes a consistent SQLite online backup, captures cursor/config/site references and a Git bundle, verifies integrity/FKs and logical equality, and verifies a second copy on independent mounted storage. It copies the backup again and rehearses migration and historical readers.
3. Installs the exact commit with `git merge --ff-only`, runs the applicable migration in a network-isolated subprocess as `luke`, and compares the resulting database with the rehearsal. No broad behavior suite runs during the outage.
4. Rechecks environment, runtime, units, source, cursor and queues. Records external exposure durably **before** starting the menu timer, then starts the webhook, checks its PID/restart stability, then starts the scheduler timer.
5. Reports unit health, per-meal coverage, due schedule and refresh outcome. Missing upstream meals remain visible; the application's normal per-meal suppression stays in force. No synthetic messages are sent.

A normal exit is success. A nonzero exit requires `status`; do not infer rollback. A receipt with `phase=complete` can include upstream coverage warnings. A newly failed refresh is classified as partial success only with a **new complete** persisted publication, no failed scopes, and unpublished scopes. A previously failed refresh that did not run during activation is reported explicitly as preexisting. The original refresh CLI/exit codes are unchanged.

Optional preflight (no application state or service mutations):

```bash
sudo /usr/local/sbin/nutrition-release preflight FULL_40_CHARACTER_COMMIT_SHA
sudo /usr/local/sbin/nutrition-release status
```

Preflight stages source and records tests under the private release directory. It reads the database and queries provider history, so it is not an offline command. Tests are reused only for the exact source and enrolled configuration/runtime identity; staged content is verified again each time. A completed deployment repeated with the same SHA performs health checks without restarting services or rerunning migrations. A failed/incomplete attempt cannot be retried by silently skipping a phase.

## Inspecting failures

`/var/lib/nutrition-optimizer-release/simplified/current.json` points to the latest attempt. Each timestamped attempt retains its own `receipt.json`, backup manifest, backups and any abandoned database. Files are root private; candidate archives are readable by the service user. `check-*.log` contains private, credential-free sandbox output, including test failures. The receipt records the last operation's intent before mutation; a process kill can therefore leave `installing` even if the operation finished.

| Condition | Meaning and action |
|---|---|
| Preflight failure, no new receipt | Production untouched. Correct candidate/configuration/test/backup-storage issue, then retry. |
| `quiescing`, no verified backup | Timers/webhook may be stopped; source/database were not installed. Inspect in-flight or uncertain work. `recover` verifies unchanged source and safe queues, closes the attempt without restoring anything, and leaves services stopped. |
| `backed_up`, `installing`, `installed`, `exposed=false` | Interrupted deployment. `recover` restores the verified compatible database/source pair and preserves the abandoned files. The current database must exactly match the backup or the durably recorded rehearsal result, including all tables, rows, schema objects and schema version. It refuses changed cursor, unexpected changes, ambiguous partial migrations, configuration drift or corrupt backup. |
| `restoring` | Restore interrupted. Reissue `recover` after inspection; the logical SQLite restore is repeatable. A dirty/interrupted Git index needs manual inspection first. |
| `activating` or any `exposed=true` | A message or other external effect may have occurred. `recover` refuses restoration. Stop, preserve evidence and reconcile; use forward repair. |
| `containment=incomplete` | At least one stop/drain check failed. Inspect actual units and remaining processes. Never kill a sending oneshot just to clear the release. |
| `complete` with coverage warning | Application installed/running; listed upstream meals are missing. Check the affected meal when due. No release rollback or forced refresh is implied. |

Before exposure, typical recovery is two diagnostic/action commands:

```bash
sudo /usr/local/sbin/nutrition-release status
sudo /usr/local/sbin/nutrition-release recover
```

Recovery leaves services stopped. The controller can deploy a new candidate from a verified, unexposed stopped recovery if the checkout still matches the recorded base and all application units and processes are quiescent. The normal acceptance, delivery guards, backup, rehearsal, and `DEPLOY` prompt still apply.

To resume the restored runtime, verify the original source, database integrity, unchanged cursor, empty provider queue, and natural drain. Then start the units in this order.

```bash
sudo systemctl start nutrition-menu-refresh.timer
sudo systemctl start nutrition-webhook.service
sudo systemctl start nutrition-recommendation-scheduler.timer
```

Then check actual health before ending the input hold. A new deployment attempt can follow; successful cached tests are reused. If a crash left an incomplete staged archive, the next invocation uses a fresh temporary staging directory. Do not delete historical attempt directories to unlock an attempt.

The rehearsal result is saved before installation. Rows legitimately seeded into new tables by that migration may be rolled back only when the entire database matches that result. An unrecognized intermediate migration state requires separate inspection; `recover` leaves its database and source intact and services stopped. Older receipts without a rehearsal result permit automatic recovery only when the database still exactly matches the backup. Recovery with a verified backup does not query provider history; the empty-queue check before manual resumption remains an operator requirement.

After exposure:

```bash
sudo /usr/local/sbin/nutrition-release stop
sudo /usr/local/sbin/nutrition-release status
```

Inspect service journals locally, delivery ownership, proposal presentation, provider history and the current cursor. Match uncertain sends to provider evidence. Do not set `sending` to `pending`, resend a proposal, rewind the cursor, or overwrite intake to make a release pass. Do not manually edit the receipt to clear `exposed`. Resolve application/provider uncertainty through a separately reviewed forward repair. If emergency service control is needed because unit/configuration drift prevents ordinary checks, that is a separate operator action.

SQLite backups and restoration use the online backup API, including committed WAL pages. Never restore the main file alone over a database with WAL sidecars. Original abandoned database/WAL/SHM/journal files are retained before restoration. Automatic restoration refuses unexpected business-row changes or corruption; manual disaster recovery can use the independent verified backup after preserving and investigating current files. Provider history, OpenClaw, SSH keys, VM state and the runtime are preserved in place, under their existing disaster-recovery policy; they are not recopied per application release.

