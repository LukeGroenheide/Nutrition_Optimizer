# Nutrition_Optimizer

Nutrition_Optimizer is a personal dining recommendation and meal-reporting system built around Hope College dining data. It turns published menus and nutrition facts into meal suggestions, accepts conversational reports of what was eaten, and keeps a durable daily intake record. Language models help interpret wording; deterministic Python validates food, quantities, and all nutrition arithmetic.

## What it does

- Refreshes a local SQLite cache of Hope Dining menus and official FDMealPlanner nutrition facts.
- Schedules recommendations against published menus. Lunch and Sunday brunch are scheduled for 10:30 a.m. Detroit time.
- Sends recommendations and receives conversational meal reports through an optional BlueBubbles messaging integration.
- Shows visual portion cues and explains which foods contribute the most toward the meal’s nutrition targets.
- Accepts meal reports in counts, supported household units, fractions of a recommendation, or familiar hand-size descriptions. A report can combine recommended foods with other foods from that meal’s menu.
- Answers recommendation questions without treating them as consumption reports, and uses the optimizer for requested meal changes.
- Sends a daily summary of confirmed intake against goals, rounding displayed amounts to one decimal place. Food fiber is shown separately.
- Provides a disposable terminal field lab using the production pipeline, real OpenClaw interpretation, simulated time, checkpoints, and recorded message transport.
- Applies a narrow personal food policy to recommendation candidates, including explicit exclusions and a separately marked derived estimate.
- Records fixed shakes from an unambiguous “done” reply to a delivered reminder. On Sundays, an evening check-in covers both shakes together.

## Why I built it

I wanted a practical way to make consistent eating easier around a changing campus menu. The project also explores how meal timing and nutrition planning can reduce decision friction and support day-to-day energy and focus.

## Architecture

```mermaid
flowchart TD
    A[Hope Dining / FDMealPlanner] --> B[Menu refresh and validation]
    B --> C[SQLite menu and nutrition catalog]
    C --> D[Deterministic recommendation engine]
    D --> E[Scheduled recommendation]
    E --> F[BlueBubbles messaging]
    F --> G[OpenClaw semantic interpretation]
    G --> H[Python validation and meal-report orchestration]
    H --> I[SQLite plans, reports, and intake]
    I --> D
```

The local catalog is the source for menu eligibility and official nutrition snapshots. The optimizer computes a meal from configured targets and confirmed food intake, then persists the plan before delivery.

For an incoming report, Nutrition_Optimizer supplies OpenClaw with meal context and a response schema. OpenClaw interprets the wording and can propose a rough, food-specific serving estimate. Python validates the food and portion evidence, calculates nutrition from the source serving, and freezes the proposed meal report for confirmation. The approval binds to the exact proposal shown and commits it once.

## Key engineering decisions

- **Fail-closed interpretation:** unsupported or ambiguous meal reports trigger clarification instead of silently creating intake.
- **Portion provenance.** A report can compare a fist or palm against a matching cue shown in the recommendation. For an identified off-plan menu food with a supported weight or cup serving, the bot can propose a food-specific estimate. It labels the estimate before confirmation and retains the original wording.
- **Source-aware personal estimates:** an approved per-item estimate can be stored as a separate, parent-linked snapshot without changing the official menu record.
- **Independent meal contexts:** plans and report drafts are scoped to a specific date, meal, and chat so one meal's report cannot accidentally modify another.
- **Separate shake accounting:** confirmed shakes count toward actual daily nutrition totals, but are excluded from meal recommendation calculations so drinking a shake does not shrink later meals and skipping one does not enlarge them.
- **Durable delivery and reporting:** persisted plans, dispatch records, source message IDs, and report applications help prevent duplicate intake and preserve report state across retries.

## Example workflow

1. The lunch timer recommends a meal from the current menu. Each item can show a visual portion cue and a short explanation of its priority.
2. The user replies, “I ate half the recommended rice, two rolls, and a palm-sized amount of roasted vegetables. That was everything.”
3. The bot resolves the referenced foods and preserves the quantities it can verify. If it can reasonably estimate the vegetables from the description and the published serving, it shows the amount as a visual estimate. If it needs clarification, it keeps the other details in the draft.
4. The user confirms the proposed meal. Later recommendations use the confirmed meal intake, and daily totals include confirmed shakes.

This example is synthetic; no personal messages or contacts are included in the repository.

## Tech stack

Python 3.12+, SQLite, systemd timers for the personal deployment, FDMealPlanner as the primary menu source, OpenClaw for semantic interpretation, and BlueBubbles for messaging. The older DiningBucket ingestion code remains available as a secondary data path; it is not the primary production menu source.

## Local development

A fresh clone can run the core tests and initialize an empty database without BlueBubbles, OpenClaw, or a personal server. Run these commands from the repository root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -c 'from nutrition_optimizer.fdmealplanner.catalog import OfficialNutritionCatalog; OfficialNutritionCatalog().close()'
.venv/bin/python -m unittest discover -s tests
```

The database command creates `data/state/nutrition.sqlite3` and applies the current schema (v24); it does not download menus. The database and downloaded menus are local runtime data ignored by Git. To inspect the public menu refresh command without writing state, run `.venv/bin/python -m nutrition_optimizer.fdmealplanner.menu_cache --help`. A real refresh uses `refresh-menu-cache` and makes requests to FDMealPlanner; it requires the upstream service to be available.

The tests use local fixtures and mocks rather than a live dining or messaging service. Coverage includes migrations, recommendation logic, meal and report lifecycle, semantic authority boundaries, portion presentation, shake intake, and persistence. Some optional integration checks require a populated local Phelps catalog or the local OpenClaw schema compiler; these skip when their prerequisites are unavailable. The catalog check never modifies the original database.

See [the field-lab guide](docs/field-lab.md) for interactive testing without external message delivery. Historical synthetic model benchmark artifacts are included separately under `benchmarks/`; their recorded model choices and source hashes describe those experiments, not the current runtime. The semantic defaults are `openai/gpt-6-luna` with `high` reasoning.

## Optional messaging deployment

The local core needs no environment file. For the BlueBubbles/OpenClaw integration, copy `.env.example` to a private `.env`, replace the example values, and load it into the service environment. The example file is documentation; Python does not automatically read it. The integration requires a reachable BlueBubbles server, the selected chat or sender filter, a local OpenClaw CLI and configured gateway, and explicit daily targets. The OpenClaw executable path can be supplied through `NUTRITION_OPTIMIZER_OPENCLAW_PATH`; its source default reflects the original personal host. An unused optional OpenAI API interpreter also exists, but the current messaging receiver uses OpenClaw.

The files in `systemd/` reflect the original personal host paths and service account. Adjust paths, account, environment-file location, and any network tunnel dependencies for your host before installing them. They are not needed to develop or test the project. Do not commit a populated `.env`, runtime database, conversation log, or service credential.

## Project status

I run Nutrition_Optimizer for my own meals. This repository demonstrates how the menu, optimizer, conversational reports, and delivery safeguards work together. Campus data and the default schedule reflect my Hope College setup.

The public history contains curated source snapshots. Private development history, personal field-test conversations, saved runs, runtime databases, credentials, and deployment receipts are not published. Production release verification remains attached to its original local source and database history; publishing a snapshot does not deploy it.
