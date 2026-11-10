# Nutrition_Optimizer

Nutrition_Optimizer is a personal dining recommendation and meal-reporting system built around Hope College dining data. It turns published menus and nutrition facts into meal suggestions, accepts conversational reports of what was eaten, and keeps a durable daily intake record. Language models help interpret wording; deterministic Python validates food, quantities, and all nutrition arithmetic.

## What it does

- Refreshes a local SQLite cache of Hope Dining menus and official FDMealPlanner nutrition facts.
- Schedules breakfast, lunch, dinner, or Sunday brunch recommendations when the dining calendar and current menu allow them.
- Sends recommendations and receives conversational meal reports through an optional BlueBubbles messaging integration.
- Shows human-friendly visual portions while retaining exact official-serving quantities for calculation and persistence.
- Supports plan-relative reports such as “I ate everything you recommended,” with clarification for uncertain exceptions and explicit confirmation before intake commits.
- Answers recommendation questions without treating them as consumption reports, and uses the optimizer for requested meal changes.
- Sends an evening summary separating food versus goals, shake extras, and total intake.
- Provides a disposable terminal field lab using the production pipeline, real OpenClaw interpretation, simulated time, checkpoints, and recorded message transport.
- Applies a narrow personal food policy to recommendation candidates, including explicit exclusions and a separately marked derived estimate.
- Tracks confirmed meals and shakes in actual daily nutrient totals.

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

The local catalog is the source for menu eligibility and official nutrition snapshots. The optimizer computes a meal from configured targets and authoritative intake, then persists the plan before delivery.

For an incoming report, Nutrition_Optimizer prepares a bounded task, meal context, and response schema. OpenClaw invokes a configurable semantic model, which returns a structured interpretation; the deterministic boundaries do not depend on a particular model. Deterministic Python validates food identity, menu eligibility, and authoritative quantities before calculating nutrition, freezing a proposal, and committing intake only after valid confirmation. Python owns targets, recommendation logic, and persisted application state. **The LLM interprets; Python decides what is valid and what gets recorded.** This lets users report meals conversationally while keeping nutrition calculations and state changes under explicit, testable rules.

## Key engineering decisions

- **Fail-closed interpretation:** unsupported or ambiguous meal reports trigger clarification instead of silently creating intake.
- **Exact quantity versus presentation:** nutrition calculations use authoritative serving quantities, while visual portion descriptions help users judge portions and remain presentation-only unless they have a validated reversible mapping to those quantities.
- **Source-aware personal estimates:** an approved per-item estimate can be stored as a separate, parent-linked snapshot without changing the official menu record.
- **Independent meal contexts:** plans and report drafts are scoped to a specific date, meal, and chat so one meal's report cannot accidentally modify another.
- **Separate shake accounting:** confirmed shakes count toward actual daily nutrition totals, but are excluded from meal recommendation calculations so drinking a shake does not shrink later meals and skipping one does not enlarge them.
- **Durable delivery and reporting:** persisted plans, dispatch records, source message IDs, and report applications help prevent duplicate intake and preserve report state across retries.

## Example workflow

1. A breakfast timer uses the current menu and configured targets to recommend a meal, such as eggs, oatmeal, and fruit.
2. The user replies, “I ate the eggs and half the oatmeal; I skipped the fruit.”
3. The semantic layer proposes the foods and quantities expressed in that message.
4. Python validates each proposal against the active breakfast plan and official serving definitions, then asks for clarification if anything remains uncertain.
5. The application presents the proposed intake for confirmation. A valid approval commits it once; later recommendations use confirmed meal intake. Unresolved earlier delivered meals must be resolved first. Actual daily totals also include separately confirmed shake intake.

This example is synthetic; no personal messages or contacts are included in the repository.

## Tech stack

Python 3.12+, SQLite, systemd timers for the personal deployment, FDMealPlanner as the primary menu source, OpenClaw for semantic interpretation, and BlueBubbles for messaging. The older DiningBucket ingestion code remains available as a secondary data path; it is not the primary production menu source.

## Local development

A fresh clone can run the core tests and initialize an empty database without BlueBubbles, OpenClaw, or a personal server. From the repository root:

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

Personal production project with ongoing adversarial and user-led field testing. Nutrition_Optimizer is deployed for one personal workflow and demonstrates a working end-to-end system with tested authority boundaries.

The public history contains curated source snapshots. Private development history, personal field-test conversations, saved runs, runtime databases, credentials, and deployment receipts are not published. Production release verification remains attached to its original local source and database history; publishing a snapshot does not deploy it.
