# Orchestrator: track work

Read before choosing, planning or starting track work, and when a track worker is in trouble. The trainworld orchestrator's only.

## Scope

- **Track design is the track lead's** (`docs/track-lead.md`; its session: `notes/handoff.md` item 7): pass on her asks, player reports with a track
  cause, repeats, rule wording and a builder's design questions, in their own words, and start no planner for them. It sends back checked plans in
  its order. Starting, failed runs, reviews and landings are yours. What was planned before 2026-12-25 stays yours until it lands.
- **No unplanned divergences**: follow standard rail-sim models (NIMBY Rails, Transport Fever 2) and physical reality closely. The only planned
  divergences are the `D` rows in `docs/track-rules.md`; alert Anita before proposing any other.

## Which track tasks run together

- Structural and small track tasks run together as file overlap (`tasks.py launch --files`; `*_tests.rs` never counts), agent count and cores allow, core track work first.
  Each route-moving landing's figure diff is run on its own.

## Workers and tests

- **Watch track workers closely** (they are the main priority, and most runs fail): act on a track worker's `[spinning, automatic]` message,
  timeout or failed test the moment it shows, before other bookkeeping; check each running one's log about every 30 minutes; tell her when
  one stalls, in that message.
- **Refused workers**: a refusal (`agent_cargo.py`'s, or the launchers holding a report while sim/ fails `agent_cargo.py checked`) is the worker's to
  act on in its session, and its report carries its `Before rerun` notes. Only the time limit (a warning first, then notes and report only,
  then the run ends; numbers in tools/worker_clock.py) or `stop` ends one. `agent_cargo.py --tree <t> test --force` is yours to run past a
  refusal.
- **Brittle tests are challenged**: one that still passes when the behavior it checks breaks, or fails when only the internals change, is
  rewritten or deleted, never kept green with a special-case `if`; workers flag such tests instead of working around them.
- **`invariant fix`**: when she says it on a bug or repeat (and as our default ritual), brief with `brief.py --invariant`, which spells out the
  steps.
