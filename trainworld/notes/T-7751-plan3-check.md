VERDICT: simplest

1. Simplest model: yes — checking at the single `best_closed` update in [turns.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7781/trainworld/sim/src/track/wasm/turns.rs#L779-L784) prevents an unused crossover from being kept for rounding instead of repairing it later.
   rule: Once a line has a round trip, a new automatic crossover stays only if the quicker trip crosses a crossover laid since; exceptions: none.
   - **Can a needed crossover be lost?**
     - *No trip before*: no — when `best_closed` is `None`, the check does not run (`turns.rs:781`), covering broken lines and `MidRun::UntilClosed`. For `relay_broken` on a running line with `ex.past == true` (`turns.rs:1100-1107`), a crossover that clears `past` is crossed by the new `View::Waiting` trip.
     - *Waypoint*: no — `ex.runs` holds every `PathEntry` of both runs through all stops and waypoints; any crossover that helps a waypoint appears in `ex.runs`.
     - *Several crossovers in one round, one used*: no — checking that *any* entry of `ex` is in `out.singles[mark_closed[5]..]` keeps the round, leaving any spare beside it for `lay_used` (`turns.rs:1051-1073`).
     - *Laid for another line (or Terminal scissors)*: no — `mark_closed = out.mark()` is taken at the start of `lay_input` (`turns.rs:769`), so crossovers laid earlier in `relay_broken` (`turns.rs:1098-1119`) or `terminal_scissors` (`turns.rs:1009`, `1103`) lie below `mark_closed[5]` and are neither checked nor unlaid.
   - **Agrees with `lay_used` and `spares`**: yes — `spares` (`turns.rs:1026-1037`) keeps crossovers the line crosses (`line_crossovers`, including scissors laid before `lay_input`) or waits for (`waits_for`). On `lay_used`'s second pass (`turns.rs:1064-1065`), `used` specs are laid before `lay_line`/`lay_input`, so `mark_closed[5]` starts after them and only newly re-proposed unused crossovers (such as T4B's `7967`) are rejected.
   - **Fits beside [T-8115-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8115-plan.md)**: yes — `T-7751-plan3.md` edits only `turns.rs:781`, while `T-8115-plan.md` edits `turns.rs:777` (`existing_near`) and the three exits (`turns.rs:800-827`, `869-875`). When `existing_near` returns `None`, `best_closed` stays `None` and the first closed crossover trip is accepted as intended.

2. edit time ok
   One linear scan over `ex.runs` against `out.singles[mark_closed[5]..]` (typically 1–2 ids), only in `lay_input` rounds where `ex` beats `best_closed`. For cases like T4B, it avoids `lay_used`'s second full `lay_line` pass.

3. derived state: none
   Reads `ex.runs` and `out.singles[mark_closed[5]..]` directly at the decision point in [turns.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7781/trainworld/sim/src/track/wasm/turns.rs#L779-L784); `line_crossovers`/`spares` only inspect a stored line after `write_cycle_runs`.

4. visible: as asked
   No new UI, player text, or changelog item; stops of lines like T4B no longer leave and charge for an unused crossover.

5. limits: ok
   `edit-work.mjs` compares against master in the same run (1% cap); the 1 s trip-time print threshold and 20-line cap are not speed/memory numbers; no penalty, refusal, test limit, or track-rule row is removed or rewritten.

6. gaps: Done item 3 in [T-7751-plan3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7751-plan3.md#L46) allows adding a standing test if a scene reproduces within 20 minutes, but does not name an existing test to extend; rule `D1` ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L148)) — as well as `R80` (`L143`) and `R63` (`L151`) — already has 5 tests, so a new standalone track test would fail `checks/track-rules.mjs` ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L190-L191)). Fix: specify that if the scene reproduces, add it as a case inside an existing `D1` test (e.g. `wasm/turns_tests.rs#t7526_a_last_try_keeps_a_crossover_for_five_percent_or_a_minute`) rather than a new `#[test]`.
   - Callers of `lay_input` ([crossovers.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7781/trainworld/sim/src/track/wasm/crossovers.rs#L822), [detour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour.rs#L187), [turns.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7781/trainworld/sim/src/track/wasm/turns.rs#L1013), [turns.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7781/trainworld/sim/src/track/wasm/turns.rs#L1106)) all remain valid; previews/pricing and commits both run `lay_input`.
   - Commands (`agent_cargo.py test`, `edit-work.mjs`) are allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279-L295) and within the sim budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L120)).

## Goals

- Task [T-7751](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L372-L374) has no goal tag in its head line.
- goals: none further away — no refusal or edit rollback is added, and all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) remain unaffected.

CHECK: PASS WITH FIXES
