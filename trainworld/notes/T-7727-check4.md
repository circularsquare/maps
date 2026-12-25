VERDICT: simplest

1. **Simpler model & rule:**
   - Simplest: removes `mid` from the edit path (`commit_order`, `run_line_turnbacks_kind`, `run_line_turnbacks_core`, `lay_edit`), keeps `MidRun::UntilClosed` only for load/track-edit repairs, reuses `add_stop_with`'s retry loop and `commit_unrouted` in Landing 2, and deletes `viaRoute`/`ViaRoute`/`viaWhy` with no fallback model beside it. Leaving joint hop+crossover pricing to T-7782 avoids writing it twice.
   - Verified (a) panel vs Edit stops: `editingLine` lives only on the page ([world.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L195-L241), [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L602)); the worker/sim isn't told which mode is open, and only `finalizeLineCrossovers` timing differs ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L343-L350)).
   - Verified (b) no detour offer with Auto-build on: `check_detour_offer` ([detour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour.rs#L202-L214)) calls `propose_cycle` (which prices every crossover at `XO_TIE_S = 20 s`, [propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L110), [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L745-L747)) and then `lay_input(..., MidRun::Lay, ...)`. Once every edit lays by D1 (`MidRun::Lay`), any > 20 s crossover is already laid and any <= 20 s or unbuildable/dropped one yields no offer.
   - Verified (c) load and track-edit repairs unchanged: `mend.rs` calls `lay_line`/`try_turns` directly ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L86-L90), [L249](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L249), [L358](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L358)), and `relay_broken` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L896-L922)) passes `MidRun::UntilClosed` directly to `lay_input`/`lay_line`. `lay_edit` is called only from `run_line_turnbacks_core` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L933)) and `apply_offer_inner` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1538)).
   - rule: With Auto-build crossovers on, every edit of a line lays a new crossover only where the line has no round trip without it or one saves more than 20 s; with Auto-build off, stops and waypoints take existing track first and ask only where none works; exceptions:
     - Load and track-edit repairs lay mid-run crossovers only until a round trip closes (`MidRun::UntilClosed`) — **keep** (keeps existing lines' routes, R32/R33).
     - Waypoint hop choice still picks by existing track before laying crossovers (joint pricing left to T-7782) — **keep** (avoids writing it twice).
     - Auto-build off: an existing-track route > 2 min slower at another place isn't found and asks — **keep** (bounded search).
     - Landing 2: 10–60 m from a dead end's end one track finds no way (T-7447) and goes in broken — **keep** (separate task T-7447; undo/move mends it).

2. **Edit time:**
   edit time ok
   - Verified (e): `lay_input` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L718-L732)) currently switches `cands.mid` to turnbacks-only after `existing_cycle` closes when `mid == UntilClosed`, and calls unbounded `propose_cycle` (`propose_cycle_under` already exists at [propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L464)). Moving edits to `MidRun::Lay` adds mid-run candidates to that search on waypoint hovers/clicks.
   - The plan isolates items 1–2 as Step 1, measures them against master on the worst saves (`hover2.mjs`, `loop-hover.mjs`) before building anything else, specifies concrete fallbacks (`propose_cycle_under`, then `StopMemo.pick`, then stop), gates item 3 on `many.mjs` (drop if dearer), and ends each landing with `edit-work.mjs --saves typical` and `--saves big`.

3. **Derived state:**
   derived state: none
   - Carrying waypoints through `Laid::ops` `Op::Split`s is computed in `lay_input`, not stored. (If Step 1 needs `StopMemo.pick` keyed with a waypoint, it reuses the existing `StopMemo` invalidation.)

4. **Visible extras:**
   visible: as asked
   - All player-visible changes match Anita's 12-24 and 12-25 answers; Landing 1 adds no strings; Landing 2 reuses stop broken-line text, removes `issues.viaRoute`, and only adds `ViaFull` for the existing 4-per-hop limit.

5. **Limits:**
   limits: ok
   - Every stop rule compares against master in the same run (`<= master`, hover `<= 1.65x master`, `edit-work.mjs` vs master). Zero track rule rows added or reworded (`D1` unchanged, [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L142)). Removing `ViaRoute`/`LinePath` for unreachable waypoints is a line-edit refusal (not track drawing or station placement; no `edit_table_tests.rs` row) approved by Anita (12-24).

6. **Gaps:**
   gaps:
   - **D4 is already at the 5-test cap** ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L109): 5 tests listed). Landing 2's "One new test under D4, copied from `t7618_a_click_takes_a_place_it_can_build`" ([T-7727-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7727-plan.md#L79)) will fail `checks/track-rules.mjs`. Fix: list the new test under **R53** (currently 3 of 5 tests, [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L113)) or extend `t7618_a_click_takes_a_place_it_can_build` instead. (Note: `t7618_a_waypoint_click_builds_what_its_hover_showed` at [vias_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias_tests.rs#L978) is currently unnamed on master, so extending it is fine; if added to R53 along with Landing 2's test, R53 reaches 5 of 5.)
   - **Landing 2 `Issue::ViaFull` reader:** add `ViaFull { line }` to `named` in [copy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L96-L98) so `clip` attributes it to its line.
   - Verified (d) `lineStops` on `lineOneWay`: `set_line_one_way` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L830-L858)) calls `commit_line` on closed loops, so without `lineStops` ([editTraits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/editTraits.ts#L170)) `world.ts:195` never finalizes its crossovers outside Edit stops. Adding `lineStops: true` switches `clock.worker.ts:790` to defer `settleOwedNow` and `clock.worker.ts:829` (`shareRows = true`) to answer via `followSteps` ([clockFollowUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L107-L116)) like `turnEnd`/`openLoop`, which is safe.
   - Verified other checks: all readers of `viaRoute`/`ViaRoute`/`viaWhy` match Landing 2's files ([issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L74), [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L253), [clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L519-L524), [L759](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L759), [protocolEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolEdits.ts#L252)); all Done and Step 1 commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L274-L339), [L686-L700](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L686-L700) (scratch scripts copied into `artifacts/trainworld/scratch/t7727/`); 2-run repro stop rule is present ([T-7727-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7727-plan.md#L75)).

## Goals

- No `GOALS.md` goal id in T-7727's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L655)).
- goals: none further away (`ViaFull` and `OneWayReach` are existing waypoint refusals previously reported under `LinePath`/`ViaRoute`, not new refusals on Track 4 or Track 9; Track 6 is improved by relocating waypoints across `Op::Split`s).

CHECK: PASS WITH FIXES
