VERDICT: simplest

1. **Simplest model & rule:** Deleting the four `rest_on` skips is a pure deletion with no fallback, flag, or second model.
   - rule: A train's waits for faster or slower lines are worked out from both lines' weekday timetables, whatever either line runs on weekends; exceptions: (1) a line with its own weekend timetable (`rest_on` true) runs its slot's averaged waits on weekends ([lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L218-L222), [lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L455), [lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L499)) — **keep** (weekend departures don't share weekday stretch indices/headways); (2) on existing saves, newly-timed headway lines keep their stored `line_end_k` (`None`) until an edit touches them (count lines are searched once by T-8704's save level right after) — **keep** (conditional on step 2's late-train count).

2. **edit time ok**
   - No whole-world scan, skipped cache, or whole-save work added. `big` has 0 skipped lines ([T-8748-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8748-plan.md#L17)); `typical` adds 2 waiting lines (L17, L26) at normal `retime` cost, bounded by `edit-work.mjs` on both saves with a 3% stop rule.

3. **derived state: none**
   - No new derived state is added. `Run::vars`/`Run::pattern` remain derived on every load/edit; `cluster_key` keeps `lat.rest_on` ([timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L235)) so `ls.timed` stays aligned with `Lattice::timing_key` ([lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L47-L49), [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1315)). Existing `line_end_k` staleness on old saves is explicitly measured in step 2.

4. **visible: as asked**; **controls: none new**
   - Setting one line's weekend no longer untimes weekday pairs or drops weekday trains; newly-timed lines may show a longer stand in the existing "Waiting at the ends for faster trains" row. No new strings or controls.

5. **limits: ok**
   - Every stop rule compares against master/step 1 in the same run (`edit-work.mjs` 3% vs master; Saturday `bad_passes` and `2zx44bbq`/`big` counts vs step 1). The removed skip is not a track refusal (0 track rule rows added/removed), names what it was holding up, and checks the affected Saturday case in step 2.

6. **gaps: two small fixes**
   - **Stale doc comment in `timing.rs`:** [timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L14-L15) still says "and a pair of lines only one of which has its own weekends is not timed"; update it with `nudge.rs:116-117`.
   - **Step 1 WASM copy wording:** [T-8748-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8748-plan.md#L39) says "Build the tree's WASM and keep a copy" and "Copy `rest.mjs` and `count.mjs`", but workers have no shell `cp` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L9)). Either drop "keep a copy" of WASM (step 1 runs before edits, step 2 after) or name `venv/Scripts/python.exe trainworld/tools/worker_copy.py` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L137)).
   - Verified: all other `rest_on` readers (`daily.rs:286`, `gap_pass.rs:962`, `service/lattice.rs`, `service/tripkey.rs:45,47`, `timing.rs:235`) stay intact; all 5 saves, `rest.mjs`, `count.mjs`, and `t8651/lib.mjs` exist; all commands (`agent_cargo.py`, `node <scratch>/*.mjs`, `held-saves.mjs --landing`, `edit-work.mjs`) pass [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279-L338). (`held-saves.mjs --landing` has no master result written in the plan, though step 1 runs it before editing.)

### Brief-specific checks
- **Is dropping the four skips the whole repair?** Yes. `git grep rest_on` in [timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs) hits only `cluster_key` (line 235, must stay) and the four skips (`stations_of:1267`, `lead_in:1419`, `following:1556`, `tail_follow:1670`). Removing line 1267 also drops its `lats[f].as_ref().map_or(true, ...)` early return, which is safe because [timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L1296) already `continue`s when `lats[f]` is `None`.
- **What trains do on a weekend day when one line's weekend differs:**
  - If the waiting/following line has `rest_on == true`: `lattice_deps_local` emits `place = NO_PLACE` on weekends ([lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L218-L222), [lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L455), [lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L499)), so `var_at` returns `0` (averaged slot timetable, no weekday waits, no extra missed turns).
  - If the waiting/following line has `rest_on == false` and its partner has `rest_on == true`: its Saturday/Sunday departures carry weekday `place` values and run its **weekday variants**. Those waits *do* delay weekend trains for weekday expresses that aren't there (vs. standing averaged waits before, which also ignored weekend express times), and step 2 checks Saturday `bad_passes` across all 5 saves. They do **not** make trains miss a turn at the end any more than on a weekday, because a `rest_on == false` line's weekend schedule (departures, variants, `line_end_k`, handover) is identical to its weekday schedule.
- **Do schedule panel, exact editor, riders' waits, and needed trains read the same waits?**
  - Schedule panel and exact editor both read `TrackApi::line_trips` -> `Service::line_trips_stored` -> `var_at` ([wasm/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L169), [wasm/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L779), [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1431)), and the panel's end-wait row reads `LineSvc::end_waits` ([wasm/schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L456), [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L613)).
  - Needed trains (`round_trip_at` / `busy_trains`) read averaged `cap.delay` plus `line_end_k` (`gaps_s`), which comes from `stations_of` -> `count_end_wait_k` ([timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L748)), so newly-timed lines get consistent end-waits and fleet counts on edits.
  - Riders' waits (demand) read averaged `cap.delay` and `span::gaps::stop_pats` ([gaps.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/span/gaps.rs#L57-L78), which forces `rest_on: false` and reads `run.prof[slot]`), unchanged by design ([track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1625), [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1689)).
- **Are both changed tests changed for the right reason?** Yes: [timing/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing/tests.rs#L568-L578) (`own_weekends_run_the_slot_timetable`) and [timing/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing/tests.rs#L1032-L1042) (one-line weekend clearing `end_k` and dropping a weekday train) both explicitly asserted the old skip behavior being deleted.
- **Clashes with T-8704 and T-8763:**
  - T-8704: No clash; [T-8704-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8704-plan.md#L83) explicitly requires T-8748 before its step 0 so T-8704 baselines with these lines timed.
  - T-8763: No clash; [T-8763-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8763-plan.md#L9-L18) touches `service/lattice.rs`, `wasm/`, and `app/src/workers/`, with zero file or rule overlap.

### Goals
- No goal tag on `T-8748` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L520-L522)).
- `goals: none further away`.

Production files (as in the plan):
trainworld/sim/src/track/timing.rs#stations_of#lead_in#following#tail_follow
trainworld/sim/src/track/nudge.rs#nudge_op
trainworld/sim/src/track/timing/tests.rs
trainworld/docs/track-and-service.md
trainworld/changelog/next.json

CHECK: PASS WITH FIXES
