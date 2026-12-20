# T-7181 plan: one-way stops stay one-way while the game runs

**Call made mid-build, 12-20 09:52 (orchestrator, to t7181):** You've run agent_cargo.py test t7181 3 times without a pass. Don't run it again yet. Write 3-5 lines in notes/T-7181.md: which of the plan's outcomes (A-D) the reproduction showed, what the test expects and gets, and the premise your next change tests. If the reproduction matched none of A-D, that's the plan's stop: report Fate: left with the failure output and your read.

**Call made mid-build, 12-20 11:13 (orchestrator, to t7181):** Opus review: artifacts/trainworld/claude-reviews/t7181-review.md. FIX 1 is a comment: fix it. Your tree predates T-5802 and T-6567 (Rust tests moved out of sim/src/bin; T-6567 touched wasm/lines.rs): first node trainworld/checks/agent-tree.mjs rebase t7181 (conflicts: resolve, then agent-tree.mjs continue t7181). Then agent_cargo.py test --full, node trainworld/checks/held-saves.mjs, a changelog item if a player would notice (tools/changelog.py add), gates.mjs, and report Fate: done. A failing test: fix your own code; ask (question.py) before changing an expected result, loosening a check or changing a rule.

Written 12-20 against master 3e01d776d, read only (no cargo, no game run). Paths under `trainworld/sim/src/track/` unless
they start otherwise. The save reads are two scripts in `artifacts/trainworld/scratch/p7181/` (`peek.py`, `lines.py`).

**Differs from the task as filed, three ways:**
- **We already hold weik's save.** `artifacts/trainworld/feedback/discord/bug-reports/1581766209769054360-1-trainsworld-singapore-day-292_1.save`
  (sent 12-13 20:14 UTC, after his 00:36 loop report; T-6428 used it for Melaka). Header level 41, TWT6 body, and a
  `LOS1` block: one-way marks on 3 lines. T-6419 was planned before it arrived, and T-7120 thought we held none.
  So no ask to weik is needed (and her 12-12: "i wont ask for those saves").
- **The "ring" lines are 0.4 balloons**, written as one closed stop list out, round a loop and back:
  - 84 Laluan Utara-Selatan, 20 stops, marks on stops 5, 6, 7 (way out) and 13, 14 (way back).
  - 108 Laluan Canning-Pasir Putih (CCW) and 109 (CW), 48 stops each, marks on 14, 15 (Jalan Sultan Iskandar 8939,
    Pekan Baru) and 32, 33 (Jalan Theatre, Jalan Sultan Iskandar 9011): the loop's first two and last two stops.
- **Builder Claude Opus, not Neon.** The cause is not known yet (the task says "an Opus diagnosis"; her tiers: Opus for
  "debugging something nobody understands yet"). An exception to "Neon builds track work" she should hear about.

## Simplest model and invariant

- **Invariant: `RunStop::one` is the one owner of "the player set this stop one way" (R49). Every reader that asks
  whether a stop is one way reads it, and no step the game takes by itself (reload, settle, reroute, save round trip,
  Redraw all, crossover finalize) clears it or puts the station back in the other lap.**
- Store once, already true for the mark itself. What breaks it on loops today is a second, derived copy:
  `runs.rs` `ones_of` infers one-way stops as "stopped at in one run only", and only when `has_open_return`. On any
  closed line (ring or balloon) it returns nothing, so `line_ones` (its cache, `write_line_views`) and every
  `StopRules.ones` built from it treat a loop's marked stops as two-way, while `RunStop::stand` still keeps them
  one way. Readers of that empty copy include `legacy::line_pins` (load merge), `service/build.rs` `build_run`
  (`apply_end_once`), `check_route_with` and the matcher (`match_run`, `legs`), and the app's `line_one_stops`
  (the stop hover; on a loop it shows no shift hint either way, `stopMarkers.ts` `middle`).
- (Per the plan check: on a closed line `legs` and `end_once` return before reading `ones`, so in play the empty copy
  reaches only `line_pins` and `line_one_stops`; outcome B below is narrow for that reason.)
- **Not confirmed that this copy is what weik met.** Code alone does not show which event in play drops the mark: the
  water, terrain, road and street adds the clock worker makes in play reroute no rail line (`add_water`,
  `rework_ground`, `rework_buses` only time buses); `reload_paid` is reached only from `clear_water`, `set_water` and
  `rebuild_water`, and `clear_water` only from `clockPanic.ts`. So the landing starts with a reproduction on his save
  that names the event, then fixes at that event. Nothing simpler: guessing a writer would be a repair without a cause.
- Track rules: R49 already says it ("A stop set one way stays in its run until set both ways or made an end").
  Rows added 0, removed 0; R49's tests column gains the new test.

## Step 1: reproduce on weik's save (about 30 min, decides the fix)

A new `#[ignore]` test in `wasm/mend_tests.rs`, loading the save with `load_real` (path from env `T7181_SAVE`, else the
artifacts path, as `t6592_real_saves_two_track_strokes` finds Leeds). For lines 84, 108 and 109 it records, after each
event below: each run's stops with `serves`, `side` and `one`; `line_one_way`, `line_kind`; for each marked station
which laps the service stops at it (`svc` run `stop_idx` / `away`); and the way (`oneway_of`) of the piece each marked
station sits on. Events, in the order a player meets them:

1. the load at level 41 (`load_real`); 2. Keep legacy (no edit); 3. Redraw all (`upgrade_all_legacy_stations`);
4. `finalize_line_crossovers` on each of the three lines (runs before every save); 5. a save round trip (`save()` then
`load` at `save::LEVEL`, as an autosave then reopening does); 6. `w.reload()` (what `rebuild_water` and `reslot` do);
7. `allocate_unallocated` and `rebuild_service`.

It prints the first event after which a mark changes, and asserts the invariant after each. Then **one** game run
(`play.mjs`, the save opened on the tree's Vite, Keep legacy, 16x for 2 game weeks, the line panel's stop rows read before
and after) only if all seven events hold, since then the event is app-side.

Outcomes, each with its fix decided now:

- **A. A writer clears `one` or adds the station to the other lap.** Fix that writer to carry the mark (copy `one`
  with the stop, as `keep_role` and `return_stops` do). The worker names the function; gates.mjs lists the file.
- **B. The mark holds in `line_runs`, but a reader of the empty `line_ones` copy undoes it.** On a closed line `legs`
  and `end_once` return before reading `ones` (perdir.rs `legs`, `end_once`), so the matcher and `build_run` never see
  it there; the readers that do are `legacy::line_pins` (the load's station merge) and `line_one_stops`. Fix `ones_of`:
  on a closed line it returns the stops of **both** runs whose `one` is set (deduped by station, with their side), the
  stored mark, since "in one run only" means nothing on a loop. Open lines stay exactly as today (their inference also
  counts stops split by the quickest round trip; changing that moves figures, out of scope). If step 1 instead shows
  trains stopping on both passes while the mark holds, the reader is `RunStop::stand`/`serve_walk`, not `ones_of`:
  stop and report.
- **B keeps the shift hint off on loops.** `one_way_stop_in` (wasm/lines.rs) does nothing on a closed line's one-way
  stop (it returns 0 when the stop is in run 0 only), so "shift: both ways" there would offer a dead action.
  `line_one_stops` (the hover's feed, `stopMarkers.ts` `oneStops`) therefore returns nothing on a closed line, as
  today: one condition on the line in `line_one_stops`, not in `ones_of`. Making shift-click work on loops is under
  "Not asked for".
- **C. Nothing drops it, in Rust or the game run.** Fixed since 0.5.0.2 (candidates: 23499d237 loops keep directions,
  daef3e796 loops keep one-way stops, 847a03442 T-7152, 9f8089d65 T-7165). Keep the test, close the task.
- **D. The marked station's single changed way** (a kind-1 one-way station, not a mark): that is T-7219's goal. Stop
  and report; T-7181 then waits for T-7219.
- Anything else: stop and report the event and the before/after rows. No branch added for a case not listed here.

## Changes (outcome B shown; A names its own writer)

- `runs.rs` `ones_of`: when `exact_closed(&runs[0])`, the stops of both runs with `one` set and `side < 2`, one entry
  per station, with its side; otherwise as now. `has_open_return` stays for `has_unserved`.
- `wasm/lines.rs` `line_one_stops`: empty for a line whose run 0 is closed (the hover offers no shift action
  `one_way_stop_in` would not do). Its other reader, `wasm/touched.rs:114`, compares before and after an edit, so it
  sees the same answer both times.
- `wasm/mend_tests.rs`: new `t7181_weik_one_way_marks_survive_play` (step 1, kept as the regression test).
- `runs_tests.rs`: `t6419_old_one_way_mark_on_a_ring_keeps_it_in_one_lap` also asserts `line_ones(l)` names B and C.
- `docs/track-rules.md` R49: tests column adds `t7181_weik_one_way_marks_survive_play`.
- `docs/test-scenes.md` "Her saves" (players' saves): one row for weik's save, what it shows (lines 84, 108, 109).

## Deletes

```
runs.rs  ones_of: the `has_open_return(runs)` gate as the whole condition (outcome B; open lines keep it)
```
Outcome A deletes whatever second copy the named writer keeps; C deletes nothing.

## Readers, from a search (test files left out)

| Thing | Owner | Readers / writers (file:line) |
|---|---|---|
| `RunStop::one` | `line_runs` (R49) | set save/migrate_runs.rs:107, runs.rs:944, :954, wasm/lines.rs:1066, :1080, :1091, :1134, wasm/platforms.rs:1477, :1531; cleared runs.rs:596, wasm/lines.rs:1111, wasm/platforms.rs:1583, wasm/stopchip.rs:72; dropped on copy runs.rs:251, :314, :560, :1157, :1159, wasm/platforms.rs:1618; read runs.rs:146 (`stand`), :552 (`return_stops`), :640, :1133, :1238, wasm/onetrack.rs:230, wasm/order_table.rs:501, :552-553, save/blocks/late.rs:380 (write), :446 (read) |
| `ones_of` / `line_ones` | `runs.rs` `ones_of`, cached by `write_line_views` (runs.rs:1358; debug check :1350; cleared net/edit.rs:544, :581) | runs.rs:1257 (`run_rules`), net/store.rs:984, :989 (`line_rules`), service/build.rs:123 (`end_once`, returns before `ones` on a loop), perdir.rs `legs` (same), legacy.rs:289 (`line_pins`), wasm/lines.rs:412 (`line_one_stops`, read by wasm/touched.rs:114 and app stateRowsParts.ts:680 -> stopMarkers.ts:360, :1189); `run_rules` callers wasm/crossovers.rs:1580, wasm/onetrack.rs:282, wasm/platforms.rs:816, wasm/vias.rs:246, world/load.rs:119, :279, :303, :348 |

## What the player will see

A one-way stop on a loop or balloon line stays one way after unpausing, saving and reopening, and the trains keep
stopping only on the lap it was set for. weik's three Malaysian lines keep their marks. No hover or control changes:
a loop's stops still show no shift hint, as today. Open lines and saves with no loop marks behave as today. Changelog: one item, area track, `--fix` ("one-way stops on loop lines turned
two-way after a while").

## Not asked for

- When a 0.4 save opens, should the load notice list lines whose one-way marks could not be kept (a mark on an end, or
  on a station the conversion merged away)? Today those are dropped silently. Not built.
- Should shift-click work on loop lines too (make a loop's stop one way, or both ways again), with the hover saying so?
  Today it does nothing on a loop and the hover offers nothing there. Not built.

## Edit time, derived state

- Edit time: none added. `ones_of` stays one pass over a line's stops per line write; no world scan, no cache skipped,
  nothing per edit or preview. The step-1 test is ignored, run by hand.
- Derived state: `line_ones` stays a cached view of `line_runs`, rewritten by `write_line_views` on every line write
  and checked against `ones_of` in debug (runs.rs:1350). Outcome B makes it agree with the stored mark on loops.

## Production files

- `trainworld/sim/src/track/runs.rs#ones_of` (outcome B; A replaces it with the named writer)
- `trainworld/sim/src/track/wasm/lines.rs#line_one_stops` (outcome B)
- `trainworld/sim/src/track/wasm/mend_tests.rs#t7181_weik_one_way_marks_survive_play`
- `trainworld/sim/src/track/runs_tests.rs#t6419_old_one_way_mark_on_a_ring_keeps_it_in_one_lap`
- `trainworld/docs/track-rules.md` (R49 row), `trainworld/docs/test-scenes.md`

Overlap: t7230 edits docs/track-rules.md (rebase only). No open tree touches runs.rs, mend_tests.rs, world/load.rs or
migrate_runs.rs.

## T-7128 and T-7219

No overlap, and not fixed by them. T-7128 stage 1 (6526d3297) stores where branches leave single track and adds
`mark_old_branches` inside `reload_with`; T-7219 makes single-track ways read those marks. Both are about a track's
way; neither reads or writes `RunStop::one`, `ones_of`, `migrate_runs` or the load fill. The one link is outcome D.

## Done command, fixture, budget

- Fixture: weik's save above via `load_real`, path from `T7181_SAVE`, else the in-tree artifacts path, else the master
  one (the two-path fallback `t6592_real_saves_two_track_strokes` uses for Leeds); the synthetic one stays `migrated_ring_with_one_way_stops`
  (runs_tests.rs, `double_ring`).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7181 -- --ignored --nocapture` first on master's code
  (it must show the drop, or outcome C), then after the fix; then `agent_cargo.py test runs_tests`, `agent_cargo.py test
  mend_tests`, then the default suite, or `agent_cargo.py test --full` if the fix changes how any line routes (outcome
  A at a routing writer, or B changing which stations the load merge keeps). Stop rule: every existing `runs_tests` and `mend_tests` test stays green; a change
  in one is a stop and report. `node trainworld/checks/held-saves.mjs` (the change touches what loads read).
- `node trainworld/checks/gates.mjs --change fix`.
- Budget row: "Trip figures, sim", plus the one game run of step 1 only if outcome C is in question. No benchmarks.
  Figure diff at landing: none expected (no NYC line is closed with a mark); the orchestrator's usual one is enough.

## Estimate and builder

About 60-90 minutes of one worker: the nearby landings were short (T-6419 10.7 min, T-6423 10.4 min, Astra; T-6428's
look at this same save 10.6 min), but this one loads a real 0.4 save through seven events, maybe one game run, then a
fix and the default suite. Builder: Claude Opus (above). If step 1 ends in D or "anything else", about 30 minutes.

VERDICT: simplest (for a fault whose cause is not yet known: reproduce on the save we hold, then fix at the event it names)
