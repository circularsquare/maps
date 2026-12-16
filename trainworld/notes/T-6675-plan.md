# T-6675 plan: clicks on running track skip the early full page update

**Call made mid-build, 12-15 19:31 (orchestrator, answering t6675b's question 1):** t6673 hasn't landed (its bench is still running), so don't wait for it: rebase onto master now (node trainworld/checks/agent-tree.mjs rebase t6675b), rerun the gates and report. Whichever of the two lands second, I settle the one-line edit_bench overlap at its landing. Question: "T-6675 plan 2 code, NYC and gates passed. edit_bench change is one line in clickRunOf. Is t6673 landed and ready for the requested agent-tree rebase, or should I keep waiting for your signal? I would rebase when ready and rerun gates."

**Call made mid-build, 12-15 20:29 (orchestrator, to t6675b):** The Asia bench pair ran (b6675c, report r-c8d26563, tree and master back to back, clickrun, asianita-day568). Later clicks 2-4: the tree shows no name patch lap behind any click; master shows name patch 142, 156, 133 ms. Tree queued 202/90/179 ms (behind settle: timing 152, previewStation 41-51, demand's snapshot 128), confirm 434/272/540; master queued 195/177/133, confirm 404/517/550. First click: tree confirm 201, master 280. One run each. Plan2's stop rule (tree's largest name patch lap smaller than master's smallest) holds: the tree has none, master's smallest is 133. Add these figures to notes/T-6675.md in place of the 'bench not run' line, change nothing else, and report with Fate: done. No game runs, no benchmarks.

Read-only planner, 12-15, master fac4e8718. Nothing was built or run. Paths are under `trainworld/` unless they start
with `app/` (= `trainworld/app/`) or `sim/` (= `trainworld/sim/src/track/`). Source of the fault:
notes/T-4442-regression-2026-12-15.md, confirmed by the orchestrator's 12-15 pair: on her Asia save, later clicks wait
behind `rows` (660 ms) and `name patch` (180-210 ms) on 42ada2a77 (T-6462), behind neither on its parent 4be589569.

## The fault, in one line
42ada2a77 did two things meant for stop clicks to every edit that owes train work: (1) `clockFollowUp.ts#followSteps`
builds a whole state (the `rows` piece, then the network pieces) before the settle whenever `owes_trains()`, which is
every station or delete click on running track (T-6460-plan L2 item 2 said "one rule" on purpose; Asia breaks that
premise: the rows piece is one block of 660 ms and the next click lands behind it); (2) `wasm/lines.rs#stored_stops`
builds `LineSvc::stored_rail_stops` (service/build.rs `rail_line`, a cycle input, the return rows and both runs' stops)
for every owed line on every call. `line_stamp` (wasm/touched.rs) calls it twice per line (`line_stop_ways`,
`line_stop_runs`), stamps run on every `peek_changed_lines` (the click's own map patch and the name patch, both through
`clockPatchLines.ts#movedPaths`) and again on `take_changed_lines`, and the rows read it twice more. On the parent the
same reads hit `svc_line`/`svc_geom` and cost nothing while owed. So (2) is the same fault and is in this task.

## Simplest model and invariant
- **Invariant: work done ahead of owed train work is done only for what a click shows, and once.** The early state (a
  state without trips before the settle) goes only when the follow-up holds a stop click, whose line's new path no
  patch draws (T-6075). A station or delete click shows its map patch, and its state waits for the train work, as on
  4be589569. Each owed line's stop fields from its stored route are worked out at most once per click and kept with
  the owed work (`Owed`), which already owns which lines are owed.
- **Stored once, owners:** "this follow-up shows a stop click's path" is a field of the follow-up's `StateAsk`
  (clockFollowUp.ts), set where the edit is known (clock.worker.ts `handleEdit`, which already has `stops` for the
  line tool's stop clicks and `shareRows` for the panels' stop edits) and OR-ed by `joined`. The stop fields are a
  per-line slot in `Owed` (world.rs), owned by history.rs.
- **Why nothing simpler works:**
  - Making the early state cheaper can't meet the goal: its rows piece is one block (93-97 ms even on 12-06, before
    any of this) and a later click waits behind any of it.
  - Gating on the model (`owes_trains`, or a new `Owed` flag) can't tell a stop click from a station click without a
    new record per click; the page-side edit kind is already known in `handleEdit`.
  - Dropping stored stops loses T-6462's 4b: a stop just made one-way shows its half dot before the train work.
  - Building stored stops only for lines a click set needs a new `Touch` list through every `merge_derived`, and gives
    split trunk lines empty stop ways while owed again (the parent's quiet wrong value).

## Changes
1. **app/src/workers/clockFollowUp.ts**
   - `StateAsk` gets `path`: "an edit in it is a stop click; its line's new path goes in a state without trips ahead of
     the owed train work (T-6462)". `joined` ORs it, as `net` and `trips`.
   - `followSteps`: the early state's gate becomes `!light && a.path && model.owes_trains()`. Everything after it
     (settle pieces, `settleOwed`, board, final state) is unchanged. The `rowsBuilt` callback and `worldSent` stay.
2. **app/src/workers/clock.worker.ts**
   - `handleEdit`'s `later` call passes `path: !!msg.rows || shareRows` (the line tool's `rows` edits: toggleStop,
     platformStop, addExactStopAfter, lineVia, dropVia, moveVia, dropCrossover, turnEnd, setStops, openLoop,
     oneWayStop; and the panels' `lineStops` edits). Use `msg.rows`, not `stops`, so a stop click while the anchor
     moves still gets its early state, as now.
   - The `stationName` handler's `later` call passes `path: false`.
3. **sim/world.rs `Owed`**: a new field, one lazily filled slot per entry of `t.lines` (same order), each holding the
   line's stored-route stop service or none. `std::sync::OnceLock` (works whatever `TrackWorld` must be); a plain
   `OnceCell` if the typecheck allows.
4. **sim/world/history.rs**
   - `commit_local`: the new `Owed` gets fresh empty slots; the merge branch replaces them with fresh ones after
     `merge_derived` (the net and `t.lines` both changed).
   - `take_back_local`: the `later > 0` branch replaces them with fresh ones (the net changed back).
   - New `owed_stops(l, build)`: the slot of `l` found by the same binary search as `owed_line`, filled once by
     `build`; none when `l` is not owed.
   - Settle needs nothing: `owed_worked` and load.rs drop `Owed` with its slots.
5. **sim/wasm/lines.rs**
   - `stored_stops` returns a borrow, read through `self.w.owed_stops` with today's gate (rail, ok, not broken, path not
     empty) inside `build`. `line_stop_runs` and `line_stop_ways` read it as now.
   - In a dry run (`self.dry.is_some()`, `TrackApi::dry` in wasm/edits.rs sketches the net while `Owed` stays) it skips
     the slot and builds fresh, as today, so a trial neither reads nor fills a slot. No dry caller reads stop fields
     today; this keeps a future one safe.
   - Debug builds: a slot read is checked against a fresh build by what the two readers return (the stop masks of
     `stop_masks` and the stop ways), panicking on a difference. `LineSvc` and `Run` have no `PartialEq`, and the
     readers' outputs are what matters, so no derive is added. Every test that reads stop fields while owed then checks
     the slot's sync.
6. **sim/wasm/stop_pass_tests.rs**: one test, copied from `t4819_a_one_way_stop_keeps_its_way_when_its_piece_joins_the_other_way`
   (its corridor and `one_way_stop`). It must show: after the first owed stop click, a second owed click on the same
   line (merged into `Owed`) changes `line_stop_ways`/`line_stop_runs` before any settle; a `take_back` of that second
   click (the `take_back_local` path, `later > 0`) gives back the first click's values; after `settle_owed` they are
   unchanged. The debug compare in `stored_stops` does the rest.
7. **docs/architecture.md** :218-220: "If the follow-up builds a network and the work can move running trains, it posts
   the network without trips first" becomes: a stop click's follow-up posts its network without trips first; a station
   or delete click's state waits for the train work; the stop fields are worked out once per click. :287-288: the same
   "stop click" wording.

## Readers, from a search (one owner each)
| What moves or is shared | file:line | Owner |
|---|---|---|
| `StateAsk`, `later`, `joined` | app/src/workers/clockFollowUp.ts:45, :56, :69-78 | clockFollowUp.ts |
| `later` callers | app/src/workers/clock.worker.ts:822 (`handleEdit`), :980 (`stationName`) | clock.worker.ts |
| `stops`, `shareRows` (read for `path`) | clock.worker.ts:787, :798 | clock.worker.ts |
| the early state gate | clockFollowUp.ts:94-99 | clockFollowUp.ts |
| `owes_trains` | clockFollowUp.ts:95; checks/t4153-net.mjs:107-108; sim/wasm/edits.rs:193, :270; world/history.rs:602 | history.rs |
| `stored_stops` | sim/wasm/lines.rs:660, :879, :1002 | lines.rs |
| `line_stop_runs` | sim/wasm/touched.rs:106; app/src/workers/stateRowsParts.ts:680; sim/bin/edit_fuzz.rs:517; tests (stop_pass_tests.rs:364-434, oneleg_tests.rs:1083, stop_edit_tests.rs:772-806) | lines.rs |
| `line_stop_ways` | touched.rs:106; lines.rs:472 (`one_way_stop`); stateRowsParts.ts:676; edit_fuzz.rs:517; derived_route_tests.rs:120; exact_tests.rs:89; tests (loop_tests.rs:199, oneleg, onetrack, perdir, stop_pass) | lines.rs |
| `Owed` built, merged, taken back, dropped | sim/world.rs:223; world/history.rs:583-590, :615-632, :705-745, :753; world/load.rs:137 | history.rs |
| `owed_line` | history.rs:607; lines.rs:881; wasm/service.rs:931; wasm/turns.rs:187; loop_tests.rs:205; stop_pass_tests.rs:432 | history.rs |

`checks/t4153-net.mjs` stays as it is: it builds a no-trip state before every settle that owes trains, a superset of
what the worker now does, so it still covers networks built while owed.

## Deletes
- The rule "an early state whenever owed work can move running trains" (clockFollowUp.ts `followSteps`) and its doc
  sentence (architecture.md :218-220).
- The per-call `stored_rail_stops` build in `stored_stops` (the builder function stays, called once per slot).

## What the player will see
On a big save, placing stations (or deleting track) one after another on running track: each click is confirmed
without waiting behind the click before it, as before 12-15. The station shows at the click as always; the fully
drawn network around it (strokes, the station's drawn platforms) comes after the train work, as before 12-15. Stop
clicks and the panels' stop removals don't change: the stop list first, then the line's new path, then the trains.
No new player text. No changelog item: T-6462 is unreleased (c679 in changelog/next.json), and against the last
release nothing changes for station clicks.

## Not asked for
- A station click's full network could still go early when no click follows it, once the queue is idle for a frame.
  The station would look finished sooner on big saves, at no cost to quick runs of clicks. Want that?

## Edit time
- Removes a whole state build (rows of every dirty line, then the network pieces) from every station or delete
  click on running track.
- Stop fields: from twice per stamp and twice per row read, for every owed line, to once per owed line per click,
  and only if something reads it. No new scan, no loop over stops or pairs added, no cache skipped.

## Derived state
One: `Owed`'s stop slots, kept in sync where the net changes while owed: `commit_local` (new and merge) and
`take_back_local`. Every other change to the net while owed settles first (`pay_owed`, `settle_owed_here`), which drops
`Owed`. Two things change the net while owed without settling: `TrackApi::dry` (its trials are unsketched after; the
slot is skipped while `self.dry` is set) and station naming (`name_new_stations`, names only, which
`stored_rail_stops` doesn't read). The debug compare in `stored_stops` catches a missed sync point in any test that
reads stop fields while owed.

## Production files
- trainworld/app/src/workers/clockFollowUp.ts#StateAsk#joined#followSteps
- trainworld/app/src/workers/clock.worker.ts#handleEdit#stationName
- trainworld/sim/src/track/world.rs#Owed
- trainworld/sim/src/track/world/history.rs#commit_local#take_back_local#owed_stops
- trainworld/sim/src/track/wasm/lines.rs#stored_stops#line_stop_runs#line_stop_ways (reads `dry`, wasm/edits.rs, unchanged)
- trainworld/sim/src/track/wasm/stop_pass_tests.rs#t6675_owed_stop_fields_follow_each_click
- trainworld/docs/architecture.md
- Overlap: t6544 and t6553 edit other parts of wasm/lines.rs (`close_way`, `set_line_one_way`), t6366 adds a
  `TrackWorld` field in world.rs: compile risk only.

## Done command, tests, stop rule
- Worker (Astra): `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `npm run check --prefix
  trainworld/app`; `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one game run with
  `node trainworld/checks/play.mjs` on the tree's own Vite (the "App logic" row): two stations placed quickly on a
  running line of the real NYC save, then a stop click; no console error, and the stop click's path shows before its
  trains update; `node trainworld/checks/gates.mjs --change fix`. (`smoke.mjs` is master-only, not for agent trees.)
- Fixture: t4819's corridor (stop_pass_tests.rs:344-385), as above.
- Stop rule, bench builder (Sonnet, `bench_hold.ps1 -Cores 4`), tree and master back to back:
  1. `edit_bench.mjs --save C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/saves/asianita-day568.save
     --only clickrun --steps`: the tree's later clicks name no `rows` and no `name patch` in `behind` (the goal, and
     4be589569's result). Stop and report if either is still there, with master's figures from the same run.
  2. T-6462's own: `edit_bench.mjs --save C:/Users/anita/Downloads/trainsworld-new-york-boblovespi-day-511.save
     --only stop --steps --runs 3`: the tree's single add and remove medians for panel rows and line path are not
     above master's in the same run (the early path stays).
- Budget: "Edit speed" row; the two bench pairs above replace its NYC edit_bench.

## Estimate and builder
- Similar: T-6561 (Astra, 104/55 lines) 14.6 worker minutes; T-6462's code run 20.8 minutes; each bench pair about
  30 minutes (eb6561).
- This: about 25 lines of app, 40 of Rust, a 40-line test: **about 40 minutes** for Astra (codex_agent.py), plus the
  two bench pairs by a Sonnet builder, **about 45 minutes**.

## The second suspect (4c710c8d7, `line_stamp` hashing `line_polylines_of`)
Its own task, not this one. It landed 12-09, so 4be589569 has it too and showed no waits on Asia: it is not part of
this regression. It is a cost on every stamp of a long line, owed or not. File it only if this task's bench pair 1
still shows `name patch` in later clicks; then time 0c7446b6f against 4c710c8d7 as the regression note says.

VERDICT: simplest
