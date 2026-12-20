# T-7210 plan: a broken line has no service for any reader, owed or settled

**Call made mid-build, 12-19 23:29 (orchestrator, to t7210):** Code-written review passed (artifacts/trainworld/review/t7210-review.md; fix any small point it raises). Rebase onto master (agent-tree.mjs rebase t7210), run your full tests (agent_cargo.py test --full) and typecheck, then report. A failing test: fix your code; ask before changing an expected result, loosening a check or changing a rule.

Written 12-19 against master bd4d8edfe, read only. Not reproduced in the game: the code explains both page errors
field by field, and the plan's first test reproduces them in Rust on master. Paths are under `trainworld/sim/src/track/`
unless they start with `app/`. The fix differs from the task's wording in one way, said plainly: the stored line is
already right (stops kept, path empty, broken flag set); what is wrong is how two reads report it while the click's
train work is still owed. So the fix is on the read side, at one owner, not in `commit_unrouted`.

## Cause, read from the code
1. T-7162's routeless click ends in `finish_stop_click` -> `commit_unrouted` (wasm/platforms.rs), which sends
   `Op::Line` with `unrouted(...)`: path empty, back None, stops synced. It goes through `run_answered` ->
   `TrackWorld::commit_local` (world/history.rs), and `sets_rates` is false (`LineData::same_service` ignores stops and
   path), so it is answered locally: the derive's `check_line` sets `line_broken[6] = true` (path empty ->
   `check_run` LinePath), and the line's services are **owed** (`settle_owed` later).
2. Until that settle, `svc.lines[6]` is the service from before the click: `ok` and `running` true, return run segs
   in place. The clock posts state rows in that window (rows first, `stateSteps(..., trips = false)`, T-4272).
3. `TrackApi::lines_info` (wasm/snapshot.rs) takes `ok` and `running` from that raw `svc.lines[i]`, but `broken` from
   `net.line_broken`. So line 6's state row is broken **and** running, with 15 stops and an empty path:
   - invariants.ts `line` (`line.empty-run`) fires: running with 0 path entries.
4. The click patch (app clockPatchLines.ts `movedPaths`) sees a newly broken line and sends `{ path, broken: true }`;
   `applyLinePatch` and clockClient.ts `checkPatched` read that as ok false, running false, back []. The state says
   ok true, running true, and `back` from `line_run_rows`, which reads `drawn_geom` -> `svc_geom`, the stale service
   (still ok, not stale since no track moved). Fields differ -> "T-4214 check: ... line 6's paths".
- The same skew already exists for any answered edit that breaks a running line (a removal falling back to
  `commit_unrouted` in `commit_order`; a track delete). Before T-7162 it was rare and the path stayed full, so only
  the T-4214 check could see it. T-7190 empties delete-broken paths, which would make `line.empty-run` fire after
  every delete that breaks a running line too (see Overlap).

## Simplest model and invariant
- **Invariant: a line the network marks broken has no service, for every reader, whether its train work is owed
  or settled.** It is already true after the settle (`service/build.rs` `build_line` returns `LineSvc::default()`
  for a broken line); while owed, the readers must not see the old one. One owner: a new
  `TrackApi::svc_any(l)`, the stored service filtered by `!net.line_broken[l]`. `svc_line`, `svc_geom` and
  `lines_info` (with its two helpers) start from it, and `svc_live` uses the same test.
- Result: during the owed window line 6's row is `ok 0, running 0, broken 1`, back [], trains as set: the row the
  settle will make. The patch and the state derive from the same stored line (`line_broken`, path).
- **Why not clear `svc.lines[l]` at the break (store it):** `settle_owed` reads the old service to note trains
  withdrawn, fleet and the undo's rates (`before_edit`, `note_changes`); emptying it early would quietly skip that.
  The stored fact is already `line_broken`; reading it is not a repair.
- **Why not patch the check** (skip broken lines in `line.empty-run`, or have the broken patch copy the stale
  ok/running): that keeps a row that is broken and running at once, and every other reader still sees it.
- **Why not route `lines_info` through `svc_geom`:** `svc_geom` also hides a stale-but-routed line while owed, which
  would undraw rerouted lines until the settle. Only brokenness belongs in the shared base.
- **Track rules: 0 rows added, 0 removed.** It enforces the principle line "the line shows why it isn't running" and
  R35 (a removal applies even if the line then stops running).

## Changes
- **wasm/service.rs**
  - New `svc_any(l)`: `w.svc.lines.get(l)` with none for a live line whose `line_broken` is set. Doc: the invariant
    in one sentence (a broken line runs nothing; while owed the stored one is from before the break).
  - `svc_line` and `svc_geom` read `svc_any` instead of `w.svc.lines.get`.
  - `svc_live(l, s)` (used by iterating readers that hold `&svc.lines[o]`) adds the same broken test, by calling
    the predicate `svc_any` uses (one copy of the test).
- **wasm/snapshot.rs** `lines_info`, `line_trains_now`, `line_tph_now`: read `svc_any(i)` instead of
  `w.svc.lines.get(i)`. Column 4 (broken) unchanged.
- **app/src/workers/clockPatchLines.ts** `movedPaths`: the comment at its "While answered edits owe their services"
  lines gains "except a broken line, which reads as not running at once". No code change.
- **wasm/exact_tests.rs**: one new test (below).

## Readers, from a search (each with its one owner)
Owner of "is this line broken": `Network::line_broken` (set by `derive_with`, net/derive.rs:358). Owner of "the
service a reader sees": `TrackApi::svc_any` (new), under `svc_line` / `svc_geom` / `svc_live`.
- `lines_info` columns ok/running (snapshot.rs:294-297) and its helpers (snapshot.rs:518, :538). App readers of
  those columns: clockPatchLines.ts:53; stateRows.ts:413, :940, :1009-1014; clockDemand.ts:523 (trips states are
  built only after the settle, clockMain.ts:923); clockMoney.ts:126; clockSaveOpen.ts:206. All want the settled
  meaning; none changes for a line that is not broken.
- `svc_geom` (service.rs:970) readers: lines.rs:900, :909, :941, :1016; crossovers.rs:1363; polylines.rs:981;
  schedule.rs:67, :423; service.rs:763; touched.rs:127, :136; via `drawn_geom` (service.rs:981): runrows.rs:167,
  :176 (`line_run_rows`, the state's `back`), service.rs:194 (train samples).
- `svc_line` (service.rs:964) readers: wasm.rs:687, :693, :704; lines.rs:635, :666, :673, :1002, :1036; money.rs:445,
  :483; related.rs:97; service.rs:22-37, :151, :220, :630, :1008; snapshot.rs:453-491; world_data.rs:84;
  polylines.rs:344 (via `drawn_run`). Already none for owed lines (`svc_live`); no change for them in practice.
- `svc_live` (service.rs:986) iterating readers: crowding.rs:73; platpic.rs:490; related.rs:107; service.rs:311, :641.
- Raw `w.svc.lines` readers left as they are, with why: money.rs:375 and schedule.rs:248-698 (train work and costs,
  which run on the old service until the settle, as T-4272 means); kept.rs:279, :399, :459, :1240 and
  capacity.rs `line_active_rail` (junction rows: T-7195, which also needs `Kept::note` to take the edit's lines);
  bus.rs, keeps.rs (bus plans; a broken bus line is rare and not in the page check).

## Deletes
- None. (The broken branch in `applyLinePatch` and `checkPatched` already says ok false, running false; it stays.)

## What the player will see
After a stop click that leaves a line with no route, the line shows broken at once, as it does now, and its trains
leave the map at the click instead of a moment later when the train work finishes. On 8800 and dev builds the two
red page errors ("line.empty-run ... 0 path entries" and "T-4214 check ... line N's paths") no longer come with that
click, nor with a removal or a track delete that breaks a running line. No new player text, no changelog item.

## Not asked for
- Idea only (not in this build): after a click leaves a line broken, the footer could name where it fails ("Line 3
  can't run: no track joins Choszczowka to Legionowo"). T-7199 is filed for the place; should its text also show at the
  click itself?

## Edit time and derived state
- **Edit time ok.** One flag read per service lookup; no scan, no cache skipped, no whole-save work.
- **Derived state: none added.** Reads the stored `line_broken`, already kept in sync by the derive.

## Production files
- sim/src/track/wasm/service.rs#svc_any#svc_line#svc_geom#svc_live
- sim/src/track/wasm/snapshot.rs#lines_info#line_trains_now#line_tph_now
- sim/src/track/wasm/exact_tests.rs#t7210_broken_line_reads_no_service_while_owed
- app/src/workers/clockPatchLines.ts#movedPaths (comment only)

## Tests (what each must show)
Fixture: part 4 of `t7162_stop_clicks_commit_unrouted_and_refuse_wrong_way` (wasm/exact_tests.rs: `scenes::double_line`
plus the IsoA-IsoB corridor), with `set_answer_first(true)` before the click, as `t6412_an_answered_edit_lowers_after_its_owed_settle`
(wasm/t1071_tests.rs) does. New test `t7210_broken_line_reads_no_service_while_owed`:
1. A running line with trains, `toggle_stop` onto IsoA (no route): `owes()` is true; the line's `lines_info` entry
   has ok 0, running 0, broken 1; `line_run_rows` is empty; `line_path` is empty and its stops include IsoA.
2. After `settle_owed`, that `lines_info` entry is identical to the owed one (the invariant: owed reads equal settled).
3. Control: a routable stop click on another running line while owed keeps ok 1, running 1 (unchanged T-4272 rule).
- Run part 1 on master first: it must fail on running 1. If master already reads running 0 while owed, stop and
  report: the cause is elsewhere.
- These stand unchanged: `t7162_stop_clicks_commit_unrouted_and_refuse_wrong_way`, `t6412_*` in t1071_tests.rs,
  `t5916_end_stop_removed_auto_off_commits_unrouted`, app `clockPatchLines.test.ts`. If any expected result changes,
  stop and ask.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (no route or capacity change, so not `--full`)
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one game run on her save
  `C:\Users\anita\Downloads\trainsworld-trainsworld-warsaw-day-356-day-378.save` with `checks/play.mjs`: add
  Legionowo's east platforms to Line 3 (line id 6). Line 3 shows broken and the call reports no `pageErrors`.
  Compare with master's run in the same session only if the errors remain.
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "App logic" (typecheck + 1 game run), plus the Rust tests.

## Overlap
- **T-7190** (building in t7190): no shared file (it edits world/reroute.rs, world/impact.rs, net/cycle.rs,
  invariants.rs, wasm/gap.rs, save/decode.rs). Behaviour overlap: T-7190 empties a delete-broken line's path, so
  without this fix its game check would meet the same `line.empty-run` error after a delete that breaks a running
  line. Either order lands cleanly; if T-7190's run reports that error, it is this task, not T-7190.
- **T-7195**: the same fault in another reader (junction rows read the owed service). It should test brokenness the
  same way (`line_broken`) in `line_active_rail`, with its `Kept::note` half; left to it.
- **T-7199**: unrelated code (names the failing place); same player case.

## Estimate and builder
- About 50 lines with the test. **Gemini Neon, 40-55 min.** Similar: T-7122 (+31/-3, 42 min launch to landing),
  T-7169 (+28/-11, 72 min with queue), T-7187 (+38/-14).

VERDICT: simplest
