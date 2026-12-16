# T-4442 next stage: a click's own patch reads only what it sends

Plan: for T-4442's next landing; filed under T-4442.

Read-only planner, 12-15, master 66ebefc44 (T-6675 in). Nothing built or run. Paths under `trainworld/app/src/` unless
they start with `sim/` (= `trainworld/sim/src/track/`). Figures: b6675c's Asia click run, tree t6675b against master,
one run each (artifacts/trainworld/review/b6675c-report.md); notes/T-6675-plan2.md "What else stands between".

## Which wait to cut, and why this one
Per later click (2-4) on the tree, ms: queued 202 / 90 / 179, apply 31-46, **patch 182 / 133 / 130**, confirm from
press 434 / 272 / 540. In the queue: `previewStation` 41-51 on every click; `settle: timing` 152 (click 2 only),
`settle: services` 46 (click 3), demand's snapshot 128 (click 4). The click's own patch is the largest part and the
only large one on every click (master 145-171 too), and the next click's post waits for it to be laid, so it counts
twice in a run. On 11-29 it was 20-30 ms; it reached 122 on 4be589569, before T-6462, so it is not T-6675's fault.
The queue waits are where a click happens to land; they are the stage after this one.

## What the patch spends it on (from the code; no split is measured yet)
`mapPatch` (workers/clockPatch.ts) first calls `movedPaths` (workers/clockPatchLines.ts), which asks
`peek_changed_lines` (sim/wasm/snapshot.rs) for the noted lines whose stamp moved. That stamps **every line noted
since the last read** (sim/wasm/touched.rs `line_stamp`: about 50 getters, `line_polylines_of` of the line, the
weekend reads with the whole-network track limits, three `stop_times`, a hash of every phase table, up to 276,000
floats on her Asia save), and while services are owed `line_stop_ways` and `line_stop_runs` build each owed line's
stored-route service once per click (T-6675's `Owed` slots). On a run of clicks on the Tokaido trunk that is the
trunk's long lines every click, plus the lines the last settle noted. `movedPaths` then reads only path, broken, ok,
running, the way back and stops of each listed line and compares them with the page's rows. The rest of the patch
(touched edges' and nodes' rows, the touched pieces' rails, drawn points) covers a few records. Both growth suspects
in notes/T-4442-regression-2026-12-15.md for the 11-29 to 12-15 rise (polylines in the stamp, T-5853; stored stops,
T-6462) sit inside the stamp.

## Simplest model and invariant
- **Invariant: a click's patch reads, of each line the model noted since the last read, only the fields it sends
  (path, broken, ok, running, way back, stops) and compares them with the page's rows. The line stamp belongs to the
  state's read (`take_changed_lines`), and the patch reads it only where it cannot compare: an owed line whose bus row
  or return-run stops the owed services decide.**
- **Stored once, owners:** the noted list: the service (`Service::peek_changed`, sim/service.rs). The stamps:
  sim/wasm/touched.rs and the take (snapshot.rs). What the page holds: `posted.lines` (clockPost.ts) plus the patches.
  Nothing new is kept.
- **Why nothing simpler works:**
  - Leaving owed lines unstamped (stamp = "moved" while owed): saves the trunk lines but still stamps every non-owed
    line the last settle noted, at every click.
  - Dropping `line_polylines_of` from the stamp: the kept drawn rows (clockMain.ts `keptLineRails`, T-5853) rely on
    the stamp to notice a moved row; it would need its own change test, a repair.
  - Remembering stamps between peeks: the trunk lines are noted again by every click, so they are stamped again.
  - A per-line change counter in the sim instead of hashing (the true "store once"): every write to a line's row
    would bump it, across service, net and timing; a large Rust task, and after this landing the stamp is no longer
    on the click's path.
- **Why the stamp stays for one case:** today a noted owed line asks for a settle first (`NEED_SETTLE`) when its row
  is a bus's, its broken flag flipped, or it has return-run stops. Bus lines and flipped lines are always in the
  stamped list (no stamp, or a moved one), so they return `NEED_SETTLE` at once, with no stamp read. A line with
  return-run stops whose stamp did not move is skipped today; walking the raw list would settle for it inside the
  click. So for that case alone the patch asks the stamped list (once per patch, only when reached) and skips the
  line if it is not in it. That read stamps every noted line, as master does on every patch, so it is never worse
  than master; `patchLines` on the Asia pair shows whether it is reached there.
- Track rules: none touched. 0 rows added, 0 removed.

## Changes
1. **sim/wasm/snapshot.rs**: new `peek_noted_lines`: the service's noted list unstamped (`svc.peek_changed`), or
   `[u32::MAX]` when the net is repriced, as `peek_changed_lines` answers; no `kept_now`, no stamps, no
   `stamps_peeked` written. Doc comment: for the edit's patch, which compares the fields it sends itself.
2. **workers/clockPatchLines.ts `movedPaths`**: walks `peek_noted_lines`. The owed check splits in two: a bus row or
   a flipped broken flag returns `NEED_SETTLE` at once, as now; a line with return-run stops returns it only if it
   is in `peek_changed_lines`, read lazily once per call, and is skipped otherwise, as today's list did. The new-line
   `NEED_SETTLE` and every other branch stay as they are. The function's doc says which list it walks and when it
   reads the stamped one.
3. **workers/clockPatch.ts `mapPatch`**: takes an optional timing record and writes `patchLines` (both `movedPaths`
   calls) and `patchSettle` (the `settle` callback) into it. `patchOutside` passes none.
4. **workers/clock.worker.ts `handleEdit`**: passes `cs.timing` to `mapPatch`.
5. **workers/clockPatchLines.test.ts**: the fake API gets `peek_noted_lines` (the `noted` list) and a `stamped` list
   for `peek_changed_lines` (default: `noted`). New cases: an owed line with return stops in the noted list but not
   the stamped one is skipped, no settle; the same line in both still gives `NEED_SETTLE`; an owed bus line gives
   `NEED_SETTLE` without the fake's `peek_changed_lines` being called; a noted, unstamped line
   whose path differs from the page's row is sent (the patch now catches what a dropped state left behind). The
   existing cases pass unchanged.
6. **tools/edit_bench.mjs `clickRunOf`**: each click's line also gives `patchLines`, `patchSettle` and `noPatch` from
   the answer's `ms`.
7. **docs/architecture.md** (the tools' map paragraph, "A line whose path the edits moved..."): one sentence: the
   patch looks at every line noted since the last read and compares what it sends; a line's stamp is read there only
   for an owed line with return stops or a bus row.

## Readers, from a search (one owner each)
| What moves or is shared | file:line | Owner |
|---|---|---|
| `movedPaths` | clockPatchLines.ts:26-27; clockPatch.ts:60-61 (only caller); clockPatchLines.test.ts:87, :123-353 | clockPatchLines.ts |
| `NEED_SETTLE` decisions | clockPatchLines.ts:47, :55; clockPatch.ts:61 | clockPatchLines.ts |
| `peek_changed_lines` (unchanged) | sim/wasm/snapshot.rs:48; clockMain.ts:543; stateRowsPhases.ts:66, :90; clockPatchLines.ts:27; checks/incremental-state-rows.mjs:307 | snapshot.rs |
| `stamps_peeked` (now filled only by the state's peeks) | sim/wasm.rs:60, :392; snapshot.rs:39, :57 | snapshot.rs |
| `Service::peek_changed` | sim/service.rs:714; snapshot.rs:54 | service.rs |
| `mapPatch` callers (new optional timing argument) | clock.worker.ts:749; clockPatch.ts:131 (`patchOutside`); checks/t4153-net.mjs:580 (`app.mapPatch(cur, [], settle)`, unchanged: the argument is optional) | clockPatch.ts |
| the patch's timing | clock.worker.ts:749-750 (`patch`, `noPatch`) | clock.worker.ts |
| click run line | tools/edit_bench.mjs:428 | edit_bench.mjs |

`kept_now` and its drain of re-priced edges no longer run from the movedPaths step; `node_flags_of` still runs it in
the same patch when nodes are touched, and the state's take runs it first (notes/T-4534.md point 2 names both
callers; nothing in the patch reads the kept money).

Plan check answers (notes/T-4442-check-next.md): took both. Finding 2 and fix 1 are right: bus rows and flipped
broken flags are always in the stamped list, so reading it for them only cost a stamp of every noted line; they now
settle at once and the lazy read is for return-run stops alone (Change 2, the "one case" paragraph, a new test case).
Fix 2 is right: checks/t4153-net.mjs:580 calls `mapPatch` and is now in the readers table; it needs no change.

## Deletes
- The patch's stamping of every noted line (`peek_changed_lines` as the list `movedPaths` walks).
- The patch's `kept_now` call through that peek.

## What the player will see
On a big save, placing stations one after another on running track: each click is confirmed sooner, by about the
stamp's share of its 130-182 ms patch on her Asia save (how much is measured by this landing's `patchLines`), and
the next click goes sooner with it. New stations, names and drawn track appear as before. No new player text.
Changelog: none new; c694 ("editing running track shows up faster after the first click") covers it, with a
`--note` naming this landing.

## Not asked for
Nothing visible is added. Idea for a later stage: the station tool could say it no longer wants its hover check
when the click goes (as the track ghost's `previewStale` does), which is 41-51 ms in front of every later click.
Want it filed?

## Edit time
Removes from every edit's patch the stamps of all lines noted since the last read (and, while owed, the stored-route
build of each owed line). Adds, per noted line, the reads `movedPaths` already made for listed lines (path, broken,
run rows or way back): a subset of what that line's stamp read. The state's take stamps the noted lines itself, as it
already does whenever the noted list or kept money moved after the patch (on running track the settle moves them).
No scan inside a loop over stops, pairs or lines; no cache skipped.

## Derived state
None new. The page's click world stays the patched copy, checked against every state by `?patch=check`.

## Production files
- trainworld/sim/src/track/wasm/snapshot.rs#peek_noted_lines
- trainworld/app/src/workers/clockPatchLines.ts#movedPaths
- trainworld/app/src/workers/clockPatchLines.test.ts#makeFakeApi
- trainworld/app/src/workers/clockPatch.ts#mapPatch
- trainworld/app/src/workers/clock.worker.ts#handleEdit
- trainworld/tools/edit_bench.mjs#clickRunOf
- trainworld/docs/architecture.md

## Done command, tests, stop rule
- Worker (Astra): `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` (compiles the new function; no
  Rust test: it returns a list the service already keeps);
  `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/workers/clockPatchLines.test.ts`;
  one game run with `node trainworld/checks/play.mjs` on the tree's own Vite, real NYC save, `?patch=check` (or
  `twPatchChecks(true)` as T-6675 did): three stations clicked quickly on running edge 130, then a track delete that
  breaks a line and its undo; all placed and named, no "T-4214 check" console error, no page error;
  `node trainworld/checks/gates.mjs --change fix`.
- Fixture: clockPatchLines.test.ts's `makeFakeApi` and `makeLineRow` (case 4's return-stops line for the new cases).
- Stop rule, bench builder (Sonnet, `bench_hold.ps1 -Cores 4`), tree then master back to back in one session:
  `edit_bench.mjs --save C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/saves/asianita-day568.save
  --only clickrun --steps`. Met when the tree's largest later-click `patch` is smaller than master's smallest
  later-click `patch` in that session, and no tree click has `noPatch` where master's has a patch. If not met, report
  the tree's `patchLines`, `patchSettle` and the rest of `patch` per click, and stop: the rest is the next cut.
  Read queued, behind, apply and patch, not confirm (a click held behind a camera move's `anchor` poisons every later
  confirm).
- Budget: "Edit speed" row, with this Asia pair in place of its NYC edit_bench.

## What stands between this and 0.1 s (T-4442), per later click on Asia
| Part | tree t6675b | after this landing |
|---|---|---|
| the click's own patch | 130-182 | the rest after the stamps (`patchLines` says) |
| `previewStation` in front | 41-51 | same (idea above) |
| settle pieces, demand's snapshot in front | 0-152 | same: where a click lands |
| apply | 31-46 | same |

## Estimate and builder
- Similar: T-6675 plan 2 (Astra, 62/48 lines, TS only) ran 3.5 worker minutes after a 6.3-minute first run; T-6561
  (Astra, 104/55) 14.6; a tree WASM build is about 8 minutes (b6675c: 456 s); an Asia bench pair about 50 minutes
  with waits (b6675c).
- This: about 10 lines of Rust, 35 of TS, 30 of test: **about 30 minutes** for Astra (codex_agent.py), WASM build
  and game run included, plus the bench pair by a Sonnet builder, **about 50 minutes**.

VERDICT: simplest
