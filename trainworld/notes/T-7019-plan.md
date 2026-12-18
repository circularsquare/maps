# T-7019 plan: the Lines tab mounts a whole new list when a pan ends in another place

Written 12-18 by p7019 against master 45564deb6. Read: notes/T-7011.md and its trace
(`artifacts/trainworld/scratch/t7011/trace-l3.json`, the 163 ms frame at t=126522), the code below, MapLibre's
`handler_manager.ts`, `handler/mouse.ts`, `camera.ts`. Nothing run. Paths under `trainworld/app/src/` unless named.

## Goals check
No goal made less true. No refusal, rollback or undo (Track 4, Track 9 untouched). Performance 1 and 3 get truer
(a pan's cost stops growing with the lines in the save). Track rules: none touched; rows added 0, removed 0.

## The cause, from the code
The mousedown changes nothing itself. It ends the previous stroke's glide, and the glide's end changes the place:
1. MapLibre's mouse pan handler is `activateOnStart` (`generateMousePanHandler`), so on mousedown `HandlerManager.handleEvent`
   sees an active handler and calls `camera.stop(true)`. If the last stroke's inertia ease is still running (the probe
   waits 400 ms between strokes; a slow frame stretches the glide), `_stop` runs `_afterEase`, which fires `moveend`
   synchronously inside the mousedown.
2. map/zoneFocus.ts `startZoneFocus` `place` (on `moveend`) sets `viewCentre`, `activeCity`, `viewedZone` in one batch.
3. ui/LinesTab.tsx `LinesTab` lists `scopedLists(...)` (game/listScope.ts), whose zone is `scopeZone()`: the viewed place,
   or **the whole world** when the place has no lines or is unmodelled (T-827). Strokes north of Tokyo cross zones
   with and without her lines, so one moveend flips the list between a place and all 280 lines.
4. Every row of the new list mounts in that task: Preact's diff 60 ms (createElementNS, `Chip`, `bulletTextSoon`),
   then each new `GroupPill`'s layout effect queues `flushPills`, whose one batched read forces style and layout of
   all the new rows (43 ms self, fl=57). Without a pending glide the same work lands on the glide's last frame instead.

So the Lines tab's data does change; what is wrong is that a change of place mounts the whole list in one task.
Why it showed only in the dev trace: none of bspeed3's four production Asia runs has a mousedown LoAF (it needs a
glide still running at the press and a scope flip in the same stroke). The Stations tab has the same path but
already draws 80 rows at first (T-1200); its grown limit is never reset, so it has the same fault once scrolled.

## Step 1 (first 15 min, before any edit): confirm
- Copy `artifacts/trainworld/scratch/t7011/trace_l3.mjs` to `artifacts/trainworld/scratch/t7019/` (own profile folder),
  drop the CDP trace and profiler, keep the LoAF observer and the 8 strokes. Add in-page: a capture `mousedown`
  listener on window noting the Lines rows (`#dock .lines-box ul.rows > li`) and the scope (`scopeZone()` by a dev
  import of game/listScope.ts, or the ScopeToggle's label), a `moveend` listener flagging one inside the press, and
  the same reads a task later. Before the strokes, record the whole-world row names (scope set to world, pane
  scrolled to the end) for step 4.
- Stop rule: build if a moveend inside a press, or any moveend, changed the scope and mounted more rows than the
  Stations tab's first batch (80). If no scope change mounts more than that, land nothing, report what the long
  mousedown frame rendered instead, and the task stays open.

## Simplest model and invariant
**A list tab mounts at most one batch of rows per task: the first 80 when its scope (place or world) changes, 160
more each time its end comes within 400 px of view.** It is T-1200's rule for the Stations tab, made one shared
piece for both tabs, with the batch keyed to the scope so a pan never mounts a grown list at once.

Why nothing simpler works:
- Not re-rendering on the moveend is wrong: the place really changed, and the list must follow it.
- Applying the scope a task later (as `listWorld` does) moves the same 100 ms, it does not shrink it.
- Measuring one `GroupPill` per text and reusing the offset skips the per-pill read, but the offset depends on where
  the zoomed dock puts each pill (T-1835's 1-2 px), and the forced layout is mostly the new rows' style, not the pills.
- Keeping every row mounted and hiding the out-of-place ones costs the whole save's rows on every tab open.
`flushPills` stays: it is already one write-read-write pass (T-1211) and now covers at most one batch.

## Changes
- ui/listParts.tsx: `MoreRows`, `ROWS_FIRST`, `ROWS_MORE` move here from StationsTab.tsx. New `useRowLimit(scope)`: one
  state holding the limit and the scope it was grown for; read as the first batch when the scope differs; `more`
  grows it by `ROWS_MORE`.
- ui/StationsTab.tsx `StationsTab`: `useRowLimit(sc.zone)` replaces its `limit` state (called before the early return).
- ui/LinesTab.tsx `LinesTab`: `useRowLimit(sc.zone)` (before the early return). The list renders
  `getRowList().slice(0, limit)` (each row by its `line` or its group, at `depth`) and `MoreRows` after it when rows
  are left. `groupRows` becomes `groupRow`, the group's own `li` only (keyed `"g:" + g`); its members come from
  `rowsOf`, which the drag code already uses, so the drawn rows and the drop maths share one order.
- docs/ui-inspectors.md: the T-1200 sentence moves from the Stations tab to "Scope and Near" as a rule of both tabs,
  with "a change of scope starts again at the first 80" [T-7019].

## Readers, from a search (owner after the change)
- `MoreRows`, `ROWS_FIRST`, `ROWS_MORE` (owner listParts.tsx): StationsTab.tsx:141, :144, :263, :368; LinesTab new.
  CSS `.rows.pick > li.rows-more` style.css:824 (already generic).
- The Stations `limit` (owner `useRowLimit`): StationsTab.tsx:263, :362, :368.
- Row order `rowsOf` / `getRowList` (owner LinesTab `rowsOf`): LinesTab.tsx:587, :591, :595 (`dropAt`), :606
  (`gapOf`), :736 (drop marks); render now too (replacing :790, :833).
- `groupRows` / `lineRow`: LinesTab.tsx:754, :766, :790, :833.
- `sc.zone` (owner listScope.ts `scopedLists`): LinesTab.tsx:324, :509; StationsTab.tsx:376.
- DOM readers of Lines rows: ripple.ts:60 (first row only); checks/lib/actions.mjs:320 (row by name; test saves have
  under 80 rows); drag `follow` (`[data-drop]` under the pointer, only drawn rows can be under it).
- docs/ui-inspectors.md:896-897 (moves), :197-208 (gains it).

## Deletes
- StationsTab.tsx: its `MoreRows`, `ROWS_FIRST`, `ROWS_MORE` and `limit` state.
- LinesTab.tsx: the recursive `groupRows` render (the Fragment holding a group's members); the second copy of the row
  order goes with it.

## What the player will see
On a big save, a pan that ends in another place, or over the sea, no longer hitches while the Lines tab swaps its
list. A long Lines list draws its first 80 rows and the rest as it scrolls, as the Stations tab does; a scrolled
Stations list starts again at its top 80 after the view moves to another place. No new text; a changelog item only
if the bench shows the frame gone.

## Not asked for
- Coming back to the Lines or Stations tab deep in a long list now lands near row 80 (the scroll kept per tab, T-215,
  can only reach drawn rows; the Stations tab already does this). Keep it, or draw enough rows to reach the old spot,
  at the cost of one long frame on that tab click? I'd keep it.
- Idea: over a place with no lines, keep listing the last place that had lines instead of the whole world (T-827
  changes; fewer swaps while panning). Her call.

## Edit time
No whole-world scan inside a loop over stops, pairs or lines; no cache skipped. Fewer rows render per edit or pan.
The sorts and filters still run over every listed line, as now.

## Derived state
The limit and the scope it belongs to, stored together and compared on read; nothing to keep in sync.

## Production files
- `trainworld/app/src/ui/listParts.tsx#MoreRows#ROWS_FIRST#ROWS_MORE#useRowLimit`
- `trainworld/app/src/ui/StationsTab.tsx#StationsTab#MoreRows#ROWS_FIRST#ROWS_MORE`
- `trainworld/app/src/ui/LinesTab.tsx#LinesTab`
- `trainworld/docs/ui-inspectors.md`
Overlap: no task tree touches these (t5900 is the 0.4.7.4 release branch). GroupPill.tsx unchanged.

## Done command, check, stop rule
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- No unit test (a render rule a game run shows at once).
- Step 4, the step 1 probe again on the tree: every scope change mounts at most 80 rows; scrolled to the end, the
  whole-world row names equal step 1's, in order.
- The App-logic game run, her Leeds save (`trainsworld-leeds-day-8.save`, docs/test-scenes.md): a group opens and
  closes, a line dragged onto a group's row joins it, the first row's ripple still shows.
- Bench (the orchestrator's, bspeed3 pattern: pan-z10-clock on Asia and Leeds, master then tree, two runs each, one
  `bench_hold.ps1 -Cores 4`). Stop rule: in that run, no frame over 50 ms whose profile holds `LinesTab` rows or
  `flushPills` in either tree run while master shows one; every other owner's count and worst no worse than master's
  (twice as bad goes to Anita at once). If master shows none there (as in bspeed3), steps 1 and 4 decide: the
  probe's long mousedown frame gone on the tree while master's run had it. Otherwise `finish --left` naming what is
  still over 50 ms in that frame.
- Budget: App logic, plus the two short Asia probes (the trace step's kind, as T-6946 plan 2 L3).

## Estimate and builder
About 55 min, Gemini Neon: 15 the confirm, 25 the change (about 60 lines added, 45 removed, close to T-6970's
55/37 and T-6976's 114/83 at 12 min of Sonnet), 15 the probe again and the Leeds run.

VERDICT: simplest
