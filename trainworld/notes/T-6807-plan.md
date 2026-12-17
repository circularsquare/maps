# T-6807 plan (rewrite 4): a piece's rails keep their identity when they come out the same

Read-only plan against master, after Step 0 (notes/T-6807-probe.md), Astra's Step 1 and the worker diagnosis (both in
notes/T-6807.md, on the t6807 tree). Nothing run.
Goals: serves Performance 1 ("The wait after an edit grows with what the edit touches, not with the size of the save")
and Performance 2. Makes no goal less true.

**Changed from rewrite 3:** rewrite 3 narrowed the sim's changed set. Step 1 disproved that cause: the end drop's final
Dirty is 7 edges and 13 nodes, and zero lines. The extra time is in the worker, after the sim.

## What is settled

- Browser split (probe, `--dist` builds, NYC, 3 runs): end drop built 865 ms on master against 186 on live 0.4.7.4;
  the `buffers` lap (clockMain.ts `stateSteps` -> map/network.ts `networkSteps`) is 530 ms on the end drop, 62 on the
  middle drop, 33 on live. `apply` is 88 vs 94 (end vs middle): the sim is not the gap.
- Cause (diagnosis, read against master): `clockMain.ts#forget` puts the 7 Dirty edges in `railStale`;
  `clockMain.ts#railLists` widens them with `railPolylines.ts#railReach` (every piece at their end nodes, then on along
  single track) and calls `putRails` for each piece read. `putRails` always stores a new `EdgeRails` object. Every
  reader downstream tests rails by identity, so each widened piece counts as changed: `networkEdges.ts#edgeDiff` (moved)
  -> `#edgePieceDirty` -> `#buildEdges` (`railsGiven` identity fails, piece rebuilt) -> `networkLines.ts#buildLines`
  (every line on a rebuilt piece) -> `lineBands.ts` `record` (`f.rails === rails`) -> `ribbonSlots.ts#ribbonSlots`
  (T-6077's corridor search from `read.changed`). Live has no turnback crossover on this edit, so it never fills
  `railStale`. `lineLists` beside it already keeps a line's rails when `sameBytes` says they are the same.
- The `nEdges 130 / nNodes 172 / nLines 21` counts are `stateRows`' reads (Regions leaves, below); they are filtered by
  `edgeSame`/`nodeSame`/`sameNumbers` and cost about 27 ms of the `state` lap, not the `buffers` lap.

## Simplest model and invariant

**Invariant: `railMerc` holds one `EdgeRails` per piece, and a piece's object is replaced only when the rails the sim
draws for it differ in value. A piece read again and found the same keeps its object.** So identity means "changed"
for every reader below, as it already does for `lineRails` (sameBytes on the key) and `platformLines` (keeps `prev`).

Store once, at the source: the compare goes where the object is made (`putRails`), not into each identity reader.
Comparing in the readers instead would need the same value test in `edgeDiff`, `buildEdges`, `lineBands` `record` and
`ribbonSlots`, four copies of one rule. Narrowing `railReach` is not simpler and not safe: a node's drawn ends do move
its neighbours' rails, so the wide read is right; only reporting the unchanged ones as new is wrong. Track rules: 0 rows
added, 0 removed (a drawing cache in the worker, no rule).

## Build

**Step 1, the split (orchestrator's Claude bench builder, before Astra; about 10 min).** One run on the t6807 tree at
master, on the tree's own Vite (a DEV build, no `--dist`):
`bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --save nyc --only order --steps --no-ledger"`.
The sub-laps are already sent, but only in DEV builds: `clockMain.ts` copies `netLaps`, `netWork` and `bandLaps` into
`cs.timing` as `n.*`, `w.*`, `b.*` before `postState`, and `clockPost.ts#postState` attaches `timing` only under
`import.meta.env.DEV`; edit_bench's `stepDetail` puts it in `stateTiming`. The probe ran `--dist` builds, which is why
it saw none. No code change for this step. Report for the end drop and the middle drop: `n.*` (edges loop, lines bands,
lines slots, lines loop), `w.edges`, `w.lines`, `w.side`, and `b.*`. Stop rule: if the end drop's `w.edges` and
`n.edges*` laps are not above the middle drop's in that same run, the rails cascade is not the cause; stop and report.

**Fix (Astra).**
- `workers/railPolylines.ts#sameRails` (new, beside `PlaneRails`): two rails equal by value, every field:
  `tracks` and `leads` by `sameBytes` per array, `keys` and `order` by `sameNumbers`, `leadBuilt` element by element.
- `workers/clockMain.ts#putRails`: converts as now, then keeps `railMerc`'s old object when `sameRails` says the new
  one is the same.
- `workers/clockMain.ts#railLists`, whole-read branch: replace `railMerc.clear()` with deleting the pieces the read
  did not return, then `putRails` each (as `lineLists`' whole branch does), so a whole read keeps identity too.
- `workers/clockMain.ts#forget` (`all`): drop `railMerc.clear()`; `railStale = null` already forces the whole read,
  which now drops pieces gone. One way to empty it instead of two.

Not changed, on purpose: `railReach` (the read scope is right); `drawnLists`' `edgeMerc` and `edgeSpeedDrawn` (they
cover only the Dirty edges, and `edgeDiff`/`buildEdges` already compare them by bytes); `clockPatch.ts`' own rails read
for tools (it reads the sim directly, not `railMerc`).

## Readers, from a search (master)

| Thing | Owner | Readers, and what this plan does |
|---|---|---|
| `railMerc` | clockMain.ts:74 | :131 `forget(all)` clear (removed); :435 `putRails` set (compares); :442 whole-read clear (becomes delete-missing); :443, :460 `putRails`; :459 delete missing; :465 `edgeRails` out |
| `ClockRender.edgeRails` (protocolState.ts:506, type :486) | clockMain.ts:465 `railLists` | network.ts:224 `edgeDiff(..., r.edgeRails)`, :289 `side.input.rails`; networkEdges.ts:426, :440 identity in `edgeDiff`; :552 `railParts`, :584 `railsGiven`, :593 identity in `buildEdges`, :606-608 tracks/order, :647 kept on the entry; :321-323 `leadStrokes` (leads); networkStations.ts:384 `leadStrokes`; trackWorld.test.ts:23 fixture. None edited: they now see a new object only for a real change |
| `EdgeEntry.railsGiven` / `.rails` | networkEdges.ts `buildEdges` | networkLines.ts:157 `trackOf` (keys); :1011 `lineBands(..., { rails: edgesSeen })` -> lineBands.ts:868-869 `record` identity; ribbonSlots.ts reads `read.changed`. Unchanged |
| `sameRails` (new) | railPolylines.ts | clockMain.ts `putRails` only |

## Deletes

- `railMerc.clear()` in `forget(all)` and in `railLists`' whole branch (replaced by delete-missing plus compare).

## What the player will see

Removing a line's end stop (from the group panel, or clicking off an end stop) shows up faster on big saves: about
530 ms of the 865 ms wait on NYC is the map rebuilding track and lines next to the new turnback crossover that did
not change. Any edit that lays or removes track near busy stations gets the same. Nothing drawn changes.

## Not asked for

None.

## Edit time and derived state

Removes work. Adds a compare per piece read (`railReach`'s pieces, tens on this edit; every piece on a whole read,
which already converts every piece). No scan in a loop over stops, pairs or lines, no cache skipped, no whole-save work
per edit. Derived state: none new; `railMerc` stays the one copy, now with a stated rule for when its objects change.

## Left, not in this landing

- **stateRows' Regions widening** (`stateRows.ts#StateRows.begin`, `regions.ts` `markEdge`/`markNode`/`take`): touched
  records mark whole quadtree leaves, so the end drop reads about 130 edges, 172 nodes and 21 lines for 7, 13 and 1.
  The rows filter unchanged records, so it costs about 27 ms (the `state` lap, 43 vs 16 on the middle drop), about 3%
  of the end drop's wait. Not folded in: other files, and narrowing it means deciding which neighbours a touched record
  can move, a design call. Worth a task only if the end drop is still over after this landing.
- **The shared gap.** Master's middle drop is 276 ms built against live's 172 (`apply` 94 vs 9). The end drop carries
  the same gap, so the 20% goal may still be missed with the cascade gone; that part is not this cause.

## Production files

- `trainworld/app/src/workers/railPolylines.ts#sameRails`
- `trainworld/app/src/workers/clockMain.ts#putRails#railLists#forget`
- No sim change, no docs change (no rule moves). Changelog: "Removing a line's end stop shows up faster", area lines.

Not touched: T-6806's `workers/clockFollowUpOrder.ts#goesAheadRule` and `workers/clockFollowUp.ts#goesAhead`.

## Done command, tests, stop rules

- `npm run check --prefix trainworld/app`, then `node trainworld/checks/gates.mjs --change fix`.
- No new unit test: the compare is a few lines and a slip shows as speed, which the bench below measures.
- One game run (App logic budget) on NYC with `?patch=check`: drop line 1's end stop from the group panel, then undo.
  It must show no `check:` errors in the console (clockMain.ts builds the whole network beside the patched one in that
  mode and `netForPost` compares them), and the turnback crossover drawn as before the change.
- Bench builder, after Astra: build the tree with `perf_bench.mjs build <tree folder>`, then one
  `edit_bench --save nyc --only order --steps --dist <tree dist>` and one on live's `v0474-bench` dist, same session,
  both under `bench_hold.ps1 -Cores 4`. Stop rule: the end drop's built time within 20% of live's in that session, and
  its `buffers` (stateMs[1]) within 20% of the tree's own middle drop. If `buffers` is met and the end drop is not, the
  rest is the shared gap: the task stays open with that as its Goal. If `buffers` is not met, report the Step 1 laps
  against a DEV re-run's; no further fix in this landing.

## Estimate and builder

About 35 min of agents: 10 for Step 1 (bench builder, Claude, it holds cores), 15 for Astra (two small edits,
typecheck, gates, one `?patch=check` game run; Astra's edit-speed fixes T-6804 and T-6816 took 8 min each), 10 for the
closing bench runs. Builder for the change: Astra (app code, no track rule).

## Shared with the sibling tasks

- **T-6806 (station built, 3x): likely shared.** Placing a station on track dirties its pieces, and `railReach` widens
  them the same way; its planner should read `w.edges` and `n.*` in a DEV `--steps` run.
- **T-6804 (undo after a stop click, buffers +62):** undo of an end drop takes the crossover back, so it fills
  `railStale` and shares this cause; a middle-drop undo does not.

VERDICT: simplest (compare once where the rails object is made, as `lineLists` already does; every identity reader
downstream then means "changed").
