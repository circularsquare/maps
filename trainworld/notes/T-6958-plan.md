# T-6958 plan: every edge points map iterates in id order

Written 12-18 against master fa40d50c8 (T-6949 landed). Paths are under `trainworld/app/src/` unless they start
otherwise. Read-only planning; nothing here was run.

## Can a player see a wrong pick today?
**No pick misses.** `edgesIn` (map/snapIndex.ts) still returns every edge near the point when the base is out of id
order. It merges the laid-over edges in by id, and that only puts them at the wrong place in the list. It drops
nothing, since `gone` is a set of ids and each edge's segments stay together. What changes is the **order** of
the candidates, and order decides only exact ties (the first one found wins):
- trackSnap.ts `snapAt`: a stable sort on equal distance;
- toolDelete.ts's node fallback: `d < bd`.

Exact ties happen where two pieces share a point (their common node). In the short window between a click edit
and the next drawn network, the laid grid can put the edited piece before or after where a full scan would. Both
are equally near, so the player can't tell. **Only the dev check fires.** Both of its lines are this
order: "edges not in ascending ids", and on NYC (T-4463) also "differs from one built whole", because that check
compares the two lists as strings.

**The real costs are hidden ones, on any save with a blueprint piece whose id is below a built one**
(lay blueprint, then build later track: common):
1. `mergeNet`'s `ordered` guard fails on every patched network (its `edgeIds` come from `trackOrder`, built
   first). So no `edgeStep` is set, main.ts's `carryEdgeGrid` does nothing, and the first pointer query after each
   network builds the edge grid whole. That was 49 ms on NYC (T-5856), a hitch on the first hover after each edit.
   T-4284's laid grid never happens for these players.
2. The worker re-lays the whole `edgePts` map in drawing order on every edit whose rows changed
   (networkEdges.ts `buildEdges`). That is O(all edges) per edit.
3. The dev-check noise stops workers: T-6949 halted on it.

## Simplest model and invariant
- **Invariant: every `edgePts` map (worker build, posted patch, click view) iterates in ascending edge id.
  Drawing order is `trackOrder` alone (`drawOrder`).**
- **One owner for each order.**
  - **Id order:** a single helper, `patchEdgeMap(base, set, gone)` in map/networkTypes.ts beside `DrawMap`,
    generic over the point array type. It returns `base` when nothing changed. Otherwise it returns a new map:
    gone ids deleted, changed ids set in place, new ids appended when all of them are above `base`'s last id,
    else merged in by id. It keeps the per-map last-id cache.
    - This is clickMap.ts `rebuild`'s two branches and its `lastIds`/`lastId`, moved, not new logic.
    - Both the worker's incremental build and the click view call it.
  - **Drawing order:** `drawOrder` → `trackOrder` already owns it for strokes (network.ts `networkFromState`,
    `trackAheadOf`; networkLines.ts) and ramps. The station tool's blueprint-first preference (T-695) is explicit in
    stationSnap.ts `orderOverlapping` (its rank has a built bit), so nothing reads drawing order off `edgePts`.
- **Why nothing simpler works:**
  - Sorting at the grid (`segsOf`, or in `clickMap.rebuild`) fixes the check but leaves cost 1: `mergeNet`
    still sees `edgeIds` out of order, and the grid is still built whole after every network.
  - Keeping drawing order and dropping the grid's id merge would need a second order map to merge by.
  - `s.edges` already ascends (clockSnapshot.ts `patchRows` inserts by id; `headAscends`), so a whole build is in id
    order by walking it once.
- **Track rules:** adds 0 rows and removes 0. No track rule is touched.

## Changes
- **map/networkTypes.ts:** add `patchEdgeMap` (above). Fix the `edgePts` field doc: "ascending by id"; the
  `NetPatch.edgeIds` doc then says ascending ids.
- **map/networkEdges.ts `buildEdges`:**
  - **Whole build:** one pass over `s.edges` in their own order. Each pass sets the piece, `edgesSeen`, `edgePts`,
    `fullDraw` and `splitEdge`. Then `ramps` is gathered over `trackOrder`, as the incremental path already does. The
    two-pass "built, then blueprint" loop goes. Its T-695 comment moves to `drawOrder`, which already says it.
  - **Incremental (`dirty && kept0`):** collect the dirty ids whose `c.pts` differ, plus `diff.removed` ids, and
    call `patchEdgeMap` once. The `reorder` special case for `edgePts` and the re-lay over `trackOrder` go.
    `trackOrder` and `ramps` stay as they are. `ptsFrom` stays (ids `[...dirty]`).
- **map/network.ts `networkFromState`:** `patch.edgeIds` comes from the `edgePts` keys, not `trackOrder`.
- **map/clickMap.ts `rebuild`:** calls `patchEdgeMap`. The inline merge, `lastIds` and `lastId` go. Its
  `carryEdgeGrid(..., moved)` call is unchanged and is now correct by construction.
- **map/networkEval.ts `mergeNet`:** no logic change. Its `ordered` guard now passes. Its comment "both ascend, the
  model's order" becomes true.
- **map/snapIndex.ts:** no logic change. `checkEdgeGrid`'s ascending check stays as the guard that names the
  invariant.

## Readers, from a search (each with its one owner)
| What | Reader | Owner after |
|---|---|---|
| `edgePts` order made | networkEdges.ts:713-716 (re-lay over trackOrder), :741-746 (whole, two passes) | `patchEdgeMap` / one pass over `s.edges` |
| `edgePts` order made | clickMap.ts:127-147 (`rebuild`) | `patchEdgeMap` |
| `edgePts` order made | networkEval.ts:45-58, :85 (`mergeNet` from `p.edgeIds`) | network.ts:346 edgeIds = `edgePts` keys |
| order kept | network.ts:159 `localEdges` (posted whole, in map order) | unchanged |
| order assumed ascending | snapIndex.ts:279 `segsOf([...n.edgePts])`, :318-327 `edgesIn` merge, :345 check | invariant |
| order assumed ascending | networkEval.ts:47 (`gone` walk), :96 (`ordered` → `edgeStep`) | invariant |
| order compared | clockPost.ts:339 `checkNet` (key order, cached vs from scratch) | both id order |
| tie order only | trackSnap.ts:116, toolDelete.ts:120-122, toolMarks.ts:98, lineTool.ts:125, stationNames.ts:44 | invariant |
| order-free (by id) | snapIndex.ts:229 `wholePad`, buildingNet.ts:91, facilityPlace.ts:267, clockPost.ts:41-54, :108 (diagram), clockWordStations.ts:17 | n/a |
| drawing order | network.ts:295, :346 (today), :465; networkEdges.ts:709-711, :727-728; networkLines.ts:1454-1464 | `drawOrder` → `trackOrder` |

## Deletes
- networkEdges.ts `buildEdges`: the `for (const built of [true, false])` two-pass whole loop; the `reorder` guard on
  `ownPts().set`; the "in drawing order, as a whole build makes it" re-lay of `edgePts`, and its same-order branch.
- clickMap.ts: `lastIds`, `lastId`, and `rebuild`'s two-branch map build (moved into `patchEdgeMap`).

## What the player will see
Nothing different on screen. On saves with blueprint track, the first hover after each edit stops building the
edge grid whole (49 ms on NYC). The worker stops re-laying every edge's points on edits that change rows. Exact
ties between pieces meeting at one point now go to the lower id instead of the built piece first. That happens
only in the delete tool's node fallback and the track snap's equal distances, both reached only when the drawn-track
pick misses. Both pieces are equally under the pointer. No player text and no changelog item: it's internal, with a
speedup too small and too intermittent to describe.

## Not asked for
None.

## Edit time
No whole-world scan is added in a loop. Per edit, the worker goes from O(all edges) when rows change to
O(changed). The one exception is an undo bringing back an id below the last, which `patchEdgeMap` merges in one
pass, as `rebuild` already does. The page gets its laid edge grid back. A whole build does one pass over `s.edges`
instead of two, plus a `trackOrder` pass for ramps.

## Derived state
None added. `trackOrder` and `edgePts` order were two copies of one choice, and now they are two separate things,
each with one owner. `lastId`'s per-map cache moves with the helper. It is keyed by map identity, and maps are never
changed after they are made (the `ptsFrom` rule).

## Goals
No refusal, rollback or undo is added. Performance goals get a little truer. Nothing gets worse.

## Production files
- trainworld/app/src/map/networkTypes.ts#patchEdgeMap#NetworkBuffers#NetPatch
- trainworld/app/src/map/networkEdges.ts#buildEdges#drawOrder
- trainworld/app/src/map/network.ts#networkFromState
- trainworld/app/src/map/clickMap.ts#rebuild#lastId#lastIds
- trainworld/app/src/map/networkEval.ts#mergeNet (comment only)

## Done command, fixture, tests
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- **One game run** (App logic row) on the worker's own Vite, with `?patch=check`, on `T-007-real-nyc.save`. T-4463
  saw both T-4284 lines on master with it. Use the player's path through `checks/lib/play.mjs`: lay one built track
  segment, then delete it, then undo. Read the console after each step.
  - **Stop rule:** zero "T-4284 check" lines, zero "T-1029" `edgePts` mismatches, and zero "T-4291 check" lines.
    If NYC turns out to have no blueprint below a built id, first lay a blueprint segment, then a built one
    elsewhere, so the order differs as it does on players' saves.
  - Report one `timed` figure: `grid.edges` on the hover after the edit, against T-5856's 49 ms whole build.
- **No new unit test.** The ?patch=check lines (T-4284, T-1029) are the standing guard, and they name the invariant.
- **Goal rewrite for the orchestrator:** the task's "hover picks near blueprint track find it" is already true.
  Suggested Goal: "No 'edges not in ascending ids' error after any edit, and the edge grid follows each edit by what
  changed on saves with blueprint track."

## Estimate and builder
- **Builder: Astra** (app code, edit-speed line).
- Similar finished Astra "App logic" edit-speed runs took 3-21 min, most 6-13 (agent-tokens.jsonl: T-6772 10.6 min
  at +58/-42 lines, T-6763 21.4, T-6781 12.4). This one is about +50/-60 lines in 5 files, plus one play.mjs
  run on NYC: **about 25-30 min**.
- Check open trees for networkEdges.ts and clickMap.ts before launch. T-6772 (landed) touched the street-snap
  ghost, not these.

VERDICT: simplest
