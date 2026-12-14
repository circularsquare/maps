# T-6440 plan: a click picks track through stations

**Orchestrator calls 12-13 (orch 18):** old-save stations that couldn't fold into their track on load (a ramp at the
station, or a line turning back there) keep stopping a click; not carried through (rare, legacy). Her 12-13
answers: "for now we can just have lcicking pick through stations. dont keep a way to do it" (no Alt+click, no
Between stations choice) and "no single click should not carry on" (plain piece joins stay a double click). Lands
before T-6441.

Written against master 768f90983 by a read-only planner. Paths are under `trainworld/app/src/` unless they start
otherwise. Nothing here was run.

## Why it breaks at station middles (the cause)
- **Not storage.** Since anchors (T-4037), a station sits on its piece without cutting it: the piece runs junction to
  junction past it, and old saves have their station nodes joined into anchors on load (T-3961, `legacy::station_merge`).
- **The selection walk cuts on purpose.** T-4518 + T-4608 (fee418624, 11-28) made a plain click pick "the part between
  the stations either side", cut at each anchor's middle (`TrackApi::part_at` / `part_marks`, then
  `game/blueprintPick.ts#clickPick` stores `parts` on the pick). Its basis is her 11-27 yes, "a click still picks between
  two stations" (notes/T-4518.md), so a level change, retype or single/double could still take one stretch between
  stations, as split stations allowed. The middle is where the old station node sat.
- **Why it reads as "now":** T-5748 (6fe8bdbc9, 12-07) made plain selecting fade everything outside the pick, so the
  cut at each station became a visible bright/dim edge.
- Her 12-13 question reverses the 11-27 yes; this plan follows the newer words and says so in DECISIONS.

## Simplest model and invariant
- **Invariant: a pick holds whole pieces only.** No pick (click, second click, double click, Shift+click, box) stores
  a sub-piece range, so stations never bound a pick. The only sub-piece ranges are the Delete tool's, made per click
  from the anchors (`map/toolDelete.ts#partsOf`) and never stored in a pick.
- This deletes derived state as well as the cut: a pick's part numbers were only good in the network they were read
  in, so every edit re-read them (`partsAgain` in the pick effect) and every edit waited for them (`pickNow`).
- Nothing simpler: storage already holds each track once, start to end. A "carry the part on through stations" rule
  would keep the derived parts and their repair loop.
- **Lie kept:** in an older save, a station the load could not join into an anchor (a ramp at the station, a line
  turning back there; T-3961's refusals) is still a node, so a click still stops there, as at any junction. Count
  unknown; see "Not asked for".

## Changes (one landing)
1. **Pick (`game/blueprintPick.ts`)**
   - `BpPicked` loses `parts`. `clickPick` becomes a plain set (or callers set `bpPicked` directly; one helper either way).
   - Delete `growPick`, `pickAfterCut`, `pickNow` with `reading`/`whileReading`, `partsIn`, `unionParts`, `partsJoined`.
     `addPath` becomes `unionPicked` of the way (keep the name if callers read better).
   - `onlyOneKind`, `unionPicked`, `withoutPicked`, the pick effect: drop the parts carry and the re-read.
   - `pickedState`: length is the piece's length (no `lengthOf` by part).
   - `levelPicked`, `kindPicked`, `tracksPicked`, `removePicked`: read `bpPicked.peek()`, send whole pieces.
   - `removePieces`, `removeTracks`: `parts` is the Delete tool's `number[]` only; the `PickPart` branch goes
     (no `rawParts`/`pickParts` split, no `byEdge`). Their behaviour for the Delete tool must not change.
2. **Pointer rule (`map/trackPick.ts`)**: `TrackPick` loses `parts`; delete `offPart`; `traceAt`, `clickTracks`,
   `narrowsAt` lose their `offPart` clause (a second click on the whole pick narrows to one track, as on a piece with
   no stations today).
3. **Callers**: `main.ts#selectAt` (`was` without parts; the click sets the pick); `map/blueprintBox.ts` (the click's
   `before`, `shiftAdd` without `growPick`, `refreshHighlight` without the parts spans and `gapsOf`; `spanOf` stays if
   the quote's ramp-beyond drawing still uses it); `game/rebuild.ts` (`RebuildTarget` without parts, `rebuildPieces`
   without `pickNow`/`pickAfterCut`); `game/remove.ts#lineEffects` (`parts` is `number[]`).
4. **`game/pickParts.ts`**: deleted. `WHOLE_PIECE` is imported from `workers/protocolEdits` by its two other readers.
5. **Worker plumbing now unused** (same landing; if the run is long, this step alone may be filed as code health):
   the `partsAt` query (`workers/clockEdits.ts#partsAtAnswer`, `clockQueries.ts`, `protocolEdits.ts`); `cutPick`,
   `pickChanged`'s `picked` and the `picked` answer field (`clockEdits.ts`, `clockClient.ts`, `protocolState.ts`);
   `parts?` on the edgesLevel, edgesKind, edgesTracks, rebuild ops and the rebuildQuote query, which then call the
   sim's whole-piece exports (`set_edges_level/kind/tracks`, `rebuild_pieces`, `rebuild_quote`); the quote's `cuts`
   rows (`clockEdits.ts#rebuildQuoteAnswer`, `game/rebuild.ts` `cuts`/`Stretch`, `blueprintBox.ts#quotedLine` and the
   beyond drawing's cut lookup). `parts` on removePieces, deleteTracks, removal and removalSpans stay (Delete tool).
6. **Sim: no change.** The `*_parts` exports, `part_at`, `part_marks`, `last_cuts`, `last_cut_pick` stay for the
   Delete tool's windows and the Rust tests (rebuild_tests, double_tests). Dropping the unused level/kind/tracks/rebuild
   part exports is a separate code-health task (sim + tests), named in the report.
7. **Docs**: docs/track-and-service.md "Picking between stations": the sim rule stays; the app paragraph says a click
   picks whole pieces and only the Delete tool names parts. docs/ui-map.md "Picked" (drop "or its parts between
   stations"). docs/ui-building.md Runs/click lines if they mention parts. DECISIONS.md Track: 12-13 entry with her
   words, replacing T-4518's 11-27 "a click still picks between two stations" for the app. No track-rules row (a UI
   rule, ui-building.md owns it).
8. **Changelog**: one item, area building, `--fix`: clicking track picks it through stations out to its ends.

## Readers (from grep; one owner: `game/blueprintPick.ts` for the pick, `map/trackPick.ts` for the pointer rule)
| What | Readers |
|---|---|
| `BpPicked.parts` | blueprintPick.ts:42, :46, :71, :78-84, :145, :193, :199, :219-230, :254, :528, :622, :648, :665, :676-677, :783, :792-795; main.ts:715; blueprintBox.ts:300, :559; rebuild.ts:67, :71 |
| `PickPart` / pickParts.ts | blueprintPick.ts:25; rebuild.ts:11; remove.ts:18, :135-140; blueprintBox.ts:20, :62; trackPick.ts:8, :121 |
| `WHOLE_PIECE` (from pickParts) | toolDelete.ts:6, :325; pieceAhead.ts:18, :21; blueprintPick.ts:731, :742 |
| `clickPick` | main.ts:732; blueprintBox.ts:563 |
| `growPick` | blueprintBox.ts:590 |
| `pickNow` | blueprintPick.ts:619, :646, :663, :673; rebuild.ts:209 |
| `pickAfterCut` / `picked` answer | blueprintPick.ts:623, :649, :666; rebuild.ts:245; clockEdits.ts:57, :60, :64-66, :229; clockClient.ts:159, :1353; protocolState.ts:760 |
| `offPart` | trackPick.ts:137, :150, :163; blueprintPick.ts:79 |
| `partsAt` query | pickParts.ts:36; clockQueries.ts:76; clockEdits.ts:785; protocolEdits.ts:627 |
| quote `cuts` | rebuild.ts:53, :86-88, :103, :180-181, :236; blueprintBox.ts:88-90, :344, :355; clockEdits.ts:769 |
| ops' `parts?` (level, kind, tracks, rebuild, quote) | protocolEdits.ts:110, :113, :118, :122, :629; clockEdits.ts:222-229, :768 |
| Delete tool (must not change) | toolDelete.ts#partsOf, #removalAt, #showRemoval, #deleteClick, #wholeAt (calls `pickAt`, unchanged) |

## Deletes
- `game/pickParts.ts` (whole file).
- blueprintPick.ts: `growPick`, `pickAfterCut`, `pickNow`, `reading`, `whileReading`, `partsIn`, `unionParts`,
  `partsJoined`, the `PickPart` branches of `removePieces`/`removeTracks`, the parts re-read in the pick effect.
- trackPick.ts: `offPart`, `TrackPick.parts`.
- blueprintBox.ts: `gapsOf`, the parts spans in `refreshHighlight`, the `growPick` call; with step 5, `quotedLine`'s cut branch.
- Worker (step 5): `partsAtAnswer`, the `partsAt` query, `cutPick`, the `picked` field, the quote's `cuts` rows, `parts?` on five ops.

## What the player will see
Clicking track, in plain selecting or the Select tool, picks the whole piece there (every track of a bundle, as
now) out to its junctions or track ends, through any stations on it, instead of stopping at each station's middle.
The bright track in plain selecting runs through the stations. A second click still narrows to one track; double
click and Shift+click work as now, except Shift+click on a picked piece no longer grows it station by station (it
takes the piece out, as on a piece with no stations). Raise or lower, track type, single or double, Rebuild and
Remove on a clicked pick now take the whole piece: stations on it change level with it, and Remove leaves those
stations with their platforms, as a double-click Remove does today (T-6441 then removes them). The Delete tool is
unchanged: it still stops at a station's start. One thing goes: there is no longer a way to pick only the stretch
between two stations, so raising just that stretch (a viaduct between two stops) can't be done by picking.

## Not asked for
- Picking only the stretch between two stations goes away with this. Is that fine, or do you want a way to pick it
  back? Ideas: Alt+click picks the stretch between stations; or a third Select bar choice beside All and One,
  "Between stations". Nothing built until you say.
- In older saves, a station the load couldn't fold into its track (a ramp at the station, or a line turning back
  there) still ends a piece, so a click stops there. Leave it (saves are a nicety), or carry clicks through those?
- Your principle, one track from its real start to its real end, would also say a click carries on where two pieces
  meet with nothing branching (a speed limit or track type change). Want that too? Today only a double click does it.

## Edit time
Faster, nothing added: a track click no longer waits on a worker query (`partsAt`), and every world change while a
part was picked no longer re-reads the parts. No new scan of the world.

## Derived state
Removes one: the pick's part numbers, re-read after every edit. Nothing new to keep in sync.

## Overlap with T-6441 (deleting track deletes its stations)
- Shared: `game/blueprintPick.ts#removePicked#removePieces#removeTracks`, `game/remove.ts#lineEffects`; T-6441 will
  likely also edit the sim's removal (`sim/src/track/wasm/links.rs` `delete_parts`, `removal_ops`), which T-6440 doesn't touch.
- Order: **T-6440 first**, then T-6441 rebased on it. After T-6440 a selection never holds a part, so T-6441's rule is
  simple: Remove of a pick takes the stations on its pieces; parts come only from the Delete tool, which keeps them.
  T-6441 first would have to decide what a pick cut at a station does. Not in parallel trees (same three functions).
- T-6440 keeps what the Delete tool removes: it doesn't edit toolDelete.ts, and `pickAt` (its `wholeAt`) is unchanged.

## Production files
- `trainworld/app/src/game/blueprintPick.ts#BpPicked#clickPick#growPick#pickAfterCut#pickNow#whileReading#partsIn#onlyOneKind#unionPicked#unionParts#addPath#partsJoined#withoutPicked#pickedState#levelPicked#kindPicked#tracksPicked#removePicked#removePieces#removeTracks`
  plus the pick effect (unnamed, after `removeTracks`)
- `trainworld/app/src/game/pickParts.ts#*` (deleted)
- `trainworld/app/src/map/trackPick.ts#TrackPick#offPart#traceAt#clickTracks#narrowsAt`
- `trainworld/app/src/main.ts#selectAt`
- `trainworld/app/src/map/blueprintBox.ts#gapsOf#quotedLine#refreshHighlight#shiftAdd` plus the click handler at
  "T-3950: track by the shared rule" (unnamed method body) and the beyond drawing
- `trainworld/app/src/game/rebuild.ts#RebuildQuote#Stretch#RebuildTarget#opOf#fetchRebuildQuote#quoteLength#rebuildPieces`
- `trainworld/app/src/game/remove.ts#lineEffects`
- `trainworld/app/src/map/toolDelete.ts` and `trainworld/app/src/game/pieceAhead.ts`: import line only (`WHOLE_PIECE`)
- `trainworld/app/src/workers/clockEdits.ts#Applied#cutPick#pickChanged#partsAtAnswer#rebuildQuoteAnswer` plus the
  edgesLevel/edgesKind/edgesTracks/rebuild cases
- `trainworld/app/src/workers/clockQueries.ts`, `workers/protocolEdits.ts`, `workers/protocolState.ts`, `workers/clockClient.ts` (fields only)
- `trainworld/docs/track-and-service.md`, `trainworld/docs/ui-map.md`, `trainworld/docs/ui-building.md`, `trainworld/DECISIONS.md`

## Done command and checks (budget: App logic, typecheck + 1 game run, no benchmarks)
- `npm run check --prefix trainworld/app`
- One game run (`node trainworld/checks/play.mjs`) on her save `artifacts/trainworld/scratch/orchestrator/fetched/niigata-day-26.save`
  (her 14-platform station, T-6438's case): `act.pickTrack` on the bundle beside a station's platforms in plain
  selecting; the pick read (`checks/lib/reads.mjs` bpPicked read) must show whole pieces running past the station and
  no `parts`; then the Delete tool hovered on the same spot must still show red stopping at the station (one screenshot).
- `node trainworld/checks/gates.mjs --change fix`
- No Rust change, no WASM build, no unit test (no rule here likely to break again that a typecheck won't catch).

## Estimate and builder
- Similar: T-6107 (dead part-built model, +107/-263) 40 min launch to land; T-5748 (pick drawing, +176/-78).
  This is about +40/-300 lines of TypeScript, no Rust: **45-60 min**, steps 1-4 about 30 of them.
- Builder: Astra (codex_agent.py), app-only work.

VERDICT: simplest
