# T-7169 plan: a busway lists the bus lines that run on it

Written against master 8bbdbe994. Paths are under `trainworld/` unless they start with `sim/` or `app/` (also under it). Nothing here was run.

## The report and the cause
- Report 1797610115-40fb9366 (Chengdu, beta, zh-Hans). Player text, translated: "I assigned a bus line to the busway, but selecting the busway says no line passes here." Picture: `C:\Users\anita\projects\maps\artifacts\trainworld\feedback\1797610115-40fb9366-1.webp`. A constructed busway (no Blueprint tag) is selected, a BRT station (Funan Xinqu) stands beside it, "Lines passing here" is empty and shows the **+**. No save or diagnostics came with it.
- **Cause: the list can never show a bus line.** The track panel's list is `TrackEdge.lines` (TrackInspector.tsx `linesOn`). Its only producer, `clockSnapshot.ts` `lineEdgesOf`, reads a line row's rail `path` and its way back. A bus line's `path` is always empty (protocolState.ts `ClockLine.bus` doc), so no busway ever lists any bus line, whether or not the bus runs on it.
- The sim already knows which busways a bus line runs on: `Network::bus_busways` (sim/src/track/net/paths.rs), the pieces its route's `K_BUSWAY` stretches lie along. It decides when the line is constructed (R56, `line_constructed_with`) and what its Construct builds (`line_parts`, wasm/links.rs). The app is simply never told.
- **The other reading (the router took the road beside the busway)** can't be ruled in or out without the save. The router does take busways (busRoads.ts `withBusways`, busway weight `BUSWAY`, marks `K_BUSWAY`), so a route drawn over the busway gets marked. Either way the list is empty today, so the list fix comes first. The game run below checks that a route drawn along a busway with the bus tool carries the marks. If it doesn't, the builder stops and reports it as its own finding.
- T-6411 (a constructed bus line on a planned busway) is untouched. Planned busways list their bus lines here too, the way planned rail track lists its rail lines.

## Simplest model and invariant
- **Invariant: a piece lists exactly the lines that use it: a rail line's path and way back, and a bus line's busways as `Network::bus_busways` gives them.** One owner per line (the sim), one producer of the list (`lineEdgesOf`). Every reader of `TrackEdge.lines` (panel, hover, N key, colour pick) gets the bus lines with no change of its own.
- The bus row stores its busways once (`ClockBus.busways`, read from the sim with the rest of the row). Nothing is derived in the app from geometry: a second copy of `route_busways` in TypeScript would be the hand-synced copy CLAUDE.md forbids.
- **Why nothing simpler works:** listing bus lines in the panel alone (a second list beside `TrackEdge.lines`) leaves the track hover and the N key still blind, and two lists of "lines on this piece" to keep apart. Changing what the sim's `lines_on_edge` holds would move capacity, passing and upkeep code that is rail-only by design.
- **Money stays as it is.** Today the sim's `upkeep_shares_of` (wasm/money.rs) gives a busway's upkeep to no line, because buses aren't in `lines_on_edge`. The app's Profit view (`stretchMoneyOf`) mirrors the sim through `TrackEdge.lines`, so once buses are listed it skips bus lines in the edge upkeep split. It already skips them for station upkeep, with the same reason. Whether buses should pay for their busway is a question under "Not asked for".
- **Track rules: 0 rows added, 0 removed.** Listing what runs on a piece is the only sane reading of the panel. R56 already names "bus route and drawn busways".

## Changes
1. **sim/src/track/wasm/bus.rs, `impl TrackApi`:** new `bus_busways(line) -> Vec<u32>`: `net.bus_busways(line, || net.busways())`, sorted ids, empty for a rail line, a ferry or a route with no marks. Added in Rust before any app call (CLAUDE.md).
2. **app/src/workers/protocolState.ts `ClockBus`:** `busways?: number[]`, the piece ids of the busways its route is marked along (`TrackApi.bus_busways`); absent for none and on ferries.
3. **app/src/workers/clockDemand.ts `busRow`:** fills `busways` from `a.bus_busways(id)` when non-empty. `ferryRow` is unchanged.
4. **app/src/workers/clockSnapshot.ts**
   - `lineEdgesOf`: the edge ids also take `l.bus?.busways`.
   - `sameRunPath` (read by `samePaths` and `edgeLinesPatched`; its parameter type gains `bus?: ClockLine["bus"]`): two rows with the same path and way back but different busways are not the same. Without this, a bus line redrawn off a busway keeps listing it: its `path` stays `[]`, so the edge lists are never redone. This is the quiet regression to guard.
5. **app/src/game/types.ts `TrackEdge.lines`:** its comment says rail path and way back, and a bus line's busways.
6. **app/src/game/stretchMoney.ts `stretchMoneyOf`:** `linesOf` leaves out bus lines (`lineStats[id].bus`, not a ferry), as `upkeep_shares_of` does, with a one-line why beside the station loop's existing one.
7. **app/src/ui/inspector/TrackInspector.tsx**
   - `TrackInspector`: on a busway (`kind === 4`) the upkeep hover is `upkeepText(...)` alone, without `trackInspector.upkeepTip`'s "The lines here share it by their trains per day." With buses listed that sentence would be false, since they don't pay. Reused text, no new string.
   - `OneTrackPanel`: a bus runs both ways over a busway, so on a busway (`e.kind === 4`) the list is `linesOn(w.save.lines, rows)`. `rows` is every piece of the traced track, so a bus on another piece of it counts too; `e.lines` alone would miss it (Neon check). Rail track keeps `runsOnTrack`; a busway carries no rail line.
8. **Docs**
   - docs/ui-building.md "The track inspector": the lines-here sentence adds that a busway lists the bus lines routed along it [T-7169].
   - docs/track-and-service.md "Busways": one clause after the Construct sentence: the track panel lists a busway's bus lines, those whose marked stretches it holds (`Network::bus_busways`). Its upkeep is still shared by no line.

## Readers, from a search
- **`TrackEdge.lines`** (owner: `clockSnapshot.ts` `edgesOf`, the only producer, :213, by `lineEdgesOf` :113-121):
  - app/src/ui/inspector/TrackInspector.tsx:76 `linesOn` (the panel, and `PickedTracksInspector` :84). Wants buses.
  - app/src/map/trackHover.ts:325 `linesOn`: the hover's line bullets :254 (wants buses). `edgeRiders` :409 returns no row for a line with no stretch, so no wrong rider count. `edgeVehicles` :317 still says "trains" on a busway, as today.
  - app/src/game/lineActions.ts:125 `newLineKey`: N starts a line from the track only when nothing runs on it. Buses now count, which matches the panel's **+**.
  - app/src/game/lineColour.ts:24 `settleNewLineColour` -> colourPick.ts:62 `besideColours`: rail lines only meet buses on no piece, so nothing changes.
  - app/src/game/stretchMoney.ts:220 `linesOf`: change 6.
  - app/src/map/hoverRest.ts:178: a cache key only.
  - `nextWorld` :624-625 marks edges whose lines moved as changed for the readers' diffs. A bus redraw now marks its busways, which is correct.
- **`ClockBus.busways`** (new; owner: the sim's `Network::bus_busways`, paths.rs:152): producer clockDemand.ts:735 `busRow`; readers `lineEdgesOf` and `sameRunPath` only.
- **`Network::bus_busways`**: paths.rs:167 `line_constructed_with`, wasm/links.rs:239 `line_parts`, and the new getter. `route_busways` is also read by wasm/bus.rs:340 `bus_quote` (unchanged).
- **Bus row refresh:** stateRows.ts:949 reads a bus row again when the sim marks the line dirty. Every busway edit marks every bus line (`bus::lines_touched`, `Touch::busways`), so `busways` never outlives a busway split, delete or redraw. A click-ahead patch (clockPatchLines.ts:73-74) leaves a bus line unpatched while its path is the same, so its busways wait for the next state read, as its stops already do.
- No renderer reads it: line widths use `network.ts`'s own `edgeLines` (:315-338) from the drawn paths. Goal L1 is untouched.

## Deletes
- Nothing.

## What the player will see
Selecting a busway lists the bus lines whose route runs along it, each opening its line, and the **+** shows only when none does. Picking one track of a busway lists them too. The track hover over a busway shows their bullets. A busway's upkeep hover drops the sentence saying the lines on it share the cost, because bus lines don't pay for busways. There's no new player text (the hover reuses existing text). Changelog: one fix item, area schematic, `--fix`: "Selecting a busway lists the bus lines that run on it."

## Not asked for (out of the build until she says yes)
- **Should bus lines pay for their busway?** Today a busway's upkeep is charged to no line, so it shows on no bus line's profit. With the bus lines now listed, sharing it by buses a day, the way rail lines share track, would be the natural rule. That changes bus lines' profit figures (not the cash). It's a cost rule, so it needs an ack: sim `upkeep_shares_of` plus dropping change 6 and the hover change. I'd say yes.
- **Should the + on an empty busway start a bus line?** Today it opens the train line tool, and a train can never run on a busway (`edge_barred`). The player may well have pressed it ("assigned a line to the busway"). With yes, it opens the bus tool (`newBusLine`), as the Bus button does. I'd say yes.
- **Should a bus get listed when its route only passes along a busway?** A route drawn along a road, where a busway was later built within 8 m, gets busway speed but has no marks, so it isn't listed and Construct doesn't need the busway. Listing those too would mean a second test (the pace's) feeding the list. I'd leave it: marks are what the route was drawn on.
- **Idea:** the Profit-view hover on a busway with no buses says "No trains run here". It could say "buses".

## Edit time and derived state
- **Edit time ok.** `bus_busways` runs only when a bus row is read again (already a dozen `bus_*` calls). It samples the marked stretches every 10 m against the cached busway grid (`Network::busways`, keyed). No whole-world scan inside a loop, no cache skipped, no per-edit whole-save work. `lineEdgesOf` is per row and cached by row object.
- **Derived state:** `ClockBus.busways` is a copy of the sim's answer, kept fresh by the existing bus-row refresh (above). `TrackEdge.lines` stays derived where it already was.

## Production files
- sim/src/track/wasm/bus.rs#bus_busways
- app/src/workers/protocolState.ts#ClockBus
- app/src/workers/clockDemand.ts#busRow
- app/src/workers/clockSnapshot.ts#lineEdgesOf#sameRunPath
- app/src/game/types.ts#TrackEdge
- app/src/game/stretchMoney.ts#stretchMoneyOf
- app/src/ui/inspector/TrackInspector.tsx#TrackInspector#OneTrackPanel
- docs/ui-building.md, docs/track-and-service.md

## Done command, test, fixture
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (a getter only: no `--full`), `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`.
- **One game run** (budget row "App logic", `node trainworld/checks/play.mjs`). Fixture: a new game, set up the way `checks/t2992-bus-transfers.mjs` starts one. Lay a busway with the track tool (`checks/lib/actions.mjs` track type `busway`), Construct it, and draw a bus line with the bus tool along it, clicking both ends. It must show:
  1. the line's route has the `K_BUSWAY` bit (8) on the busway stretches (`lineStats[id].bus.kinds`). If not, stop and report it: that is the router reading of the report;
  2. selecting the busway lists the line, and the **+** is gone;
  3. after Edit route moves the route onto streets away from the busway, selecting it lists nothing again (the `sameRunPath` case).
  One screenshot of step 2. No unit test: the game run covers both claims, and nothing else is likely to break them.
- Stop rule: if step 1 fails twice with the route drawn straight along the busway, stop and report the route's kinds. Don't tune the router here.

## Builder and estimate
- **Astra.** The work is in app/; the sim part is a five-line WASM getter with no sim logic. If the orchestrator holds "sim/ to Neon" strictly, the getter alone is not worth a second landing: say so to her rather than split.
- **About 40-50 min.** Recent Astra app-logic fixes ran 17-42 min (agent-tokens.jsonl: T-7105 17.5, T-7102 42.0). Add a WASM build and one game run with the bus tool.

VERDICT: simplest
