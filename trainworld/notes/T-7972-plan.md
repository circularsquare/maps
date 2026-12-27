# T-7972: the track panel says what the track is, with shorter upkeep
**Call made mid-build, 12-26 (orchestrator):** two additions accepted, seen in the diff and on the pictures. One track of a busway shows the busway's speed range in the one-track panel (a busway can be narrowed to one track, which the plan got wrong). `.top-speed .grow` in style.css keeps the "Top speed" label whole beside that range.

Anita 12-26: say 'train track' for normal track; "slowest limit" is confusing; the upkeep hover should "show only the multipliers / base price that actually apply to this track."

**Rule:** each line of the panel is about this track: its kind, what holds trains back on it, what its upkeep is made of. Nothing that doesn't apply, nothing said twice.
**Where it breaks:** normal rail is the one kind with no name ("Double track"). `vminKmh` is a bare number, so the row can't say curve or ramp. `upkeepText` is one fixed sentence with every level, station price and multiplier, used by both the track panel and the blueprint total.
## Steps
1. **Cause, from the sim.** `edge_info_into` already walks the piece's limits for the lowest. Keep that limit's `ramp` too and add it as an 11th number, 1 when a ramp is the lowest (a tie with a curve is the curve's). `EDGE_INFO_STRIDE` 11, `EDGE_COL.slowRamp`. Make the Rust constant `pub` beside `LINE_INFO_STRIDE`, and replace the literal `chunks(10)` on `edges_info` in `edit_fuzz.rs` and the four test files listed below. Two standing checks step through `edges_info` by a literal 10 as well: `model` in `t4153-net.mjs` (use `app.EDGE_INFO_STRIDE`) and in `incremental-state-rows.mjs` (add it to the names loaded from infoRows.ts). (`nodes_info` stays 10.) No other walk, so no edit time.
2. Carry it as `slowRamp` beside `vminKmh`: `ClockEdge`, `edgeRow`, `edgeSame` (else a kept row goes stale), the view row in `clockSnapshot.ts`, `TrackEdge` (absent when false).
3. **The row.** New `SlowestRow({ pieces, top })` in TrackInspector.tsx, used by both panels, replaces the two `trackInspector.slowest` rows. It takes the piece with the lowest `vminKmh`; over several pieces with different causes that one names the row, so label and figure always agree. If that figure reads the same as the piece's `kindTop` (compare the `speed()` text), neither curve nor ramp holds trains back: the whole-piece panel shows no row, since Top speed is right above; the one-track panel has no Top speed row, so there the label is "Top speed". **Busways:** the panel skips `PieceLimit` for them, so hiding the row would leave a straight busway with no speed at all. Drop that condition (`e.kind !== 4 &&`): `PieceLimit` already has a busway's text, written for this panel (T-5565) and never shown. A "Top speed" label on the row's own figure would be wrong, since buses go over 60 in open country. (A busway is never narrowed to one track, so the one-track panel needs nothing.) Otherwise "Ramp speed limit" if `slowRamp`, else "Curve speed limit". A drawn crossover's S counts as a curve. The player's own limit keeps its "Speed limit" row.
4. **Names.** `trackInspector.name` and `.kind` say "train track" for `double` and `single`. 3 or more normal tracks: the grey line, which now leaves the kind out, says "train track" from a new key `trackInspector.kindTrain` (as `kindBusway` is), as it says "high-speed track" on high speed. `OneTrackPanel` uses `partOfTrain` when the piece is `TRACK_SPECS.regular`. `partOfTrain` is a new key too: i18n.mjs fails every translation of a key that gains an option or loses a placeholder.
5. **Upkeep lines.** In `regionRules.ts` split out of `edgeUpkeepAt` the choice of the dearest end: `upkeepRateAt(e, m)` gives the rate and which of ground, viaduct, cut or bored it is (the end's `levelName` band). `edgeUpkeepAt` uses it, so hover and figure can't differ. New `trackUpkeepLines(edges, m)` in `ui/trackPrice.ts`, each distinct line once: the base price per level present, then the kind's multiplier when it isn't 1 (`specOf(e).upkeep`), then the count's when it isn't 1 (`builtShare`, tracks still in blueprint left out: "Single track: 0.6x", "4 tracks: 1.8x").
6. **Track panel hover:** "Once constructed" first on a blueprint, the lines, then the sharing sentence, joined by line breaks in code. `upkeepTip` and `buswayUpkeepTip` hold `{text}` in all 15 languages, so the sentence alone goes in new keys `trackInspector.upkeepShare` and `buswayUpkeepShare`, and the old two are dropped. No hover where the row says $0 (a city not opened).
7. **Blueprint panel hover:** "Once constructed", then the same lines for the pieces its total counts, gathered in the loop that adds them up. On constructed track with added tracks, the base and kind lines only, since the added part isn't one of the multipliers. Then "Station" and "Underground station" for blueprint stations that pay those prices. No lines, no hover.
8. Delete `upkeepText` and `upkeepRule`. The old keys (`format.upkeepText`, `format.upkeepRule`, `blueprint.upkeepLead`, and `trackInspector.` `slowest`, `upkeepLead`, `upkeepLeadPlanned`, `upkeepTip`, `buswayUpkeepTip`) go with `node trainworld/checks/l10n.mjs drop <keys>`, which clears every language; new and changed ones wait for the release sweep. Notes in `context.json`.
9. Docs: `docs/ui-building.md` (the upkeep hovers; "The track inspector"), `docs/track-and-service.md` ("Slowest curve"; "each hover states the rule").

## Edge cases
- A piece between two levels: priced at the blended rate it pays, named by the nearer level. Four tracks held as two doubles: each line once.
- Busway: Top speed says "60 km/h in town, up to 93 km/h in open country" (figures from the sim), a curve row under it only where a curve is slower than 60; the sharing sentence says buses. Monorail isn't in the game yet and takes the normal names until it is.
- Left out: tram stops, bus stations, ports, bus routes and the one-platform discount in the blueprint hover. Today's hover doesn't have them either.

## What the player will see
"Double train track" as the title. "Curve speed limit 95 km/h" or "Ramp speed limit 120 km/h", or no such row on track where neither slows trains. The upkeep hover is two to four short lines about this track. A busway's panel says "Top speed" with its range where it said "Slowest limit 60 km/h".

## Strings (old -> new)
Settled: Anita 12-26, "yes extra words good", all of it as drafted. The busway's Top speed row was added after that, from the check; its words are existing strings.
- "Double track" -> "Double train track"; "Single track" -> "Single train track"; the same in lowercase in the grey line
- "Part of double track" -> "Part of double train track"; "Part of a bundle of 4 tracks" -> "Part of a bundle of 4 train tracks" (normal rail only)
- grey line under "4 tracks": nothing -> "train track"
- "Slowest limit" -> "Curve speed limit" / "Ramp speed limit" / "Top speed" (reused, one-track panel); on a busway "Top speed" with "{town} in town, up to {open} in open country" (reused, not shown before)
- Hover, was "Upkeep is $50k per km of viaduct per day, 0.7x that on the ground, ... whether trains run or not. High-speed track costs 1.5 times as much and single track 0.6 times. The lines here share it by their trains per day." Now, only those that apply: "Ground: $35k per km per day", "Viaduct: ...", "Cut and cover: ...", "Bored tunnel: $130k per km per day"; "High-speed track: 1.5x", "Tram track on streets: 0.6x", "Single track: 0.6x", "4 tracks: 1.8x"; "The lines here share it by their trains per day." (or "buses"; both reused); first line on a blueprint "Once constructed"
- Blueprint panel hover also: "Station: $50k per day", "Underground station: $200k per day"

Changelog (`--area track`): "the track panel says whether a curve or a ramp limits the speed, and its upkeep hover only has what applies to that track".

## Proof: Rust tests, typecheck, one game run, no benchmarks
- Extend `a_curve_on_a_ramp_shows_the_lower_of_the_two` (ramp_speed_tests.rs), which lays both cases: the new number is 0 where the curve is lower, 1 where the ramp is. Then `agent_cargo.py test --full` once and `agent_cargo.py wasm`.
- `node trainworld/checks/i18n.mjs`, the typecheck, `npm run test:ts --prefix trainworld/app -- src/workers/clockWordPieces.test.ts` (reads these rows). On master at 0888d6a70 (12-26) both pass, exit 0: i18n.mjs with no faults, clockWordPieces.test.ts "all assertions passed".
- One `play.mjs` run on player-typical: panel and hover of a double on a viaduct, a bored single, a track with a ramp, one track picked, a straight busway if the save has one, and the blueprint total with one piece and a station. One sheet.

Model: Claude Sonnet, about 70 min, about 150 lines. Kind: sim. t7595 holds `trackSpecs.ts`, `vehicle.ts`, `networkLines.ts`, `trackHover.ts` and `LineInspector.tsx`; none is touched here.

## Production files
- trainworld/sim/src/track/wasm/snapshot.rs#edge_info_into#EDGE_INFO_STRIDE
- trainworld/sim/src/track/wasm.rs#use
- trainworld/sim/src/bin/edit_fuzz.rs#use
- trainworld/sim/src/track/wasm/ramp_speed_tests.rs#a_curve_on_a_ramp_shows_the_lower_of_the_two
- trainworld/sim/src/track/wasm/move_plan_tests.rs#use
- trainworld/sim/src/track/wasm/rebuild_tests.rs#use
- trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#use
- trainworld/sim/src/track/wasm/tests/quad_tests.rs#use
- trainworld/app/src/workers/infoRows.ts#EDGE_INFO_STRIDE#EDGE_COL
- trainworld/app/src/workers/stateRowsParts.ts#edgeRow#edgeSame
- trainworld/app/src/workers/protocolState.ts#ClockEdge
- trainworld/app/src/workers/clockSnapshot.ts#*
- trainworld/app/src/game/types.ts#TrackEdge
- trainworld/app/src/game/regionRules.ts#edgeUpkeepAt#upkeepRateAt (new: upkeepRateAt)
- trainworld/app/src/game/format.ts#upkeepText#upkeepRule
- trainworld/app/src/ui/trackPrice.ts#trackUpkeepLines (new)
- trainworld/app/src/ui/inspector/TrackInspector.tsx#TrackInspector#OneTrackPanel#SlowestRow (new: SlowestRow)
- trainworld/app/src/ui/Blueprint.tsx#BlueprintControls
- trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/i18n/context.json
- trainworld/checks/t4153-net.mjs#model
- trainworld/checks/incremental-state-rows.mjs#model
- trainworld/docs/ui-building.md
- trainworld/docs/track-and-service.md

VERDICT: simplest
