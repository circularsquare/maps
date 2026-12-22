# T-7373 plan: the game draws lines from the new layout, made in a worker of its own

**Call made mid-build, 12-22 07:00 (orchestrator, to t7373), after its review:** a pass is owed whenever neither the running pass nor the last settled one was made from the current rows; every whole read asks, and the "rows changed" trigger goes. A failed pass counts as settled for its rows, so it isn't retried in a loop. No rows: no WASM is fetched and nothing runs. A result dropped by a rebuild after a panic or by a load in place leaves the pass owed, so the next read asks again.

**Fixes from its check (notes/T-7373-check.md), these win over the text below**
- Landing A is T-7373, landing B is T-7427.
- The game run is New York only: Woodside and Times Square. Warsaw's pictures belong to T-7427.
- `takePlaces` asks for a network rebuild only when it changed at least one line's places; a dropped or empty pass asks for none.
- `placeAt` (`mark >= 0.0`) is in map/linePlace.ts, not rendererShaders.ts.

**For Anita before building: nothing.** There is no new refusal or rollback, and `?places=1` stays off. With it on, two goals stay unmet until T-7399, as option 4 accepted:
- Performance 1: "The wait after an edit grows with what the edit touches, not with the size of the save." The bundles settle one whole pass after the last edit.
- L3: "A line leaves its track only to run beside lines it would otherwise overlap…" A changed line overlaps its neighbours until then.

**One departure from the brief:** the worker is ended after each pass. Its WASM instance can't be dropped while the worker lives: the generated `sim.js:10098` keeps it in a module variable that nothing clears. Ending the worker gives all its memory back, and it is also the only way to stop a pass part way.

**Two landings** (together about 140 min):
- **A, T-7373:** the worker, the rule for which result may show, the deletes. This plan.
- **B, new task "Redraw 3b, line sizes and pictures of the five places"** {after:T-7373 and T-7372}. Outlined at the end.

## Simplest model and invariant
**Invariant: a line's places are stored in the same object as the rows they were made from (`LineRails`), and a pass is taken only if every line still has the very row buffers that pass was given.**
- **Changed rows:** the line gets a new object with no places. The shader reads "no place" as zero, so it draws on its own track at full width (`rendererShaders.ts:60` in `linePlace.ts`'s `placeAt`: `mark >= 0`).
- **Untouched line:** it keeps its object, so it keeps its places. `lineLists` already works this way (clockMain.ts:477).
- **The stamp is the buffers themselves**, compared by reference, plus the number of lines. There is no version number to keep in step. It covers:
  - undo: a new buffer
  - a deleted or added line: the count or an id differs
  - a load: new buffers
  - quick edits: any one difference drops the whole result
- **Why nothing simpler works:** running the pass in the clock blocks edits for 2.4 to 6.2 s. Hiding changed lines until the pass comes leaves a new line invisible.
- **Track rules: 0 rows added, 0 removed.** R39's new wording belongs to T-7302, when players get this drawing.

## The second opinion's claims, checked
| Claim | Result |
|---|---|
| `line_places` needs only rows | True (bundles.rs:45). T-7302-build-plan.md:57 is wrong that a second track model is needed |
| Dropping the instance frees memory | Not with this glue; ending the worker does |
| Peak with both workers | Its 670 MB (Asia) and 270 MB (New York) were measured with the track model in the same memory. The layout worker alone: at most 450 and 209 MB in Rust, plus 100 and 40 MB of answer. The clock's own memory comes on top |
| About 20 MB idle | The worker holds 0. The clock keeps the places, about 42 MB on Asia and 18 MB on New York, plus the compiled module |
| Untouched places can be kept by line | True, but see step 5: today's caches would never redraw a line whose places alone changed |

## Changes, landing A
1. **`workers/linePlaces.worker.ts` (new).** Takes the compiled module, rows and widths. Starts the WASM with `initSync`, calls `line_places` once, and transfers back the rows and table.
2. **`workers/linePlaces.ts` (new), the one owner of a pass.**
   - `askPlaces`: returns at once with the switch off. Otherwise it ends the running worker and starts a new pass in the next task, so several states in one task share it.
   - It joins the kept rows into one buffer, the reverse of `linesById`, and transfers it. No lines, no pass.
   - The module is compiled on the first pass and kept. After that wait, a pass that has been replaced stops.
   - Widths are those of line size 1 at zooms 15, 14 and 13: `lineRampPx`, `BAND_SHARE` times it, `LINE_K` times it.
   - An error or refused memory: end the worker, log it, leave lines as they are. The next edit asks again.
   - `placedRails`: checks the stamp, splits rows and table by line, and builds each `LineRails` with `lineRailsOf`. `key` stays the sim's own rows. **Where points and places equal the old ones it returns the old object**, so only lines that moved are redrawn.
3. **`clockMain.ts`.** `lineLists` stops asking for the constant table and calls `askPlaces` when it put or deleted any line. `takePlaces` (new) puts `placedRails`' result in `lineRails`.
4. **`clock.worker.ts`.** Registers what happens when a pass arrives:
   - It joins the message queue, so it never lands inside a load or an edit.
   - If a follow-up waits, it goes through `whenNoneWaits`.
   - Then `takePlaces`, then `later` with `net` on and `trips` off, as `stationName` does. Edits can still go ahead of that state.
5. **Caches compare the `LineRails` object, not its `key`:** `IndexedLine`, `LineEntry.rails`, `edgeRows`, `lineKept`, the entry test in `buildLines`, and `drawnJoinBreaks`. Today the object changes exactly when the key does, so nothing changes with the switch off.
6. **Rust:** the deletes below. `line_place_layout` stays.

**Nothing to change in:**
- `StrokeSender`: it accepts lines without places, and re-posts everything when the table outgrows its room.
- The empty table on the first picture: `strokeBends` makes a 1-pixel texture.
- `spinesOf`: it holds row numbers, and the pass adds points, not rows.
- Train samples: they are remade when their line's entry is.

**Nested worker:** no worker here is made by another worker yet. The browsers the game supports allow it, and Vite's worker output is already `es`. **Stop rule:** if it doesn't start in the dev server, stop and report. The page would then have to make it and pass a port.

## Readers
| Thing | Readers | Owner |
|---|---|---|
| `lineRails` map | clockMain.ts:81, 474-505, 759, 837; clockInvariants.ts:43, 78 | clockMain |
| `LineRails.key` as the sim's rows | clockMain.ts:477; railPolylines.ts:198; networkLines.ts:172, 179 | `lineRailsOf`, unchanged |
| `LineRails.key` as "is it the same" | networkLines.ts:990, 1138, 1400, 1403; network.ts:81, 330, 332; drawnJoins.ts:120 | becomes the object |
| `LineEntry.rails` | networkLines.ts:723, 1400, 1403; drawnJoins.ts:120; drawnJoins.test.ts:97, 125, 165, 172 | `buildLines` |
| `lineRailsOf` | clockMain.ts:477; lineToolAhead.ts:79 (no table) | railPolylines.ts |
| Row `places` | railPolylines.ts:210-230; networkLines.ts:1184, 1281 | `lineRailsOf` |
| `line_places_of`, `constant_place` | places.rs:5, 24, 27; line_places_tests.rs:6; clockMain.ts:477 | deleted |
| `line_place_layout` | places.rs:19; clock.worker.ts:293 | stays |
| `line_places` | bundles.rs:45; no app reader today | the new worker |

## Deletes
- `constant_place` and `TrackApi::line_places_of`.
- `line_places_tests.rs`, its `mod` lines, its name in `UNKEYED` (checks/track-rules.mjs:154), and its mention in docs/code-map.md:94.
- Its call in `lineLists`.
- Saves hold none of this, so none convert. The old drawing and the switch go in T-7302.

## What the player will see
**With the switch off: nothing changes.** With `?places=1`:
- **Load:** the map comes up with every line on its own track at full width, then shifts once into bundles. This is better than waiting: the map can be used straight away, and it follows the same rule as an edit. Waiting would add about 2.4 s on New York and 6 s on a very big save. The bands and slots pass (about 5 and 7.5 s) already doesn't run with the switch on.
- **An edit:** a new or changed line shows at once, full width on its track, over its thinner neighbours. A deleted line leaves a gap. Other lines stay put.
- **Several edits in a row:** each one restarts the pass, so bundles settle after the last. That is about 3 s on New York and 7 to 8 s on a very big save (guess: the pass plus redrawing what moved). Neighbours then shift a few pixels, and near zooms 15.5 to 16.8 up to 39 to 51.
- No new text and no changelog item.

## Edit time and cores
- **Whole-save work, switch on only:** each edit that changes a line's rows copies all rows once (61 MB on Asia, 20 on New York). Each settle reads the result once in the clock, about 0.15 s on New York and 0.3 s on Asia (guess), and a ghost asked in that moment waits for it. T-7399 replaces both. A train count or a name changes no rows, so it starts no pass.
- **Cores:** one core for 2.4 to 6.2 s. Auto uses 3 solving workers on 12 or more threads, 2 on 6 to 11, and 1 on fewer. With 12 threads there is room. On 4 threads the page, clock, one solving worker and this one can all be busy, so trips calculate slower for at most the length of the pass.

## Derived state
The places, kept only inside `LineRails` beside their rows. `lineLists` and `takePlaces` are the only writers. There is no second copy or number to keep in sync.

## Not asked for
- With "side by side" off, the pass still runs though nothing shows it. Should it be skipped? I'd leave it to T-7302, since skipping needs a message from the page.

## Tests and done command
**`linePlaces.test.ts` (new).** WASM is read from disk as `trackShare.test.ts:13` does, with a stand-in `Worker`. Two parallel lines, packed as `line_polylines` packs them. It must show:
- With the switch off, no worker is made and nothing is compiled.
- Joining rows and splitting them again gives the same bytes. After a real pass each line has one place a point.
- A result is dropped after each of: a changed line, a line changed and changed back, a deleted line, an added line.
- A second ask ends the first worker, and only the second result is taken.
- An unchanged line keeps its object. One whose places changed gets a new one with the same `key`.

`drawnJoins.test.ts`: only its setup changes (`rails` holds the object), no expected results.

**Commands**
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `… agent_cargo.py wasm`
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app -- src/workers/linePlaces.test.ts`, then the same for `src/map/drawnJoins.test.ts`, `strokePost.test.ts` and `trackWorld.test.ts`
- `node trainworld/checks/gates.mjs --change feature`

**Budget row: App logic.** One game run, New York (`T-007-real-nyc.save`), paused, Cores on Auto, at Woodside (-73.9012, 40.745):
1. **Switch off:** the same array digests and Woodside, Times Square and Warsaw East pictures as master in the same run, by the method in notes/T-7371.md.
2. **`?places=1&patch=check&invariants=1`:** a picture before and after the first pass. Then copy a line, delete it and undo, quickly. Pictures straight after and once settled. No patch check errors.
3. Report the seconds from the last edit to settled, the layout worker's largest WASM memory, and that no layout worker is left afterwards.

Join gaps reported with the real table are findings to list, not to fix here. No tests were run on master for this plan, so a failure is compared with master first.

**At landing (orchestrator):** the built game includes the layout worker's file, since agents don't run full builds.

## Production files
- `trainworld/app/src/workers/linePlaces.ts#*` (new)
- `trainworld/app/src/workers/linePlaces.worker.ts#*` (new)
- `trainworld/app/src/workers/linePlaces.test.ts#*` (new)
- `trainworld/app/src/workers/clockMain.ts#lineLists#takePlaces` (`takePlaces` new)
- `trainworld/app/src/workers/clock.worker.ts#dispatch`
- `trainworld/app/src/map/networkLines.ts#LineEntry#buildLines`
- `trainworld/app/src/map/network.ts#IndexedLine#networkFromState`
- `trainworld/app/src/map/drawnJoins.ts#drawnJoinBreaks`
- `trainworld/app/src/map/drawnJoins.test.ts#check`
- `trainworld/sim/src/track/wasm/places.rs#constant_place#line_places_of`
- `trainworld/sim/src/track/wasm/line_places_tests.rs#*` (deleted)
- `trainworld/checks/track-rules.mjs` (`UNKEYED`)
- `trainworld/docs/code-map.md`, `trainworld/docs/architecture.md` ("Workers": one sentence)

## Overlap
T-7421 has landed (d5bbf37a9). T-7372 also edits networkLines.ts, in `makeSamples` and `alikeSamples`, so whichever lands second rebases.

## Landing B, outline (needs its own short plan)
- **Line size setting (0.5 to 2):** no second layout and no message. Moves are stored in line widths, so size 2 reads the same table at the zoom where the ground is as many widths wide. One helper, `placeZoom`, for the shader, `drawnJoins` and T-7372's readers. This replaces T-7370-plan.md:136, which lays out again.
- **Planned track:** lines on it get the normal width ("They should look the same as normal lines", T-6725).
- **Pictures**, zooms 14 to 18 every 0.2:
  - New York save: Woodside; Times Square (-73.985, 40.758)
  - `her-warsaw-day382-2026-12-20.save`: al. Prymasa and Warszawa Zachodnia (20.9604, 52.2195); Warsaw East (21.053, 52.2513)
- **T-7372's leftovers:** segments a hover looks at, and texture reads per train sample, both against master.

## Estimate
- **A: 75 to 90 min, Claude Opus.** About 300 lines added. Similar: T-7369 (+264 lines, 26 min of agent time) and T-7371 (+119, 39 min). This one adds a worker, a WASM build and an ordering rule where a mistake would be quiet.
- **B: 50 to 60 min, Opus.** Mostly pictures.

VERDICT: simplest
