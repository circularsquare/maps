# T-7067 plan: select and track placement menus tidied

**Call made mid-build, 12-18 22:44 (orchestrator, to t7067):** Opus review: artifacts/trainworld/claude-reviews/t7067-review.md, VERDICT FAIL on one line only: style-main.css:489 caps the phone track bar at 300 px whenever the saved Advanced setting is on. Fix it (the cap applies to desktop widths, the phone keeps its single scrolling row), recheck the track bar screenshot on a phone width and desktop, npm run check, gates.mjs --change feature, and report Fate: done.

**Call made mid-build, 12-18 23:29 (orchestrator, to t7067):** Opus review (artifacts/trainworld/claude-reviews/t7067-review.md) FAIL on one line only: style-main.css:489 caps the phone track bar at 300 px when the saved Advanced setting is on. Fix that (the call is at the top of notes/T-7067-plan.md), rerun typecheck and the phone track-bar probe with Advanced saved on, and report.

**Calls before build (orchestrator 19, 12-18 22:40):** fold in every fix in notes/T-7067-check.md (PASS WITH FIXES); where one conflicts with the plan below, the check wins. With Advanced open, keep its settings on one line for now (her note asked for narrower without more lines; the two-per-line grid waits on her answer, a-2026-12-18-47); tighten the spacing within that line. The red/blue + on single track builds (her 'we can just add it on the red/blue lines thing'). Dropping the box-pick track count and the doubling's second platform builds as planned; her answer a-2026-12-18-48 may bring one back as its own task.

Her list is in notes/T-7067.md, and every bullet in it is built. Written against master 1539abdeb. Paths are under `trainworld/app/src/` unless they start with `checks/`, `tools/`, `docs/` or `wiki/`. Nothing here was run.

## Simplest model and invariant
- **One list of track types draws every mode-icon choice.** `ModeIcons` (new, `ui/widgets.tsx`) is the station bar's kind buttons lifted out as a component: an icon button per option, its colour from `MODE_ICON_COLOURS`, `aria-pressed`, and its name as the hover. The station bar, the track bar (desktop row and phone pop-up) and the selection bar all use it. `trackTypeIcons()` (new, beside it) is the one table for types: regular `Icon.train`/rail, hsr `Icon.highSpeed`/hsr, tram `Icon.tram`/tram, busway `Icon.brt`/brt. These are the icons and colours that `MODES` and the station bar use already.
- **The selection bar changes a pick's track count in one way only: the + beside its track picture.** Add a track, the 1/2/More buttons, `tracksPicked` and the Rebuild count choice all go. The + shows whenever the pick is one whole place, single track included (today it needs 2+ tracks). This is consistency, not a new control: it is the same + under the same rule, and her reason for dropping Add a track ("we can just add it on the red/blue lines thing") is only true with it.
- **Disable or Enable follows the E key's rule:** Enable while any picked piece is off, otherwise Disable. That is one button and no second state to keep in sync.
- Track rules: 0 rows added, 0 removed, 0 reworded. No row in docs/track-rules.md names the selection bar's count change, and R97 (sim Add a track) is unchanged. No goal in GOALS.md is touched, and nothing new can be refused.

## Each bullet: what changes
Select menu (`ui/Blueprint.tsx#BlueprintBar` unless named):
1. **Mode icons for Regular / High speed / Tram.** The `group` of three text buttons becomes `ModeIcons` over `trackTypeIcons()` (regular, hsr, plus tram when `tramOffered()`). `typeOn`/`pickType` are unchanged. High speed's hover becomes two lines: "High speed", then "Costs 1.5x as much as regular track".
2. **Add a track removed.** This deletes the button, `addHover`, `addPieces`, `useAddTrack(addPieces, 0)`, the `addTrackRed` effects and `showAdd`. It also deletes `addTrackPieces`, `addTrackRed` (`game/blueprintPick.ts`), the red-skip reader in `map/blueprintBox.ts` (its effect and `refreshHighlight`'s `addRed`), `Icon.addTrack`, and the `tw.addTrackPieces` export in `main.ts`. In `ui/TrackPicture.tsx#TrackPicture`, `whole` drops its `tracks.length >= 2` so the + shows for a single-track place too. The two + buttons on one piece ask with sides ±1, as they do on a double today.
3. **No "for $77M" on Construct.** `ConstructPiece` becomes `<Icon.wrench/>` + "Construct" (`constructButton.plain`, a `bp-label` so a phone shows only the icon). The price moves to its hover, "Construct for $77M" (`trackInspector.construct`, reused), and while the quote is pending there is no hover. Nothing else shows that piece's price: the Build tab total covers the whole blueprint. So the hover is the plain answer, and it is the line panel's pattern (`ConstructButton.tsx`, wrench + hover).
4. **Wrench on Construct.** Covered by item 3.
5. **Enable or Disable, never greyed.** One button: `s.off > 0` shows Enable (`switchOn`), otherwise Disable (`switchOff`). Disable's tip `keyed` becomes plain `keys`, since Disable now shows only when nothing is off.
6. **Clear removed.** The button and `blueprint.clearTip` go. A click on empty map already clears the pick, in the tool (`blueprintBox.ts` click: no hit, so `bpPicked` is emptied) and while plain selecting (`main.ts`: `clearBpPicked()` before the pick). Esc still clears too. `blueprint.clear` stays because `FindInput.tsx:33` uses it as an aria-label: update its context.json note.
7. **1/2/3 track buttons removed, feature dropped.** This deletes the `TrackCountButtons` use, `ownTracks`, `chosenTracks`, `pickTracks`, the `moreTracks` import, `tracksPicked` and `tracksToLabel` (blueprintPick.ts), `rebuildTracks` and `RebuildChoice.tracks` (`game/rebuild.ts`: `opOf` sends `tracks: 0`, and `rebuildTo` and the clearing effect lose the count), and `TrackCountButtons`' `fewerOff` prop. pickedState's `ones/twos/fours/many/tracks` go where tsc shows no reader. **Kept**: the worker's `edgesTracks` op and the sim's `set_edges_tracks`/`set_parts_tracks`/rebuild `tracks`. edit_bench's one-way step uses them as a fixture (tools/edit_bench.mjs:662, :665), as do rebuild_tests.rs (14 calls), spread_tests.rs, edit_fuzz.rs and checks/t4153-net.mjs. Deleting them changes bench rows and Rust fixtures for nothing a player sees. It could be a code-health follow-up for the orchestrator to weigh, and not an ask for her.
8. **Speed limit as an icon.** `PickLimit`'s text button becomes `btn icon` with a new `Icon.speedLimit`. It is a speedometer: a 240-degree dial arc open at the bottom, three short ticks on the arc, a needle from the centre to the upper right, and a solid hub dot, 16x16 in the line style of `icons.tsx`. Its aria-label and hover are "Speed limit", and the stepper beside it is unchanged.
9. **Copy icon.** A new `Icon.copyToSave` replaces `Icon.copy` on this button only (`Icon.copy` stays for SavesPanel, Community and GroupInspector). The word "Copy" and its hover stay. Three options go on one sheet for her to pick, and A is built as the default:
   - **A, into a save:** the game's save disk (`Icon.save`'s outline, a little smaller, bottom right) with an arrow coming in from the top left corner and its head on the disk.
   - **B, the selection sent out:** the selection's own dashed corner box (`Icon.marquee`'s four corners, no pointer) with a bold arrow leaving its top right corner, up and out.
   - **C, onto another game:** two save cards stacked and offset (the saved games panel's cards), the front one with two short parallel rails on it and the back one plain, and a small curved arrow from front to back.
   B and C exist only on the sheet (scratch HTML). If she picks one, a follow-up swaps the path.
10. **Max width.** The shared rule for `.blueprint-bar, .tool-bar` (style-main.css) becomes `max-width: min(100%, 640px, max(300px, 100% - 600px))`. It applies to every tool bar, "just in general". The builder measures row 1 of the selection bar for her case (one blueprint piece, seven levels, three type icons, speed limit closed). If that is wider than 640 px, the cap is raised to that width rounded up to 10 px, and the report says so.
11. **Two rows.** The bar's children are split into `div.bp-row` ×2, centred.
   - Row 1: count, length, track picture, levels (or the phone level button), type icons, Add a point, the speed limit (with its stepper when on) and Copy.
   - Row 2: Construct (or Rebuild on a built pick, the same slot and the same wrench; never both), Disable or Enable, Remove.
   - Row 2 never wraps. Row 1 wraps whole groups only when they don't fit; opening the speed-limit stepper is the one case that can.
   - On the phone (style-screens.css), `.bp-row { display: contents }` keeps today's single scrolling row.

Track placement (`ui/ToolBar.tsx#TrackBar`):
12. **Mode icons.** `Segmented` over `trackTypes()` becomes `ModeIcons` over `trackTypeIcons()`, filtered by `trackTypeShown`, in the row and in the phone pop-up. The phone's `tb-type` button shows the picked type's icon in its colour (as the station bar's narrow kind button does), with hover = the type's name. `typeLabel` goes if nothing else reads it. `StationBar.kinds` uses `ModeIcons` too.
13. **Narrower, no extra rows.**
   - Rows 1 and 2 never wrap at the max width. Row 2 shrinks by about 130 px from the icons, so the bar's closed width is set by row 1, about 490 px (from about 525 px today).
   - The Advanced row stops setting the bar's width (`width: 0; min-width: 100%`) and lays its four label-and-stepper pairs in a 2-column grid. With Advanced open the bar is about 520 px wide instead of about 930 px, but one line taller. That is the trade against "without adding more lines of height", so it goes to her as a question. The fallback is one line at the old width, past the 640 cap.

## Readers (grep, master)
| Thing | Readers | Owner after |
|---|---|---|
| `tracksPicked` | ui/Blueprint.tsx:287 | deleted |
| `tracksToLabel` | game/rebuild.ts:153, game/blueprintPick.ts:578 | deleted |
| `rebuildTracks` | game/rebuild.ts:106,121,127,131,196; ui/Blueprint.tsx:284,286 | deleted |
| `addTrackPieces` | ui/Blueprint.tsx:256; main.ts:92,1147; checks/lib/reads.mjs:624 | deleted |
| `addTrackRed` | ui/Blueprint.tsx:263,265; map/blueprintBox.ts:133,331 | deleted |
| `TrackCountButtons` | ui/Blueprint.tsx:319; ui/ToolBar.tsx:209 | ToolBar only |
| `edgesTracks` op | workers/clockEdits.ts:222; protocolEdits.ts:116; editTraits.ts:67; pieceAhead.ts:119; buildSound.ts:35; clockWordPieces.ts:18; invariants.ts:108; tools/edit_bench.mjs:662,665 | kept (bench, tests) |
| `blueprint.addTrack` | ui/TrackPicture.tsx:44 (refused hover) | kept |
| `blueprint.clear` | ui/FindInput.tsx:33 | kept |
| `STATE.doubleUpPricing` | tools/edit_bench.mjs:682 | deleted with the `doubleprice` row |
| bar type by text | checks/lib/reads.mjs:67 (`toolbar().type` reads innerText), checks/t1898-select.mjs:178,185, checks/t3059-rebuild.mjs:168 | read `aria-label` of the pressed `ModeIcons` button |
| bar Add a track | checks/lib/actions.mjs:390-400 (`addTrack` side null), reads.mjs:119,129 | the null branch and `addTrack` field go; `side` must be top or bottom |

## Deletes
- Code: the Add a track and Clear buttons; the selection bar's track count buttons; `tracksPicked`, `tracksToLabel`, `addTrackPieces`, `addTrackRed` and its blueprintBox reader; `rebuildTracks` and `RebuildChoice.tracks`; `Icon.addTrack`; `TrackCountButtons.fewerOff`; the pickedState count fields nothing reads.
- Checks and tools: `STATE.doubleUpPricing`, edit_bench's `doubleprice` block and its header line (the "double up price, 20 runs" rows leave the ledger), and actions.mjs `addTrack`'s button branch.
- i18n keys, in en, context, every messages/ and sources/ file: `blueprint.clearTip`, `blueprint.addTrackSegments`, `blueprint.regular`, `blueprint.highSpeed`, `blueprint.trackType`, `blueprintPick.toSingle`, `blueprintPick.toDouble`. Each has no reader after; the builder confirms by grep.
- Docs: ui-building.md's whole "Track count" bullet under The Select tool, and the selection bar lines on Single and Double, Add a track and Clear.
- Wiki: levels-and-tunnels.md's "Single track to double, and back" paragraph is rewritten (below).
- Tests: none deleted. No app test covers the bar.

## What a player loses, and what they use instead
- **Doubling or singling a whole pick at once** (a box over a line's many segments): gone. They use the + per place, or the Delete tool's One track per stretch.
- **Built single track made double by Rebuild:** this gave its stations a second platform and charged them as double-track stations. The + lays a blueprint track that runs past stations without a platform, so the stations keep one platform.
- **Built double made single for free by Rebuild, keeping passing loops at stations:** the Delete tool's One track does it. It stops at stations (R88), so each station keeps its two tracks.
- **T-6969's red outline** of segments Add a track would skip, landed 12-18: it goes with the button.

## What the player will see
- The selection bar is two rows and narrower.
  - Top row: the count, length, track picture (now with + above and below on single track too), level buttons, coloured Regular, High speed and Tram icons, Add a point, a speedometer for the speed limit and Copy with a new icon.
  - Bottom row: Construct with a wrench (its price in the hover), then Enable or Disable (only the one that applies), then Remove.
  - Add a track, Clear and the 1/2/3 buttons are gone.
- The track bar shows the same coloured icons for Regular, High speed, Tram and Busway, and is narrower. With Advanced open, its four settings sit two per line.
- Every tool bar is at most 640 px wide.

## Not asked for
- None held back. The + on single-track pictures is the existing control under its existing rule (consistency). It is listed here so she sees it.

## Player strings (old -> new)
- Selection bar Construct: "Construct for $77M" -> "Construct" (reused); hover: none -> "Construct for $77M" (reused)
- Selection bar types: words "Regular", "High speed", "Tram" -> icons; hovers "Regular" (reused), "High speed" + "Costs 1.5x as much as regular track" (both reused), "Tram" (reused)
- Track bar types: words -> icons; hovers "Regular", "High speed", "Tram", "Busway" (reused); phone type button: "Regular" -> its icon, hover the type's name
- Speed limit: "Speed limit" word -> speedometer icon; hover "Speed limit" (reused)
- Rebuild hover with nothing chosen: "Pick a level, track type or number of tracks" -> "Pick a level or track type"
- Removed: "Add a track" (button), "Each segment goes to the next junction or track end", "Clear", "Clear the selection (Esc)", the bar's "Single track" / "Double track" / "4 tracks" buttons, notices "5 pieces set to single track." / "... double track.", and "Rebuild 3.1 km to single track" (and to double)
- Unchanged: Copy's word and hover, Disable's and Enable's words and hovers, and the +'s hovers

## Edit time and derived state
- Edit time: no whole-world scans. Each pick asks one fewer `addTrack` question (the bar's side-0 one). A single-track place asks two (the + buttons), as a double does today.
- Derived state: none.

## Production files
- app/src/ui/Blueprint.tsx#BlueprintBar#ConstructPiece#PickLimit
- app/src/ui/ToolBar.tsx#TrackBar#trackTypes#typeLabel#StationBar
- app/src/ui/widgets.tsx#ModeIcons#trackTypeIcons#TrackCountButtons
- app/src/map/icons.tsx#Icon
- app/src/ui/TrackPicture.tsx#TrackPicture
- app/src/game/blueprintPick.ts#addTrackPieces#addTrackRed#tracksPicked#tracksToLabel#pickedState#NOTHING_PICKED
- app/src/game/rebuild.ts#rebuildTracks#RebuildChoice#opOf#barChoice#rebuildTo#rebuildPicked
- app/src/map/blueprintBox.ts#refreshHighlight
- app/src/main.ts (import and `tw` export of `addTrackPieces`)
- app/src/ui/style-main.css, app/src/ui/style-screens.css
- app/src/i18n/messages/*.json, app/src/i18n/sources/*.json, app/src/i18n/context.json
- checks/lib/reads.mjs#toolbar#blueprintBar#doubleUpPricing; checks/lib/actions.mjs#addTrack; checks/play.mjs (header); checks/t1898-select.mjs; checks/t3059-rebuild.mjs
- tools/edit_bench.mjs (the `doubleprice` block and header)
- docs/ui-building.md: track bar second row and phone, The Select tool's selection bar, Track count, Speed limit. Docs/track-and-service.md: "Rebuilding constructed track", one sentence opening "Single track as double" saying no control sends a count since T-7067 and the track model keeps it for tests and edit_bench.
- wiki/tracks.md ("More tracks": "The + above or below the selection bar's picture of the tracks adds one more track on that side, ..."); wiki/levels-and-tunnels.md (drop "and the single and double track icons"; the Single-to-double paragraph says to add a track with the +, which runs past stations without a platform, and to go single with the Delete tool's One track, stations keeping their two tracks); wiki/read/ rebuilt
- DECISIONS.md, building: the selection bar no longer changes track counts (her 12-18), so the + and the Delete tool are the ways

## Done command
- `npm run check --prefix trainworld/app`; `node trainworld/checks/i18n.mjs`; `venv/Scripts/python.exe trainworld/tools/wiki_build.py`
- Screenshots on its own Vite with play.mjs, to artifacts/trainworld/T-7067/:
  - `select-bar.png`: one blueprint single-track piece picked, so the + shows
  - `track-bar.png`: track tool, Advanced open
  - `copy-icons.png`: the A/B/C sheet at 16, 19 and 32 px on the light and dark bar
- `node trainworld/checks/gates.mjs --change feature`
- One changelog item (`tools/changelog.py add`, area build): the select and track bars use mode icons; Add a track, Clear and the track count buttons left the selection bar.
- No standing checks in the tree. t1898-select and t3059-rebuild get selector edits only, for the orchestrator's landing run.
- Fixture: any sandbox `?new=1` with one drawn single track (play.mjs `act.tool('track', { tracks: 1 })`, then a click on it).

## Estimate and builder
About 120 minutes, one landing, builder Gemini Neon. Comparable runs: T-3999 station kinds, 38 min; T-4330 select modes, 20 min; T-3746 one selection, 46 min. This one adds the i18n deletions across every language, the check and bench edits, the docs and wiki, and the icon sheet. If it runs long, split at the deletes: the rebuild count, edit_bench and the doubleUpPricing edits become a second landing.

VERDICT: simplest
