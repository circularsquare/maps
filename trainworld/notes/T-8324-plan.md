# Constructing a selected area builds its stations too.

**Call made mid-build, 12-29 12:58 (orchestrator, answering t8324's question 1):** Proceed as you recommend: the loop's cost read from the code (stations per move, and whether it runs once per pointer move or more), and the one check on the typical save. Question: "T-8324 draft asks for a zoom 5 count on a 268-line big save but checks/player-saves.json names a 336-line big save and brief forbids extra measuring. I recommend reporting the static loop cost only and running the proposed typical-save game check alone. Proceed that way or stop?"

**Call made mid-build, 12-29 12:59 (orchestrator, answering t8324's question 2):** That is enough: leave the bar as it is, the breakdown in its hover covers it. Question: "Blueprint.tsx shows the total selected count on the bar and the station breakdown in its hover at every zoom. I recommend keeping that same breakdown as the plan says to match zoom 9 up, checking the hover text in game. Is this sufficient or should the bar itself change?"

**Call made mid-build, 12-29 13:11 (orchestrator, answering t8324's question 3):** Leave the game check to us: stop your waiting game, release its claim and report code complete now, with the exact steps for the look (zoom levels, what to box, expected counts and prices). Question: "T-8324 app, docs, changelog, gates and typecheck done. Hosted game is still waiting-core after four play reload timeouts before loading, with t8322 and t8323 also queued since 12:48 and 12:50. I recommend waiting if the ledger will free up soon. Is there a known block or should I continue waiting?"

## Cause

- The Select tool owns the box. The track drawing tool does not. Dragging previews and finishes the same pick (`trainworld/app/src/map/blueprintBox.ts:330-337,389-402`).
- **Below zoom 9 the box skips every station.** Track still qualifies when both ends are inside (`trainworld/app/src/map/blueprintBox.ts:614-648`, `trainworld/app/src/map/stationGeometry.ts:30`).
- At zoom 9 and above, the station's map point decides. Platform extent and whether the underlying track is built do not enter that test.
- Default mode keeps blueprints if any qualify, otherwise built pieces. Built track only excludes blueprints. Demand bubbles bypasses this box (`trainworld/app/src/game/blueprintPick.ts:72,85-97`, `trainworld/app/src/map/blueprintBox.ts:48-49,391`).
- Disabled blueprints qualify. Hidden ones do not (`trainworld/app/src/map/visibility.ts:99-113`, `trainworld/app/src/game/blueprintPick.ts:475-491`).
- Construct already keeps every picked blueprint station. Its price and button receive the same pick (`trainworld/app/src/ui/Blueprint.tsx:241-246,335`).
- The edit passes both lists through unchanged (`trainworld/app/src/game/lineActions.ts:247-248,267-269`, `trainworld/app/src/workers/clockEdits.ts:370`).
- Price and construction use the same simulation logic, which builds the supplied stations (`trainworld/sim/src/track/wasm/money.rs:296-298`, `trainworld/sim/src/track/wasm/links.rs:158-164,411-415,467-485`).
- I cannot confirm Anita's zoom from the report. The cutoff explains a large zoomed-out selection exactly.

## One rule

A selected area holds eligible track with both ends inside and eligible stations whose map points are inside, at every zoom. Keep the existing mode and visibility rules.

Construct, its price, Remove and Disable all start from that one selection. No search for stations along selected track.

**The orchestrator's call (12-29):** Remove and Disable follow the same selection at every zoom, as they already do from zoom 9 up. One area means one pick; a pick that depended on the button would be a second rule. Undo brings everything back. The selection bar must say how many stations are picked, zoomed out too, since their symbols aren't drawn there: check that it does, and if it doesn't, show the count it already shows from zoom 9 up (no new string). A removal that asks for a confirmation today still asks.

Say in the report whether a box over a whole big save (268 lines) stays quick while it is dragged at zoom 5: count the stations it goes through per move.

## Smallest change

- Remove the zoom condition around the station loop in `BlueprintBox.within` and update its comment. Keep the click and drawing thresholds.
- Keep the existing pick, Shift addition, price and Construct edit. No new state or simulation changes.
- Keep the existing station list. It includes platform stations, BRT stations and ports. Ordinary bus stops and route waypoints stay out (`trainworld/app/src/map/networkStations.ts:328-330,443`, `trainworld/app/src/workers/protocolState.ts:296-300,378`, `trainworld/sim/src/track/ferry.rs:89-91`).
- A half-inside station qualifies when its map point is inside. A platform crossing the boundary alone does not qualify. Construct already includes the other stops belonging to that same station (`trainworld/sim/src/track/wasm/joins.rs:115-127`).

## Docs and game check

- Rewrite **The Select tool**, especially Left drag and the selection bar (`trainworld/docs/ui-building.md:958-970,990-997,1064-1070`). Separate when stations are drawn from when an area picks them.
- On `player-typical.save` (`trainworld/checks/player-saves.json:2-6`), place blueprint track with a station, a disabled station and a blueprint station on built track. Leave another station just outside.
- Box the same area at zoom 10 and zoom 8. Check identical counts and prices. Construct once at zoom 8, verify all three inside stations and the selected track build, the outside station stays blueprint, and one Undo restores them.
- This is a proposed game check. I did not run it during the read-only review.

## Changelog

Constructing a selected area now builds its stations even when zoomed out.

## Strings

None.

## Production files

- `trainworld/app/src/map/blueprintBox.ts`

VERDICT: PASS. The selection already holds stations; the zoom cutoff goes.
