# T-8760 plan: track that the tool in hand can't use says so

**Call made mid-build, 01-02 01:02 (orchestrator, to whynot):** Opus reviewed your work (artifacts/trainworld/review/whynot-T-8760-final-20270102010032084415-opus.md, read it whole): two findings, both to fix as it says. 1: the station tag compares the build level with the track's height at the picked point, not with the piece's level range, and the height counts while the nearest piece is chosen; the same in the red refusal in toolMarks.ts; add ramp rows to pointerWork.test.ts (silent at the far level's end, text at the matching level). 2: wrongTrack looks on tk.snapMap: let trackPoint take the map, today's map as the default for lineTool.ts and trackReach.ts; add a row with moved blueprint track. Then typecheck, pointerWork.test.ts, gates, and one game look at a ramp. Report in at most 8 lines.

Written 2027-01-01 against master, by reading only. Diagnosis: `notes/maglev-snap-2027-01-01.md`. Check: `notes/T-8760-check.md`
(pass with fixes, made before stations were added; its gaps are taken in below). A Discord player on 0.6 says maglev and monorail cannot
snap to built tracks. By reading, each joins its own type as ordinary rail does; over another type the tools show nothing.

**Approved.** Anita, 2027-01-01 19:33, asked about the track tag: "yeah sure, can do the same for stations that people are putting on
incompatible types of track".

**Not in this plan:** the game run that shows whether maglev and monorail join their own track. It is done in the tree rel601fix. If it
finds a fault, that goes to the live repair; this plan stands either way.

## The rule, as a player meets it

Rest the pointer with the track or station tool on track it can't use, and the tag says why. Exceptions: none.

**Shared by both tools:**
- The pointer has rested `REST_MS` (250 ms) since it last moved. Moving hides it at once, so drawing across other track never shows it.
- The tool found nothing to snap to there, and Ctrl isn't held.
- The nearest drawn track within the tool's own snap reach (8 px for track, 15 px for stations, which is the "right beside") is of a type
  the tool can't use: `joins()` refuses it for track, its family differs for a station. Hidden track doesn't count.

**Track tool only:** also no spot beside track, and no real or road route or ring. Each of those is something a click would use.
**Station tool, after its first click on open ground:** the second click only sets the direction, so the spot that counts is the first
end. If the sim refuses the station and its first end is on such track, the red tag gets the reason as a second row, with no
rest needed. This is also how a phone shows it, since there the first tap places the first end.

## Stations today (by reading)

| Station picked | On or beside | Today | With this plan |
|---|---|---|---|
| any kind on track | its own family's track | snaps, or a red refusal with its reason | same |
| train | tram, monorail, rubber-tired, maglev, cable, busway | as open ground (below) | tag |
| tram stop | train, high speed, monorail, rubber-tired, maglev, cable, busway | as open ground | tag |
| monorail, rubber-tired, maglev, cable | any other type | as open ground | tag |
| bus | any track but a busway | goes by roads, bus routes and busways; red "Place bus stations beside a road" if none | same |
| port | any track | goes by the shore, with its own texts | same |
| Auto | any track | picks the kind that fits; a mode the game has track of is always offered | same |

**As open ground** means: a ring and "Click to start a station here". Two clicks lay a station with its own new piece of track. Crossing
the old track on the level is refused with "Another track crosses the platform here."; along it, "The new track would run on top of existing
track."; clear of it in height or to the side, it is built as a second station. None of these says the types don't fit. All stay as they are.

Auto never starts an open-ground station, and no station is placed while drawing track, so neither needs anything.

## Which text

**Track tool:** the type with the higher join group names the text, as the sim picks for the same pair (`check_node_with`). Through the
exported `describeIssues` with `JoinsOwnOnly:<Kind>`. All exist:

| Pair | Text (reused) |
|---|---|
| maglev with anything else | Maglev track can only join other maglev track. |
| cable with anything but maglev | A cable can only join another cable. |
| rubber-tired with train, high speed, tram, busway, monorail | Rubber-tired metro track can only join other rubber-tired metro track. |
| monorail with train, high speed, tram, busway | Monorail track can only join other monorail track. |
| busway with train, high speed, tram | Busways can only join other busways. |

**Station tool:** `stopMarkers.otherTrack` with the picked kind's mode, the text the stop tool already shows: "Trains can't run here.",
"Trams...", "Monorails...", "Rubber-tired metros...", "Maglevs...", "Cable cars can't run here." One case needs a **new string**,
since trams may run on train track (R26):
- `tools.tramStopTrack`, a tram stop on train or high-speed track: **"Tram stops can only go on tram track."**

**Look.** One row, not red. Track tool: after the price while drawing, alone before the first click. Station tool: in the place of "Click to
start a station here", so the tag doesn't say two opposite things; the ring and the trips rows stay and the click still works. The "too
far" refusal and the real-route texts keep the tag to themselves.

## Model and invariant

One fact is kept, `restedAt`: the pointer's screen point when the timer last ran out. The pointer rests while it is still there. Nothing
clears it, so no Stop, tool switch, reach mode or map exit can leave it stale. **Invariant: the tag is worked out when drawn,
from the track at the spot now.** Keeping the found type would need clearing after each edit, undo and type change. Finding it in
`snap()` would run on every move.

## Changes

- `app/src/map/wrongTrack.ts` (new): `wrongTrack(tk, px, py)` gives the text or null for the tool in hand. It asks the existing
  `trackPoint` (lineTool.ts) for the nearest piece, then the tool's own test, then the text. If the nearest piece is usable: null.
- `lineTool.ts` `trackPoint` and `trackSnap.ts` `railAt`: an optional reach in px, 8 as now when left out.
- `tools.ts`: `restedAt`; `move` starts the timer after its early returns, for the track and station tools. When it runs out it keeps the
  point and repaints.
- `toolMarks.ts` `placeMarks`: the row, in the track branches, the open-ground branch and the red `freeGhost` tag.
- `toolTouch.ts` `touchStop`: for track, clear `hover` with the `reset`, as `touchBack` does. Without it the tag (and today's ring) stays
  after Stop on a phone.
- `app/src/i18n/messages/en.json` and `context.json`: the new string with its note; the note of `stopMarkers.otherTrack` also names stations.
- `docs/ui-building.md`: one sentence in **Joining track**, one in "Placing stations", **On open ground**.

**`game/issues.ts` isn't touched.** sometracks also holds `en.json`, `context.json` and `docs/ui-building.md`: one or two lines each here,
in other places, so they merge. Of the map files above it holds none.

## Readers

| What | Where | Owner after |
|---|---|---|
| `trackPoint` | lineTool.ts:147, :151; trackReach.ts:40 | lineTool.ts; wrongTrack.ts is a new reader |
| `railAt` | trackSnap.ts:205; lineTool.ts:166; toolDelete.ts:74; xoDrop.ts:69 | trackSnap.ts |
| `REST_MS` | hoverRest.ts:152; travelTime.ts:178, :218 | hoverRest.ts; tools.ts is a new reader |
| `stopMarkers.otherTrack` | stopMarkers.ts:871 | i18n; wrongTrack.ts is a new reader |
| `JoinsOwnOnly:*` | issues.ts:56, :129-134; issueTexts.test.ts:25 | issues.ts, unchanged |
| `joins` | trackSnap.ts:77, :129, :204; trackKinds.ts:45 | unchanged; wrongTrack.ts is a new reader |
| `freeFirst` | toolTouch.ts:164 | stationFree.ts, unchanged; toolMarks.ts is a new reader |

## Deletes

Nothing is replaced. The comment on `TrackNode.kind` in `app/src/game/types.ts` ("where it is a tram's (2 or 3)") is wrong since monorail:
correct it here. Its copy in `workers/protocolState.ts` is held by sometracks: leave it, and say so in the report.

## What the player will see

With the monorail tool, resting on ordinary track shows "Monorail track can only join other monorail track." With a monorail station,
"Monorails can't run here." With a tram stop on train track, "Tram stops can only go on tram track." Nothing changes in what snaps, what
a click lays, or what is refused. **Not asked for:** nothing.

## Edit time, derived state, rules, goals

- **Edit time:** none. A move sets a timer. The lookup runs when the tag is drawn at rest, over pieces near the pointer.
- **Derived state:** none. **Track rules:** 0 rows added, 0 removed (R26 and R109 already say it).
- **Goals:** no refusal, rollback or undone edit is added.

## Production files

- `trainworld/app/src/map/wrongTrack.ts#wrongTrack` (new file)
- `trainworld/app/src/map/lineTool.ts#trackPoint`
- `trainworld/app/src/map/trackSnap.ts#railAt`
- `trainworld/app/src/map/tools.ts#Tools#move`
- `trainworld/app/src/map/toolMarks.ts#placeMarks`
- `trainworld/app/src/map/toolTouch.ts#touchStop`
- `trainworld/app/src/game/types.ts#TrackNode`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/app/src/map/pointerWork.test.ts#game#moves`
- `trainworld/docs/ui-building.md`
- `trainworld/notes/T-8760.md` (new)

## Checks

- **First, on the untouched tree:** `npm run test:ts --prefix trainworld/app src/map/pointerWork.test.ts`. This plan ran nothing, so
  master's result isn't known. If it fails there, report that and go on.
- **Unit test:** rows in `moves` of that test, citing docs/ui-building.md "Drawing track" and "Placing stations". Each compares the whole
  text, so a wrong key can't pass as the fallback text:
  - track tool: train on monorail and monorail on train give the monorail text, rubber-tired on train the rubber-tired one; tram on train,
    own type, open ground and hidden track give null
  - station tool: monorail station on train track, train station on tram track, tram stop on train track (the new string); own family gives
    null; 12 px beside the track the station tool answers and the track tool doesn't
  - distant track adds no work, which the table counts for each row
  - If `wrongTrack.ts` can't be imported in that test because of `lineTool.ts`, move `trackPoint` as it is to `trackSnap.ts`.
- **Typecheck:** `npx --prefix trainworld/app tsc --noEmit`, or by the runner's own route where that is refused.
- **Game run** (`checks/play.mjs`, new sandbox city, one built train track and one monorail track), by `see.tags()`:
  - monorail tool resting on the train track, before the first click and while drawing: the text both times; one screenshot
  - a pointer drawn across without stopping: no text; "Snap beside track" on: the blue ring, no text
  - monorail station resting on the train track: the text in place of "Click to start a station here"; after the first click there, on the
    level, the red tag has both rows; one screenshot. Auto at the same spot: a train station's ghost, no text
  - touch: tap the train track with the monorail tool, wait, tap Stop: the tag goes
- **Done:** all of the above pass and the docs sentences are in. No Rust, WASM interface, benchmark or standing check.
- **Strings:** 1 new, 6 reused. **Changelog:** one raw item, area `track`; the orchestrator decides if a tag is worth a line.

## Estimate

From the size of the work, not a matching landed task: about 70 minutes, about 15 of them game checks. Builder: Gemini Neon.

VERDICT: simplest

## Decided after the second check (T-8760-check2.md, 01-01)
- `restedAt` is cleared on `move()`, camera moves included, before the timer starts; the timer does nothing unless the track or station tool is
  on and reach mode is off.
- On a phone the first tap with the track tool shows the tag too: the lone tag is the fallback whenever no other tag is shown, also with
  `tk.start` set.
- **Stations: the tag never shows where a click would work.** Track on another level than the one being built is skipped; a refused first end
  gets the reason only when the track it is on is on the same level.
- `wrongTrack` gives nothing when `edgesNear` gives null (zoomed far out), so it never scans the whole network.
- The new key goes in its alphabetical place in en.json and context.json; run checks/i18n.mjs.
- Step 1 is done (01-01, 0.6's code): double monorail and double maglev join their own type at the end and the middle, both ways, eight of eight.
