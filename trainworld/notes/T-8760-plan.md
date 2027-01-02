# T-8760 plan: maglev and monorail join their own track, and track that can't be joined says so

Written 2027-01-01 against master, by reading only. Diagnosis: `notes/maglev-snap-2027-01-01.md`. A Discord player on 0.6
says maglev and monorail cannot snap to built tracks. By reading, each joins its own type as ordinary rail does; over another type the
track tool shows nothing. Not for the live repair (T-8758). One landing, two steps.

**Step 2 adds a tag nobody has approved.** It waits for Anita's yes ("Not asked for"). Step 1 doesn't.

## Step 1: one game run, before any code

Shows whether the bug is real. In the builder's tree, with `checks/play.mjs` on a new sandbox city, on open ground:

1. Tick Monorail and Maglev in the Modes window (the gray plus in the track bar).
2. Draw a double monorail and a double maglev, 2 km each and well apart, on the ground. Construct both.
3. With the same type picked, at each track's end and then its middle: hover, read `state.snapAt()` and `see.feedback()`,
   then click it as the start and draw 1 km away on a gentle angle.

Each of the four must show a dot (yellow at the end, red in the middle), and the new piece must share a node with the built
track (`state.edgesFrom()`), with no refusal. A typo or setup slip may be repeated once.

**If one of the four fails: stop and report**, with the type, end or middle, what `snapAt` gave, the tag or refusal text and
a screenshot. Don't look for a fix and don't start step 2: the bug is then real and goes back to the orchestrator for the live repair.
A curve refusal at a sharp angle is not a failure (maglev needs 100 m): draw that one straighter, once.

**If all four pass**, save the results in `notes/T-8760.md` and go on to step 2 if Anita has said yes, else report.

## Step 2: the tag

**Rule, as a player meets it:** rest the pointer with the track tool on track you can't join, and a tag says what that track joins.
Exceptions: none.

**When it shows.** All of these, for every track type:
- The pointer has rested `REST_MS` (250 ms, the select tool's resting hover) since it last moved. Drawing across other track never
  shows it, as the pointer is moving. Any move hides it at once.
- Nothing else takes the spot: the snap is open ground, there is no spot beside track (`hoverBeside`), no real-network or
  road route or ring, and Ctrl isn't held for a free click.
- The pointer is on drawn track, by the reach that would snap it if it could be joined (`railAt`), of a type
  `joins()` refuses. Hidden track doesn't count. A track's end is covered, since its piece is drawn up to there.

**Starts and ends need no rule of their own.** Track is drawn click by click, and a click doesn't move the pointer. So a start
or end clicked on such track shows the tag 250 ms after the pointer stopped, and keeps it until the pointer moves.
A tap on a phone counts as a rest. Height isn't looked at, as it isn't when track snaps.

**Which text.** The type with the higher join group, as the sim picks for the same pair (`check_node_with`), so a pair has one
text everywhere. Through `describeIssues` with `JoinsOwnOnly:<Kind>`. All five texts exist:

| Pair | Text (reused) |
|---|---|
| maglev with anything else | Maglev track can only join other maglev track. |
| cable with anything but maglev | A cable can only join another cable. |
| rubber-tired with train, high speed, tram, busway, monorail | Rubber-tired metro track can only join other rubber-tired metro track. |
| monorail with train, high speed, tram, busway | Monorail track can only join other monorail track. |
| busway with train, high speed, tram | Busways can only join other busways. |
| train, high speed, tram with one another | none: they join |

**Look.** One more row in the tag by the pointer: after the price while drawing, alone before the first click. Not red and
no dot, since the click is still allowed.

### Model and invariant

The tool keeps one fact, `rested`: the pointer hasn't moved for `REST_MS`. The text is worked out when the tag is
drawn, from the map as it is then. **Invariant: the tag names track that is under a resting pointer now.** Keeping the found
type instead would need clearing after every edit, undo and type change. Finding it in `snap()` would run on every move, over the
whole network on the views that have no near-pointer lookup. Showing it with no rest flickers.

### Changes

- `app/src/map/trackSnap.ts`: new `cantJoinAt(tk, px, py)`: the nearest piece under the pointer that `joins()` refuses, as
  the type to name, else null. Uses `edgesNear` and `railAt`; null where `pointerLocal` gives no spot, as `besideAt` does.
- `app/src/map/tools.ts`: `rested` and its timer. `move` clears both and, for the track tool, starts the timer, which
  sets `rested` and repaints. The leave-map handler clears both. `reset` does not: a run ending moves no pointer.
- `app/src/map/toolMarks.ts` `placeMarks`: when `rested` and nothing takes the spot, ask `cantJoinAt`. Add the row to
  the drawing tag, or show it alone where the tag would be hidden. One place works out the row, both branches use it.
- `app/src/game/issues.ts`: new `cantJoinText(a, b)`, the text for two specs or empty. The only place in the app that picks it.
- `docs/ui-building.md`, "Drawing track", **Joining track**: one sentence with the rule.

### Stops and waypoints: no change

Adding a stop or waypoint on track the line can't run on already says so ("Monorails can't run here."). It stays
different on purpose: that click is refused, so the text shows at once, and it is about running, not joining (a tram line
may use train track, R26).

## Readers

| What | Where | Owner after |
|---|---|---|
| `joins` | trackSnap.ts:77, :129, :204; trackKinds.ts:45 | unchanged; `cantJoinAt` is a new reader |
| `railAt` | trackSnap.ts `snap`; xoDrop.ts, toolDelete.ts, lineTool.ts | unchanged |
| `REST_MS` | hoverRest.ts:152; travelTime.ts:178, :218 | hoverRest.ts; tools.ts is a new reader |
| `hoverBeside` | tools.ts:207, :209, :536, :570; toolMarks.ts:323; trackDraw.ts, toolTouch.ts, trackReach.ts | tools.ts `move` |
| `JoinsOwnOnly:*` | issues.ts:56, :129-134; issueTexts.test.ts:25 | issues.ts |
| `snap` | tools.ts:443, :566; trackDraw.ts:41; toolTouch.ts:51; stationAuto.ts:22; stationTool.ts:206 | not changed |

## Deletes

Nothing is replaced. The comment on `TrackNode.kind` in `app/src/game/types.ts` ("where it is a tram's (2 or 3)") is wrong since
monorail: correct it in the same landing, and its copy in `app/src/workers/protocolState.ts`.

## What the player will see

With the monorail tool, resting on ordinary track shows "Monorail track can only join other monorail track." Moving on
hides it. Nothing changes in what snaps, what a click lays, or what is refused.

## Not asked for

- The tag itself. Ask Anita: when a player rests the track tool on track it can't join (monorail on ordinary track, say), should a small
  tag say "Monorail track can only join other monorail track."? Today nothing is shown, and a player took that for a bug.

## Edit time, derived state, rules, goals

- **Edit time:** none. No edit, preview or snap does more work. A pointer move clears and sets a timer. The lookup runs
  only at rest, each time the tag is drawn, over pieces near the pointer.
- **Derived state:** none.
- **Track rules:** 0 rows added, 0 removed. R109 already says it.
- **Goals:** no refusal, rollback or undone edit is added.

## Production files

- `trainworld/app/src/map/trackSnap.ts#cantJoinAt` (new function)
- `trainworld/app/src/map/tools.ts#Tools#move`
- `trainworld/app/src/map/toolMarks.ts#placeMarks`
- `trainworld/app/src/game/issues.ts#cantJoinText` (new function)
- `trainworld/app/src/game/types.ts#TrackNode`
- `trainworld/app/src/workers/protocolState.ts#ClockNode`
- `trainworld/app/src/map/pointerWork.test.ts#game#moves`
- `trainworld/docs/ui-building.md`
- `trainworld/notes/T-8760.md` (new)

## Checks

- **First, on the untouched tree:** `npm run test:ts --prefix trainworld/app src/map/pointerWork.test.ts`. This plan ran nothing, so
  master's result isn't known. If it fails there, report that and go on.
- **Unit test:** rows in the `moves` table of `pointerWork.test.ts`, citing docs/ui-building.md "Drawing track". They must show:
  - `cantJoinAt` names monorail for the train tool on monorail track and for the monorail tool on train track, and maglev for monorail with maglev
  - null for tram on train track, for a type on its own track, on open ground and on hidden track
  - distant track adds no work, which the table already counts for each row
- **Typecheck:** `tsc --noEmit` in `trainworld/app`.
- **Game run, in step 1's open game** (reload after the edits), with one train track added:
  - monorail tool resting on the train track, before the first click and while drawing: `see.tags()` has the text both times; one screenshot
  - a pointer drawn across that track without stopping: no such tag
  - the same spot with "Snap beside track" on: no tag, the blue ring as before
- **Done:** all of the above pass and the docs sentence is in. No Rust, WASM interface, benchmark or standing check.
- **Strings:** 0 new, 5 reused. **Changelog:** one item, area `track`, for step 2 only.

## Estimate

An estimate from the size of the work, not from a matching landed task: step 1 about 15 minutes, step 2 about 45, so about 60 in
all, with about 15 minutes of game checks. Builder: Gemini Neon.

VERDICT: simplest
