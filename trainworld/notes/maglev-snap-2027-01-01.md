# "Maglev and monorail cannot snap to built tracks" (T-8760)

Discord, 2027-01-01 19:02, on 0.6, no picture, no save. Diagnosed by reading the released code (tree
`.tw-trees/rel06`, 4728fa1f8). Nothing was run.

## Answer

- **No fault found for a type's own track.** Maglev joins maglev and monorail joins monorail through the same code as
  ordinary rail, ends and middles, built or blueprint.
- **Joining another type is refused by design (R109), and the game doesn't say so.** Over ordinary track the monorail
  or maglev tool shows no ring and no text. This is the likeliest meaning of the report, but it is a guess.
- **Nothing to put in the live repair as a bug fix.** A hint that says why is possible (below), as a small change of its
  own.

## The rule

R109, `docs/track-rules.md`: "Train, high-speed and tram track join one another; any other kind of track joins only its
own kind." In the app: `joins()` in `app/src/game/trackKinds.ts:43`, on `joinGroup` in `trackSpecs.ts` (train, high speed
and tram 0, busway 1, monorail 2, rubber-tired 3, cable 4, maglev 5). In the sim: `net/validate.rs` `check_node_with`.

## Case by case

Paths are under `app/src/map/` unless named.

| Case | Ordinary rail | Maglev, monorail | Decided at |
|---|---|---|---|
| (a) end of own type | snaps, yellow ring | the same | `trackSnap.ts:77` (`:129` for a double's loose end) |
| (a) middle of own type | snaps, red ring | the same | `trackSnap.ts:204`, then `railAt` `:39` |
| (b) beside own type | with "Snap beside track" on, blue ring | the same | `besideAt` `trackSnap.ts:559`, no type test |
| (b) beside another type | the same | the same | as above; sim `wasm/beside.rs` has no type test either |
| (c) joining another type | joins high speed and tram; passes over the rest | passes over all others, silently | `trackSnap.ts:77`, `:204` |
| (d) built or blueprint | no difference unless blueprints are hidden | the same | `visibility.ts` `nodeOff`, `edgeOff`, `slotHidden` |
| (e) track tool on a station | snaps to a station on track it can join | own type's stations only | `trackSnap.ts:77` |
| (e) station tool on track | the picked kind's track; Auto takes any kind offered | the same | `trackSnap.ts:192-196`, `stationAuto.ts` `kindAt` |
| (f) Ctrl held | snaps to nothing, on purpose | the same | `tools.ts:417` `freeClick`, `trackSnap.ts:52` |
| (f) waypoints | on track the line can run on | the same | `stopMarkers.ts` `canRun`, `runsOn` `trackKinds.ts:45` |

- "Exact" is a schedule setting. The track tool has no Exact mode, so Ctrl was read for that case.
- A beside route can still be refused on a bend: maglev needs a 100 m radius, monorail 30 m, train 25 m. The blue ring
  shows, then the ghost is red with the curve message.
- The real network: "Snap to real world network" isn't offered for monorail, rubber-tired metro or maglev
  (`real: null`, `trackKinds.ts:56-58`, button at `ui/ToolBar.tsx:255`). If "built tracks" means real-life track, this is
  what the player met. Also by design.

Checked as possible causes of (a) and ruled out by reading:
- The track type on an end reaches the page: `workers/stateRowsParts.ts:602` sends any type from 2 up (monorail 5, maglev
  8), and `clockSnapshot.ts` `nodeOf` keeps it. The comment in `game/types.ts:211` ("where it is a tram's (2 or 3)") is
  out of date.
- Track rebuilt to monorail or maglev: `net/edit.rs` `set_edge` marks both end nodes as changed, so their type is read again.
- Hidden types: monorail and maglev have their own bits in `visibility.ts:14` and `:91`.
- The route sent to the sim carries the type (`trackDraw.ts:281-287`, `workers/clockEdits.ts:55-63`). The sim's end code
  (`wasm/draw.rs` `resolve`, `branch_end`) has no type test.

## Was it so in 0.5.2.1?

The snap had the same three `joins` tests there (lines 71, 105, 147), and beside had no type test. **Maglev did not exist
in 0.5.2.1**: no maglev in its `trackKinds.ts` or `trackSpecs.ts`. Monorail was in the code but not offered to players
(`next: true` in `game/modes.ts:56`, hidden unless `nextRules()`). So 0.6 is the first version where players could meet
this, and it isn't a regression in the snap.

## What the player most likely means

(c): their network is ordinary track, they pick one of the new types, and it won't catch on. What they see:
- No ring and no reason. The end stays where they clicked.
- The texts exist ("Monorail track can only join other monorail track.", "Maglev track can only join other maglev
  track."), but they need the two types to share a point, and the snap never lets a drawn end do that. They show only
  for other edits, such as changing the type of track that is joined.
- The sim allows monorail and maglev to cross ordinary track on the level, so by reading, an end clicked on ordinary track may
  well be laid there, touching and not joined. Track laid along it is refused: "The new track would run on top of
  existing track."

Second guess: Snap beside is off, and they expected parallel track to catch. Same for every type.

## Smallest change, if wanted

Rule: when the track tool's pointer is on track it can't join, say which track it can join. It is a new hint, so it is a
choice and not a repair. Joining stays as it is.

- `trackSnap.ts:204`: where `joins` fails, and `railAt` finds that piece under the pointer, note the piece's type
  on the tool. Clear it at the start of `snap`. About 5 lines. Ends need nothing: the piece that ends there is found too.
- `toolMarks.ts`, the tag at `:362` (drawing) and the last branch at `:383` (before the first click): add a row with the
  reason when the spot is free, a type was noted, and there is no beside spot (`hoverBeside`). About 8 lines. Not red: the click is allowed.
- Text: no new strings. Of the two types take the one with the higher `joinGroup`, as `validate.rs:618-630` does, and use
  `describeIssues(["JoinsOwnOnly:Monorail"])` and its like (`game/issues.ts:129-134`, cable at `:56`).
- Test: a unit test of the choice of text by pair of types (none for train with tram; the monorail text for monorail on train and for train on
  monorail), then one game run with a screenshot of monorail over ordinary track.

**Risk in a live repair:** low for saves and track, since only a tag changes. The cost is noise: the row also shows whenever a route
is drawn across other track and the pointer passes over it. That wants a look in the game first, so leave it out of
0.6.0.1.

## The one thing for a game run

Lay and construct a double monorail and a double maglev, then with the same type picked hover and click an end and a
middle. Expected: yellow ring at the end, red in the middle, and the new piece joined. One Rust test
already has the sim accept maglev drawn on from a maglev blueprint's end (`wasm/ramp_tests.rs` `from_stub`, `:112` and `:165`). No check was found
for the middle, for monorail, for built track or for the pointer's snap. If any of it fails, the fault is real, is not visible
in the code read, and T-8760 goes back into the live repair.

It would also help to ask the player which type of track they were trying to join.
