# T-6284 plan: a station clicked past a track end snaps onto it

Report 1797072876 (beta build mxjzd832, 12-12 10:54Z, Japanese): "when placing a station just past the end of
the track, correct it onto the track end as 0.4 did". No match in notes/repeats.md.

## Diagnosis

Two paths carry a click past a loose end, split by `SNAP_EDGE_PX` (15 CSS px; about 15 m at z16, 30 m at z15):

1. **Within 15 px of the end** the click is an edge hit on the dangling piece itself, clamped to its end
   (`trackSnap.ts:153` clamps `t`, `:160` records `pastEnd`, `:175` pushes it). So `near` is not empty and
   T-5296's `danglingEndSnap` never runs: it is a fallback gated on `!near.length` (`trackSnap.ts:177-181`). This
   is the usual case zoomed out, where 15 px covers the whole 30 m.
2. **Past 15 px, up to 30 m** (zoomed in, nothing else within 15 px): `danglingEndSnap` (`trackSnap.ts:225`) returns
   the end node. This path was intact in the beta.

In 0.4 (v0.4.7.2) path 1's clamped spot went through `roomSnap`/`roomNear` (0.4.7.2 `stationTool.ts:640`), which
slid it back onto the end node: "moved onto it". T-5793 (e5fd28afa, 12-08) deleted that slide on purpose (R43).
In the beta the clamped spot at the very end was then judged as an ordinary track spot: the app's guess
`layoutIssues` (stationSnap.ts, before 9d1404e85) found a 0 m gap to the end and returned `PlatformRoom:End`, so the
ghost showed a red refusal there (the old check line read "R43: 60 m from a dead end: refused, not moved"); the
sim's E14 then covered only within 5 m of the end with the old `anchor_clear_of` room rules.

**Already fixed on master** by T-6315 (9d1404e85, landed 12-12 19:24Z, after the beta and this report), which
widened E14 to "a click whose platform would reach a loose track end, or up to 30 m past it":
- app guess: `stationSnap.ts#layoutIssues` now hands a spot short of a ports-1 end to the end node's own check
  (the `end` branch), so the clamped end spot guesses as an end station;
- sim: `wasm/stations.rs#bare_end_at` -> `net/stations.rs#loose_end_reached` places an end station against the end
  for any edge spot whose platform reaches it; a spot at chainage 0 or L reaches it at once.

Nothing pins the past-end click itself: T-6315's tests click 40 m and 60 m short of the end
(`reach_tests.rs` `t6315_click_short_of_a_loose_end_places_an_end_station`), and T-5296 added no test.

## Simplest model

Invariant (E14): a station click whose platform reaches a loose end, or lies up to 30 m past it, lands as an end
station against that end; one owner, the sim's `loose_end_reached`, with the app's guess deferring to the end node.
That holds on master by reading. Nothing simpler than "no production change": the fault's owner was already fixed.
This task pins it with two assertions and one game run, then closes.

## Rules

E14 (enforced), R43 (the rule E14 is an exception to), R42 (room refusals the end station must still meet).

## Places that change

Tests only:
- `checks/t671-station-snap-check.mjs`, in the T-695 layout block: the spot a click past dead end 41 gives (edge 40
  at fraction 0) guesses no issues with a 200 m platform, as an end station (E14). Would have failed on
  9d1404e85^ (`PlatformRoom:End:41`).
- `sim/src/track/wasm/tests/reach_tests.rs#t6315_click_short_of_a_loose_end_places_an_end_station`: one more case
  in its loop, the click at the end itself (x = 0, chainage 0) with the pointer 20 m past it (x = -20), as the app
  sends a clamped past-end hit; it must place the end station flush, same assertions as the short clicks.

No test can fail on master: master already behaves. Both pass on master; say so in the report.

## Readers (grep)

| Thing | Reader | Owner |
|---|---|---|
| `danglingEndSnap` | `app/src/map/trackSnap.ts:179` | trackSnap.ts `snap` |
| `layoutIssues` | `app/src/map/stationTool.ts:914` (ghost guess), `:964`; `stationSnap.ts:165`; `checks/t671-station-snap-check.mjs:86,118-121,142` | stationSnap.ts |
| `bare_end_at` | `sim/src/track/wasm/stations.rs:468` (`planned_mid`), `:717`, `wasm/wedge.rs:646` | wasm/stations.rs |
| `tk.alts` (the click's tries) | `stationTool.ts:216`, `:876`; `tools.ts:791`; `stationAuto.ts:27,54` | trackSnap.ts `snap` |

Nothing moves or is shared; no open tree (t6323, t6389, t6345) touches these files or functions.

## Deletes

None.

## What the player will see

Nothing new against master: a station clicked just past the end of a track, up to 30 m, already goes on as an end
station against the end, its platform running back along the track, as in 0.4. Players on the beta see it from the
next beta build.

## Edit time

No change. No new scans; tests only.

## Derived state

None.

## Production files

- `trainworld/checks/t671-station-snap-check.mjs`
- `trainworld/sim/src/track/wasm/tests/reach_tests.rs#t6315_click_short_of_a_loose_end_places_an_end_station`

## Done

- `node trainworld/checks/t671-station-snap-check.mjs`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (the new case runs with the t6315 test)
- One game run (App logic row): a double track on a new game, click 20 m past its loose end at z16 (edge-hit
  path) and at z18 (`danglingEndSnap` path); both place an end station against the end. Fixture: `terminus_track`
  in reach_tests.rs for the sim; the layout block's edges 40/41 in the check.
- Then `tasks.py done T-6284 --outcome "fixed by T-6315 (9d1404e85); past-end click pinned"`. No changelog item:
  T-6315's `t6315-1` already covers it.

If the game run does not land the end station, stop and report the spot and the refusal: the cause is then in
the click path, not E14, and this plan does not apply.

## Estimate

About 20 minutes of one agent (two assertions, cargo run, one game run). T-6315's build took 22 minutes for a
far larger change. Builder: Gemini Neon (track work), or Sonnet; nothing here needs a design call.

## Not proposed

`danglingEndSnap` is a second copy of E14's 30 m reach in the app, reached only when no track is within 15 px, so a
click past a loose end with another track within 15 px goes to that track (R43: it is under the pointer) or is
refused with its reason. Folding it into the edge loop would give one copy, but changes no case a player
reported; not worth a task now.

VERDICT: simplest
