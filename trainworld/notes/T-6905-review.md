# T-6905 review: Snap beside at one Track spacing

The change itself is the simpler model. It removes the 12 m floor and the copy of station jogs that only worked on straight track, and it leaves one owner for each job: `beside_gap` sets the gap and the station's stored spread pushes the track clear. Kept rails, undo and the edit-time cost hold up. The remaining gaps are about which beside tracks the station pushes: two cases still let a beside track run through a platform at 4 m. All findings below are read from the code; I ran nothing.

## Findings

**1. PLAN CHANGE: a beside track that starts or ends alongside a platform is never pushed. At 4 m it sits inside the platform.**
- `apply_spread_updates` (`ops.rs:228-229`) finds the station, and `added_track_pushes` builds its lanes with `lanes_around_in`.
- That skips any nearby piece whose corridor does not cover the whole platform span: `if !whole ... continue` at `net/spread.rs:471-475`. A new piece with a loose end next to the platform is not whole, so it never becomes a lane.
- `beside_delta` therefore finds no added lane, and no push is stored. `added_track_pushes` runs with `Room::Squeeze` and `.expect` (`lanes.rs:65-68`) and never calls `strips_clear`, so nothing refuses the track either.
- The other order is not symmetric. Placing a station after such a track goes through `strips_clear`, which is written for exactly this rail ("A rail starting partway along a strip", `lanes.rs:149-150`), and refuses it.
- Example: Track spacing 4 m, a single drawn beside a single, ending 50 m into a side platform that faces it. The new track lies 4 m from the platform track; it needs 10 m (`TRACK_PITCH_M` + `PLATFORM_STRIP_M`). Under the old 12 m floor a single cleared it.
- This is her "drawing near station boxes" situation, and it is the case the plan's stop rule told the worker to stop and report. The new test draws x 0 to 4000 across a station at 2000, so it never meets this case.
- A fix needs a rule decision: refuse (`BesideNoRoom` or `NoRoomToSpread`), shorten the line, or let a partial lane be pushed. Any of these changes what the plan says, so it goes back to the orchestrator.

**2. PLAN CHANGE: stations are looked up only through the run's bundle id, so some stations on the run, and on a run nearby, are missed.**
- `bundle_stations_near` (`lanes.rs:29`) keeps a nearby piece only if `same_bundle(e, f)`. `beside_bundle` misses pieces in three ways:
  - It takes the first bundle found on the run (`route.rs:169`). Run pieces already in a different bundle keep that bundle (`route.rs:177`, filter `!d.bundle.is_some()`).
  - Run pieces the route's own edit touches stay out of the bundle (`route.rs:174`, `touches`), for example the piece split by a start on the track.
  - Pieces of another run that the new track passes are never in its bundle.
- A station on any of those pieces is not found, so the beside track gets no push past its platform.
- A real case: a long beside track drawn over two stretches that earlier beside drawing or a Double up had already put in separate bundles. A T-6904 joined run across a branch node can do the same.
- `lanes_around_in` has no bundle filter, so placing the station afterwards does push the track. Both orders then disagree, against the "both orders" rule (R90).
- Simplest fix: drop the `same_bundle` test in `bundle_stations_near`. The grid lookup already keeps the search local, and the lane solver decides what actually moves. The plan's step 3 names the `same_bundle` filter, hence PLAN CHANGE.

**3. Nit: the app's hover ring no longer sits where the sim puts the line for anything wider than a single.**
- `besideAt` (`trackSnap.ts:525`) pulls the spot to `trackSpacing` from the piece's centre line.
- The sim's line is `beside_gap` from that centre line, which is `route_pitch` plus both outer offsets. For a double beside a double at 4 m that is 8 m, against the ring's 4 m.
- The sim still places the start and end itself (`beside_start`, `line_at`), so nothing is wrong in the result; the ring is just off for the default double. Using `trackSpacing` plus a half pitch for each double would match.

## The five areas you asked about

1. **Platforms:**
   - A straight or curved station whose platforms span the whole beside piece is handled: the new piece is a lane, and `beside_delta` adds the nearest kept lane's stored push plus the shift difference. The signs are right (`.map(turned)`, then `shifted_tracks` with `l.turned ^ rev`).
   - A station placed after the track is drawn is handled by the normal Place spread.
   - Failing: track ending beside a platform (finding 1), and stations on the far run or on a differently bundled run piece (finding 2).
2. **Kept rails:** pass. For a kept lane, `nearest_kept` returns the lane itself, so `stored` is 0 and the delta is 0 (`lanes.rs:282-294`). Only the new piece gets extra pushes.
3. **Undo and station edits:** pass.
   - Spreads are recomputed only on forward edits (`reroute.rs:96`, `:177-181`). Undo restores the recorded `Op::Spread`.
   - Moving, resizing or deleting the station re-solves or drops its spread, and the beside lane is a live lane, so the push follows.
4. **Edit time:** pass.
   - `bundle_stations_near` is one grid lookup per new piece.
   - `Op::Spread` is only emitted when `extra` is non-empty (`lanes.rs:70`), so the whole-save pricing applies only to previews that really push a track.
   - New side cost: every beside, express-pair and Double up preview now has a non-empty `plan.added`, so `anchor_follow_ops` runs on it. That is local work over `der.edges` only. The Asia timing is still owed.
5. **App:** no other reader of the old 12 m is left. `BESIDE_PX` (40 px band), `ComplexMap` `BUNDLE_M` and the flyover's 12 m `GAP` are unrelated.

## A side effect to check in the full suite (not a finding)

The new branch in `walk` (`ops.rs:1128`) catches every new piece that has a bundle, which is what plan step 3 says. That means more than Snap beside now goes through `added_track_pushes`:
- Double up pairs (`crossings.rs:812`): a pair drawn through a station is now pushed clear of side platforms. This is consistent with R16 but was not planned or tested.
- Express quads (`route.rs:1460`).
- The stub piece made by drawing on from a dead-end station (`draw.rs:183`).

Any doubling or express test near a station that changes its expected result is a stop-and-ask under the test rule.

VERDICT: FIX - 3 findings (PLAN CHANGE: a beside track ending alongside a platform goes unpushed; PLAN CHANGE: drop the same_bundle filter in bundle_stations_near)
