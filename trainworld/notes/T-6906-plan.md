# T-6906: snap beside the nearest track, passing tracks included

**Changed while building (orchestrator, 12-28, after Neon's first review):** the run, the side and the stretch are worked out once (`beside_lie`) and the gap, the start and the laid track all take them from there; a start with no piece of its own begins its stretch at the run's piece nearest the start; pieces that aren't connected use the whole run; `besideAt` ranks by the signed distance to the outer track (not "at least 0") and turns metres into pixels with `kAtY` and `tk.pxPerMetre`.

Read on master, 2026-12-28, by code; not run. Anita, 12-17: "i'd like to be able to snap next to any single track. really.
including like passing tracks." T-6905 made the gap clear the outermost track. Three things are left.

## Present state

- **Other side.** `beside_gap` (`sim/src/track/wasm/beside.rs`) adds the furthest track on either side of the line (`run_outer`,
  the largest absolute offset). Double track with a passing track on its north side only: new track on the south side is laid as
  far out as if there were one there too, 8 m from the nearest rail at 4 m spacing.
- **Further along.** `run_outer` looks at the whole run, which `run_through` extends through every plain joint. A passing track at
  a station kilometres away pushes the new track out here as well.
- **Reach.** The page (`app/src/map/trackSnap.ts#besideAt`) measures its 40 px from the piece's middle line, so zoomed in on wide
  track a pointer right beside the outer track finds nothing. It has its own copy of the same largest offset.

## The rule

Track snapped beside other track lies one Track spacing from the outermost track on its own side, along the stretch it is beside.

## The change

1. `run_outer` takes a side and a stretch. The side is the start's, as `beside_gap` already gets it (+1 left of `ea` from a to b),
   turned round where the run goes through `ea` the other way (`rev`). An offset counts as `offset * side`, at least 0. Side 0 (not
   known, or the fallback through `eb` alone) keeps the largest absolute offset.
2. The stretch is the pieces of `run` from `ea` to `eb`, both included; `ea` alone where `eb` is not in the run. `run_asides` is
   still worked out over the whole run, so its zero stays where it is.
3. `besideAt`: the outer offset is the one on the pointer's side of the segment (offsets are left of a to b, local y runs
   south; `trackDraw.ts` has the same sign near "m left of the way out"). The distance compared with `BESIDE_PX` is the one to
   that track: the distance to the middle line minus the offset in pixels, at least 0. Ask `edgesNear` for `edgePad(n)` more.
4. Correct the comment above `besideAt` and the Snap beside lines in docs/ui-building.md if they say otherwise.

About 25 lines, no new state. `besideAt` runs on each pointer move over the few pieces near it, as now; `run_outer` looks at fewer
pieces than today.

One effect to know: while the end is dragged past a wider part of the run, the whole ghost moves out to clear it, its start too
(4 m for one passing track). Today a start stays put however the end moves (T-5437, said at `line_at`); correct that comment. Its
side never changes. Letting the start stay and the line bend out instead was looked at: the turn-in picks its place by radius
and could run through the passing track.

## Checks (a sim part and a page part: Rust tests, typecheck, one game run)

- `wasm/beside_tests.rs`, in `beside_start_stays_put` or beside it: double track with a passing track on one side at a station.
  `beside_gap` for one new track is 6 m on the plain side and 10 m on the passing side (4 m spacing) next to the station, and 6 m
  on both sides on plain track 2 km away. The same drawn the other way round (piece reversed) gives the same.
- The existing beside and bundle tests pass unchanged: `python trainworld/tools/agent_cargo.py test beside`, then `test bundle`.
- One game run, zoomed in on such a station: snap on both sides, with a screenshot.

## What the player sees

New track fits snugly at the Track spacing on either side, and a passing track elsewhere on the line changes nothing. Zoomed in,
the snap also takes a pointer beside an outer track. No text.

## Stop and report if

- An existing beside test expects another gap.
- It needs a change in `lineTool.ts`, `wasm.rs`, `lines.rs` or `params.rs`.
- The drawn blue band (`toolMarks.ts`) looks wrong at high zoom because the snap now reaches past it: report it, don't widen it.

## Production files

- `trainworld/docs/track-and-service.md`
- `trainworld/sim/src/track/wasm/beside.rs#beside_gap`
- `trainworld/sim/src/track/wasm/beside.rs#run_outer`
- `trainworld/app/src/map/trackSnap.ts#besideAt`
- `trainworld/docs/ui-building.md`

## From the check (12-28), part of the build

- docs/track-and-service.md, near line 622: "the run's widest piece decides" goes, the new rule takes its place. The T-5437 comments in
  beside.rs at `line_at`'s callers (about lines 84 and 221) change with it.
- No new test function: extend `beside_start_stays_put` (R5 has its 5 named checks already).
- Game run: a double with a passing track on one side, laid with the game's own tools; if it doesn't reproduce in 2 runs, stop and report
  the shape you need.
- `besideAt`: ground metres to pixels with `kAtY(fy) / at[2]`, not raw `/ at[2]`. `run_outer`: slice from the smaller to the larger index, so a
  drag backward works.
- The start shifts out with the ghost when the end is dragged past a wider part: agreed, its side never changes.
