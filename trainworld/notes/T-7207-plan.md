# T-7207 plan: a platform on a parallel track beside a station builds again

**Call made mid-build, 12-20 01:21 (orchestrator, to t7207):** Review findings: artifacts/trainworld/review/t7207-review.md. Mid-build call on its PLAN CHANGE (test expectation only, no rule): in t6578, keep rails only outside the deleted station's own room and pin push s to the remaining span, as the review sets out; the 1.1 m west-end move is the deleted station's room going away, which is right. Block 4 of t7207's test: the short passing loop now builds, so assert it (rc 0, no issues) rather than only record it. Fix the rest of the findings, rebase onto master (agent-tree.mjs rebase t7207), run your full tests (agent_cargo.py test --full) and report. Ask before changing any other expected result.

**Call made mid-build, 12-20 01:40 (orchestrator, answering t7207's question 1):** Option 1: the setup removes the wrong track because of a stale id, so fix the setup (remove rows[2].0 before rows[1].0, or read the ids fresh after the first removal) so it removes the two tracks it means to, and keep assert_ne! unchanged. Note it as a mid-build call, rerun the full suite and report. Question: "In t6554_delete_track_at_station_keeps_old_rails_and_pushes (spread_tests.rs:1903-1906), removing rows[1].0 then stale rows[2].0 actually removed track 1 and track 3 (because set_node_platforms reuses ids 0..2 for tracks 0, 2, 3), leaving track 2 facing the middle gap. Master passed assert_ne!(after, before) only because it recentered [+3,+3,-3,-3] to [0,0,-6,-6]; under T-7207 the middle gap is still faced so pushes stay [+3,+3,-3,-3]. Options: (1) remove rows[2].0 before rows[1].0 so tracks 2 and 1 are both removed, keeping assert_ne! unchanged; (2) leave setup as-is and change the assert. I "

Written 12-20 against master 368f66eb0 by a read-only planner. Paths are under `trainworld/sim/src/track/` unless they
start with `trainworld/`. Nothing here was run.

**Read first (9c).** The cause below is read from the code, not from the player's save or picture. Report
1797712286-9cc4e48e has one picture on the server that nobody has fetched. Before launch, the orchestrator can run
`venv/Scripts/python.exe trainworld/tools/ops/feedback.py 1797712286-9cc4e48e --shot` to check the shape: a side
platform with a track laid beside it. The plan fixes the regression that T-6769 (12-17) and T-6905 (12-18) brought in,
which shipped in 0.5.0.4. A parallel track joined back to the line just past the platform may still be refused by a
second fault (see Gaps). So her goal "wherever 0.4 allowed it" may only be partly met, and the report must say which.
**Goals (9b):** no refusal or rollback is added, and Track 9 gets more true: today the station is refused although no
track has to move apart.

## Cause
- In 0.4, Snap beside laid the new track at least 12 m out (`BESIDE_SPACING`), and before T-6769 Add a track laid it
  10 m out beside a side platform. In both cases the room was in the track's laid offset. A platform added on that
  track facing the station's platform found its gap already wide enough (`deficit` <= 0), so nothing moved.
- Since T-6769 and T-6905, the new track is laid one Track spacing out (4 m) and the station's stored spread pushes it
  6 m clear alongside the platform (`added_track_pushes`). The room is now a stored push. Good, but:
- `narrowest_gaps` (lanes.rs) counts only the laid offset as room, and `solve_shifts` centres the room on the middle
  of the faced lanes. With only the station track faced, that middle is the station track, so the new track takes the
  whole 6 m. Once the new track gets a platform face too, the middle moves halfway between them, so the new solve
  splits it 3 m and 3 m.
- `spread_delta` keeps `stored + (new - old)`. For the station track that is 0 + (3 - 0), and for the new track
  6 + (-3 - (-6)). So **the station's own track moves 3 m away and the new track comes 3 m back**. The gap is right,
  but the line track has to curve out and back, and its curves need room up to the next junction, ramp or station
  (`room_out`, `fit_room`, 20 m clear plus at least 17 m for 3 m). With a junction near the platform's end that fails
  with `NoRoomToSpread`: the player's message. Where there is room, the line track moves for no reason.
- The station tool's ghost (`pick_pushes` / `pick_shifts`, wasm/across.rs) solves with no stored spread at all
  (`SpreadAsk::default()`). So it shows a different spread from the one the edit stores, against R36.

## Simplest model and invariant
- **Invariant: a station edit works out the change from its stored spread around the same middle the stored spread
  has, so a track whose gaps already hold the room the new platforms need keeps its push, and the station's own
  track stays put. The ghost is that same solve.**
- **Store once:** the room is the station's stored push (T-6769's model). The edit stops re-deriving where the room
  "should" be centred and works from the store. The solver's gaps and rules don't change. Only the lane that stays
  still changes: the old spread's middle rather than the new one's. Fresh placements (no stored spread), lengthening,
  and side to island on the same tracks keep the same middle, so their results are unchanged.
- **Why nothing simpler works.** Going back to laying the room into the track's offset is the two owners T-6769
  removed (the bend outlives a deleted station). Counting stored pushes as room in `narrowest_gaps` loses the room
  that removing a platform gives back (`spread_delta`'s release: room no platform faces any more still comes back).
  Refusing less would leave the line track moving.
- **Track rules:** this enforces R16 ("Platforms can move out tracks beside them so they don't overlap": nothing to
  move here), R8 and R36, under precedence 2 over 4 (placed rails staying put beats centred looks). It is the only
  sane reading of those rows. **Rows: 0 added, 0 removed, rule text unchanged.** R16's Check cell gains the new test
  (2 names to 3; R8 already has the maximum of 5).

## Changes
1. **net/spread/lanes.rs**
   - `solve_shifts` takes the middle as an optional argument. With none, it uses today's faced-lanes middle. That
     formula moves into a small helper both use, so it has one owner.
   - `lane_shifts` passes none: unchanged.
   - `spread_delta` (only when `added` is None, so Construct relays are unchanged): keep `old` as today. When `old`
     exists, solve the new faces about old's middle, into a local, and use that local in place of `ls.shift` when
     forming `pinned`. The deficit guard and its fallback stay as they are: on failure `ls.shift` is left as today.
2. **net/spread.rs**
   - `spread_of_with_nodes` takes `before: Option<&Before>` and passes it in its `SpreadAsk`. `spread_groups` already
     calls `spread_delta` for it.
   - `spread_shifts_with_nodes` takes the same argument and calls `spread_delta` on each group's `ls` before reading
     shifts, as `spread_groups` does.
3. **wasm/across.rs `pick_pushes`, `pick_shifts`:** when `joined` is a faced station, `before` is
   `spread_before(j, stored_spread_group(j).0)`. That is the same `Before` that `apply_spread_updates` gets
   (`SpreadBefore` in world/ops.rs uses the same call). Otherwise None.
4. **docs/track-and-service.md**, "Platforms take room", the sentence on spreads being worked out and stored once:
   add that an edit works out only the change from the stored spread, around its middle, so a track already clear
   stays put.
5. **docs/track-rules.md** R16 Check: add `wasm/spread_tests.rs` `t7207_a_platform_facing_a_beside_track_moves_nothing`.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `solve_shifts` | net/spread/lanes.rs:221 (`lane_shifts`), :443 (`spread_delta`); defined :353 | lanes.rs |
| `spread_delta` | net/spread.rs:1030 (`spread_groups`); net/spread/lanes.rs:396 (`station_track_shift`, legacy load; its before has the current platforms, so the same middle) | lanes.rs |
| `SpreadAsk.before` | net/spread.rs:650 (`planned_spread_with`), :702 (`refresh_stored_spread_s`, same platforms, so the same middle); world/ops.rs:354, :379 | `apply_spread_updates` |
| `spread_of_with_nodes` | wasm/across.rs:109 (only) | net/spread.rs |
| `spread_shifts_with_nodes` | wasm/across.rs:120 (only) | net/spread.rs |
| `pick_pushes` | wasm/across.rs:123 (`pick_shifts`); wasm/station_join_tests.rs:349 (ghost equals placement) | across.rs |
| `pick_shifts` | wasm/across.rs:467 (`station_pick_with`, called from wasm/stations.rs:130, :172) | across.rs |
| `spread_before` | net/spread.rs:649; net/spread/lanes.rs:396; world/ops.rs:344, :1187 | net/spread.rs |

## Deletes
```
None. The fallback in spread_delta stays, and so does the comment on narrowest_gaps (still true).
```

## What the player will see
Laying a track beside a station, with Snap beside or Add a track, and then adding a platform on it facing the
station's platform works again. The shared platform becomes an island, the station's own track and the line stay
where they are, and the new track keeps the bend it already has around the platform. The station tool's ghost shows
the same spread the click makes. No new text. Changelog, one item, track area, `--fix`,
`--note "fixes 0.5.0.4 regression from T-6769/T-6905"`: "Adding a platform on a track laid beside a station no longer
moves the station's track or says there is no room to spread out tracks."

## Not asked for (out of the build)
- A track drawn freehand (Snap beside off) inside the platform's room has no stored push. Adding a platform on it
  still splits the room and moves the station's track 3 m, as in 0.4. Should only the new platform's track move? I
  would say yes; that would be its own small task.

## Gaps (for the report; not built here)
- **A squeezed bend checked strictly.** Snap beside and Add a track store the new track's bend with `Room::Squeeze`,
  which never refuses. Any later edit of that station re-solves every moved track strictly, so a beside track joined
  back to the line close to the platform (a short passing loop) can still be refused here. The fix may be "a track
  whose push doesn't change keeps its stored curve" (R8's "preserving earlier curves"). It touches the T-5088 return
  ordering in `spread_group`, so it is a separate task. File it only if test block 4 below shows it.

## Edit time and derived state
- **Edit time ok.** `spread_delta` adds one `solve_shifts` per group (linear in lanes). The ghost adds one
  `spread_before` per hover over a joined station: that station's platforms and its local lane lookups, the work
  `apply_spread_updates` already does for the click. There is no whole-world scan, no skipped cache and no whole-save
  work.
- **Derived state: none added.** One mismatch goes: the ghost's spread was worked out with no stored spread, and it is
  now the edit's own solve.

## Tests and fixture
New `wasm/spread_tests.rs` `t7207_a_platform_facing_a_beside_track_moves_nothing`. Copy the T-6905 block of
`t6769_both_orders_give_the_same_gap`: `api()`, `set_track_spacing(4.0)`, `route(&mut a, 1)`,
`place(.., TEMPLATE_SINGLE, 1, 2.0)` at x = 2000, `set_route_beside`, `snapshot_rails` and `assert_rails_kept`. For the
ghost check, copy station_join_tests.rs's ghost-equals-placed lines. Add the platform the player's way: the station
tool's `preview_station_pick` and then `add_station_as` on the beside track at x = 2000, with the pointer on the
station's side, so it joins the station. Each block must show:
1. **Beside single, whole length (0 to 4000 at y = 4 m):** the preview is ok and the click returns 0. The station is
   one station with platforms on both tracks. The station track's rails are kept (`assert_rails_kept`, 1 mm). The gap
   from the station track is still `TRACK_PITCH_M + PLATFORM_STRIP_M` over 1900-2100 and 4 m at 1500 and 2500.
   `pick_pushes` before the click equals `station_spread` after it (piece, key, d, s). Undo and redo restore `save()`
   to the byte.
2. **The same, with a junction on the station track about 10 m past the platform's end** (lay the single as two
   pieces meeting at a node with a branch off the far side, as `t7114_a_station_too_near_a_branch_is_refused` builds
   its joint): placed, station track kept.
3. **Add a track order:** `add_quoted(&mut a, e, side)` beside the single side station, then the platform on the
   added track facing the station: placed, station track kept.
4. **Short passing loop (check only):** the beside track joined back to the station track by branches about 40 m past
   each platform end. Record whether it is placed. If it is refused, quote the issue and which track's curve fails,
   and leave it as Gaps says. Don't fix it here.
- **Before the fix:** run the new test once on master's code and quote the result. Expected: block 1 fails on the
  kept-rails check (station track moved 3 m) and block 2 fails with `NoRoomToSpread`. If block 1 passes on master,
  the cause above is wrong: stop and report the spread you see.
- **Expected to change on purpose (this plan's; found by the plan check, notes/T-7207-check.md):**
  `t6578_side_by_side_delete_takes_off_only_its_push`. Two side stations on the two doubles of a quad share the middle
  gap (both platforms face it), so the stored cluster spread is +3, +3, -3, -3 (+1, +1, -1, -1 in the `wide` case).
  Deleting one station leaves the other's platform still facing that gap, which still needs 10 m. On master the
  remaining station re-centres on itself: the remaining station's own tracks go back 3 m and the deleted station's
  bare tracks go out another 3 m (the test's +6 on top, or -6 on bottom). That moves the remaining station's tracks
  although that station was not edited, against Track goal 1 and precedence 2 over 4. The old expectation is wrong under
  the invariant. **New expected result:** the remaining station's stored spread keeps all four pushes as they were
  (+3, +3, -3, -3; `wide`: +1, +1, -1, -1), so `pushes.len()` is 4 (5 with `offset`), and in the `offset` case the
  bottom key keeps its -4 (the stored -3 with the 1 m taken off), not -1. Add `assert_rails_kept` on every rail of both
  pieces across the delete. Keep the test's name, because R8's Check names it. Its doc line says that the room a
  remaining platform still faces stays.
- **Stop rule:** all of `wasm/spread_tests.rs`, `wasm/template_tests.rs`, `wasm/station_join_tests.rs` and
  `wasm/platpic_tests.rs` pass as on master, except the t6578 test above, which must show its new expected result.
  Any other test whose expected result would change is reported (test, expected, got), not edited (CLAUDE.md "A failing
  test").

## Done command and budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim" without `--full` (spreads only, no route or capacity change). No figure diff, no game run.

## Production files (for --files)
- trainworld/sim/src/track/net/spread/lanes.rs#solve_shifts#lane_shifts#spread_delta
- trainworld/sim/src/track/net/spread.rs#spread_of_with_nodes#spread_shifts_with_nodes
- trainworld/sim/src/track/wasm/across.rs#pick_pushes#pick_shifts
- trainworld/sim/src/track/wasm/spread_tests.rs#t7207_a_platform_facing_a_beside_track_moves_nothing#t6578_side_by_side_delete_takes_off_only_its_push
- trainworld/docs/track-rules.md
- trainworld/docs/track-and-service.md
- **Overlap:** check t7209's and t7192's file lists at launch. Neither is expected to touch these files.

## Estimate and builder
Similar finished work: T-6206 (one rule in the spread's room test, +30/-40, Neon) took 74 min from launch to
landing, and T-7114 (+23/-20) took 71 min. This one is about 30 lines of code over three files, about 120 test lines
and two doc lines: **about 70 min, Gemini Neon** (track work).

VERDICT: simplest
edit time ok
derived state: none (one ghost/edit mismatch removed)
visible: a platform on a track laid beside a station builds again, and the station's track stays put
gaps: the strict re-check of a squeezed bend (short passing loops), its own task only if block 4 shows it; freehand parallel track is a question
