Size: about 0 min, no landing (re-judged 12-13 after T-6390: recommend closing T-6391)

**Re-judged after T-6390 (de498c078), read only against master dbc328a73: not worth doing; recommend closing.** T-6390 removed the stated blocker (trains now turn on a crossover just past the platform on through track, R83), but the reserved room still buys almost nothing a player would see. The ramp this task moves is the one the rebuild-to-level tool lays beyond the outermost station of a rebuilt stretch (`wasm/rebuild.rs` `beyond`). A line ending at that station first looks for its turnback on the arrival side, inside the rebuilt stretch, which is flat at the new level and nearly always has room (R80's throat walk, up to 450 m; the check below found the 1000-7000 m scene turned on its 5.8 km arrival side, and the test needed a station 15 m behind to block it). R83's turn past the platform is tried only when that side is blocked. Even then, without the room, T-6390's placer walks on from the platform past the ramp (crossovers are kept off ramps) and lays the crossover at the ramp's foot: within 450 m for a one- or two-level change, so the line still turns on a real crossover, about 200-400 m further out (the mid-build call below already saw this for one level). Only a change of three levels or more leaves no fit, and then that line uses v0.4 turning. Against that, every rebuilt stretch would pay 27-35 m more track at the new level at each outer station end, though most of those ends have lines running straight through and up the ramp. If the rare case shows up in a player's save, a better fix would reserve the room only where a line ends at that station. A related gap, too small for a task: `net/propose.rs` `far_cand` prices its crossover right past the platform without checking ramps, so it can underprice a turn the placer must lay past one; a failed placement disables the candidate and the search runs again, so lines still route. Closing this leaves T-6313 with no stage open (L1 landed, L2 is T-6390, L3 is this), so T-6313 can close too. The shelved code stays at artifacts/trainworld/shelved/t6391.patch; the earlier plan follows, unchanged, for the record.

---

**Mid-build call (orchestrator 4, 12-13, from artifacts/trainworld/claude-reviews/t6391-review.md):** the review's two optional PLAN CHANGE items are not taken (the placer preferring the near tight turn; full `ramp_room` again on later pieces past a plain joint): the plan stays as written. The new test's scene moves to a 3 level change, since a 1 level change lets the placer lay a normal crossover past the ramp on master too.

# T-6391 plan: a ramp beside a station leaves turnback room

Written 12-13 against master 2c2a5979c (T-6313 L1 landed). Sources: notes/T-6313-plan.md (L3), T-6313-survey.md cause 5,
and the code. Nothing run. Paths under `trainworld/sim/src/track/`. Rows enforced: R74 (extended), R32 (laid ramps stay).

## What happens today
A level change (raise a stretch to a bridge, sink it to a tunnel) moves the stations at the stretch's ends with it, and
`wasm/rebuild.rs` `beyond` lays the ramp back down on the track past each station (`ramp_in` -> `ramp_in_at`). The ramp
may start 2 m past the platform (`PAST_PLATFORM`, rebuild.rs:52, read at :215 for the two-vertex ramp; the corner-held
ramp is only judged flat to `reach + 1 m`, :180). A part picked between stations (T-4518 `windows`) is cut
`PAST_PLATFORM` past the platform (:1418) and `beyond` ramps from that cut with no platform of its own (reach 0). No
crossover may touch a ramp (`busy_spans` / `busy_spans_aggressive` / the placers bar `ramp_spans` +-2 m,
crossovers.rs:329, :372, :707, :968), so a line ending at that station has no room to turn back past it. The far end of
the ramp's piece (`reach_m`, :181) and stations standing on the piece (`platforms`, :155-163) are kept only 1 m off it.

## Simplest model and invariant
- **Invariant: a ramp the game lays in a level change starts or ends at least `throat.rs` `turn_run_out` from the end of
  any platform on 2+ tracks of its piece, unless no ramp fits that far out on the chain, when today's clearance is used.**
- One helper owns the clearance: `ramp_room(net, e)` in rebuild.rs, `turn_run_out(net, e, kind, tracks)` where piece `e`
  has 2+ tracks, else `PAST_PLATFORM`. `turn_run_out` stays the one owner of "room for a turn past a platform" (as R74's
  count changes read it through `loops::run_out`). Not `loops::run_out` itself: it gives `turn_run_out` only where the
  count changes (`here != beyond`), and a level change keeps the count, so it would give 20 m (T-6313 check).
- Figures: double train track 29 m (1.5 + 19.6 S-curve at R25 and 4 m pitch + 5 split room + 2.5 slack), high-speed 37 m,
  quad 42 m. Today 2 m.
- **The fallback** (precedence: player act first): `beyond` tries the chain keeping `ramp_room`, and only if no ramp
  fits anywhere on it, tries again with today's clearances exactly. A level change that fits today never becomes a
  refusal; the station then turns as it does today.
- **`windows` is not changed.** Its cut stays `PAST_PLATFORM` past the platform; `beyond` keeps a full `ramp_room`
  flat past the cut (as master keeps its 2 m on top of the cut: the joint is a non-station node, so `SPLIT_ROOM` around
  it is no crossover room). So every clearance decision, and its fallback, lives in one place
  (`beyond`), and a cut part whose ramp only fits nearer still falls back. (Moving the cut out instead would have no
  fallback: a joint's ramp that then didn't fit would refuse an edit that works today.)
- Nothing to store: the ramp is laid track; existing ramps stay (R32), so saves are unchanged. New edits only.
- Why nothing simpler: a fixed bigger `PAST_PLATFORM` refuses edits that fit today and spends room on single track that
  needs none (a turnout onto single track already turns trains, `loops::run_out` comment); shorter crossovers buy at
  most 3 m (survey).

## Changes
- **wasm/rebuild.rs `ramp_room`** (new, small): as above.
- **wasm/rebuild.rs `beyond`**: for each moving end, the metres from the station node `p` that stay flat on piece k of
  the chain: k = 0, `platform_reach(s)` + clearance; k > 0, what is left of that after the whole pieces before it
  (never below `PAST_PLATFORM`). Clearance: `ramp_room(e0)` for a station end and for a joint end (`joints`, the
  windows cut) alike, whose `platform_reach` is 0. Run over the chain once with that; if no piece takes a ramp (and not
  `loose`), run once more with today's: `reach + PAST_PLATFORM` on every piece, reach 0 at a joint and for k > 0, which
  is master's 2 m start and 1 m flat judge exactly (`rebuild_tests.rs` asserts 402 m from a joint today). The
  `no_room` push and the loose-end rule are unchanged.
- **wasm/rebuild.rs `ramp_in` / `ramp_in_at`**: take the flat metres from `p` in place of `reach`, plus whether to keep
  turnback room. The flat judge (:180) and the two-vertex start (:215) both read the flat metres, keeping today's 1 m
  slack between them, so the fallback pass gives today's numbers exactly. With room kept, the far end (`reach_m`, :181)
  and the platforms standing on the piece (:155-163) keep `ramp_room(e)` off the ramp instead of 1 m where the piece
  has 2+ tracks.
- **Docs**: track-rules.md R74 wording (below, waiting on Anita); its code cell gains `wasm/rebuild.rs` `ramp_room`,
  `beyond`, its test cell the new test. docs/track-and-service.md "Stations go with the track" (around :2352-2354,
  under the level and type rebuild): "the ramp (the piece's own length a level) starts 2 m past the platform's end" ->
  "...starts 2 m past the platform's end on single track, and far enough past it on two or more tracks for a turnback
  crossover (about 29 m on double track) where the ramp still fits".

## Readers (`git grep` on master 2c2a5979c)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `PAST_PLATFORM` (rebuild.rs:52) | rebuild.rs:215 `ramp_in_at`, :1418 `windows` | wasm/rebuild.rs |
| `ramp_in` (rebuild.rs:136) | rebuild.rs:364 `beyond` | wasm/rebuild.rs |
| `ramp_in_at` (rebuild.rs:141) | rebuild.rs:138 `ramp_in` | wasm/rebuild.rs |
| `beyond` (rebuild.rs:269) | rebuild.rs:1220 `plan_edges` | wasm/rebuild.rs |
| `turn_run_out` (throat.rs:21) | loops.rs:22 `run_out` | throat.rs |
| `run_out` (loops.rs:20) | rebuild.rs:1418, :1419 `windows`; passing.rs:26 | loops.rs |
| ramp spans barring crossovers | crossovers.rs:329 `busy_spans`, :372 `busy_spans_aggressive`, :433, :707, :968 | wasm/crossovers.rs (unchanged) |

## Deletes
None. `PAST_PLATFORM` keeps `windows` and single track / the fallback through `ramp_room`.

## What the player will see
After raising or sinking a stretch of double or wider track that ends at a station, the ramp back down now starts about
29 m past the platform (37 m on high-speed track, 42 m on four tracks) instead of 2 m, so a line ending there gets a real
turnback crossover in that flat stretch instead of v0.4 turning. That flat stretch is priced at the new level's rate,
about 27 m more of it per station end. Where the ramp only fits nearer, the edit still goes through as today. Single
track and ramps already laid in saves are unchanged. Changelog, area track, `--fix`: "Changing a track's level next to
a station leaves room for a turnback crossover." No new control; not a big design (no ack).

## Edit time
At most two passes over a chain of at most `BEYOND_PIECES` (8) pieces per moving station, the second only when the
first finds no ramp. No whole-world scan, no skipped cache. Derived state: none.

## Test, first failing on master
`wasm/rebuild_tests.rs#t6391_a_level_change_leaves_turnback_room`, copying `ramps_beyond_a_rebuilt_part`'s first scene
(8 km double, stations at 1000 and 7000 with 200 m platforms, the part between them raised one level by
`rebuild_parts`), plus a second station (not on the line) whose platform ends 15 m behind the east station's arrival
end, so the arrival side has no turnback room (survey cause 4 needs 22.6 m) and only the side toward the ramp can
hold one. Run on ordinary double and on high-speed double (the tight case). It shows: (1) past the east platform end
the track stays flat on the new level for at least `turn_run_out` of that piece plus `PAST_PLATFORM` (`profile_from`;
master: about 4 m, so this fails); (2) with auto crossovers on, the line from the west station to the east one runs
with no legacy turnback end (`line_legacy_ends` empty, not broken) and `singles_in` finds its crossover between the
east platform end and the ramp's start (master: no room there, so this fails too); (3) the fallback: the file's "no
room beyond a station before a junction" shape with the junction placed so the piece beyond holds today's 2 m plus
the ramp but not `ramp_room` plus the ramp (worked out from the figures, not by trial): the edit succeeds and the ramp
starts at today's spot.

Expected to move (update with a one-line comment each), all in `ramps_beyond_a_rebuilt_part`: the beyond metres and
the beyond price in the first case (the ramp ends about `turn_run_out` m further from the cut) and "flat past the
platform" (to `turn_run_out`); the curve case's `on_curve` 202 m (:354), which splits by track kind (about 229 m
ordinary, 237 m high-speed, if the ramp still fits on the straight before the curve; work out which by arithmetic). Not
expected to move: the mid piece's length (cut 2 m past both platforms), the joint case's 150 m and 402 m (:318-319),
and `t4518_parts_between_stations_go_single_and_up_in_one_undo`, since `windows` is unchanged.

Done command: `agent_cargo.py test t6391`, `test rebuild_tests`, `test ramp_tests`, `test t6276`, `test --full`,
`node trainworld/checks/gates.mjs --change fix`. Stop rules: (1) passes on master (shape wrong: stop); any test failing
other than the named figures (stop and ask). Budget: "Trip figures, sim" (Rust tests; no figure diff, new edits only).

## Production files
- trainworld/sim/src/track/wasm/rebuild.rs#ramp_room#beyond#ramp_in#ramp_in_at
- trainworld/sim/src/track/wasm/rebuild_tests.rs#t6391_a_level_change_leaves_turnback_room#ramps_beyond_a_rebuilt_part
- trainworld/docs/track-rules.md (R74), trainworld/docs/track-and-service.md ("Stations go with the track")

Overlap: no open tree holds rebuild.rs (t6283c: order_table.rs, platforms.rs; t6336b: propose.rs, cycle.rs, turns.rs,
mend.rs, saves.rs; t6314: corridor.rs, spread.rs).

## Track rules wording (waiting on Anita)
R74, old -> new:
- old: "Where a station's own tracks meet a different count, two or more carrying on, they run far enough past its
  platform to lay a turnback."
- new: "Where a station's own tracks meet a different count, two or more carrying on, or a ramp, they run far enough
  past its platform to lay a turnback; a ramp that only fits nearer goes nearer."
The code lands with the rule as drafted; if she rewords, only the doc changes.

## Estimate
About 55 min (T-6313 said 40; the fallback pass, the far-end and on-piece platforms and the two-kind fixture add
some). One landing. Builder: Gemini Neon (track work).

## Check findings (notes/T-6391-check.md, Neon, checked against master)
- Taken: a joint gets the full `ramp_room`, not `ramp_room - PAST_PLATFORM`. Real: the joint is a non-station node,
  so `busy_spans` keeps `SPLIT_ROOM` (5 m) clear around it and ramps are kept 2 m clear; the subtraction left no slack
  on any kind and none at all on high-speed double, and put the on-piece platform clearance exactly on the ramp start.
- Taken: the fallback and k > 0 use `reach + PAST_PLATFORM` (reach 0), as master does (`rebuild.rs:215`); passing 0
  would have moved the joint case's 402 m (`rebuild_tests.rs:319`) to 401 m.
- Taken: the fixture. Copying the 1000-7000 m scene let the line turn on its 5.8 km arrival side, so claim (2) tested
  nothing; a station 15 m behind the arrival end now blocks that side, and the scene runs on high-speed double too.
- Taken: `on_curve` 202 m (`rebuild_tests.rs:354`) named as moving, split by kind.
- Taken: the doc's real 2 m rule is in track-and-service.md "Stations go with the track"; wording above (docs text,
  follows R74).
- Readers: `run_out`'s test reader `turns_tests.rs:126` is a test only; table unchanged.

VERDICT: simplest
edit time ok (two passes over at most 8 pieces, the second only on failure)
derived state: none (laid track; saves unchanged)
visible: ramps beside 2+ track stations start 29-42 m out (plus 2 m at a cut), so a turnback fits; nothing refused that fits today
gaps: ramps already in saves (R32); ramps the player draws herself (route tool, flyover) are her act and not moved
