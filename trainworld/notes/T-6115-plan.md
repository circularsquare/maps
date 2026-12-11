# T-6115 plan: tracks carry on one to one from a station's curve, at any count

Written 12-10 against master b3ed93199 (ends.rs, conns.rs, ops.rs, spread_tests.rs unchanged since 57cf7d2d7, where
notes/T-5880-quad-branch-question.md found the cause). Paths are under `trainworld/sim/src/track/` unless they start
otherwise. Nothing here was run. Rules: docs/track-rules.md R8 (spread worked out where a push reaches), R3, I3.
Her ask (12-10): "not just for quad track splitting into two doubles, but also like any number of track."

## Simplest model and invariant
- **Invariant: "carries on" is decided per track, never per piece.** At a laid end, each station-pushed track across
  the node (push > 1e-6 m there) that the laid piece touches either has the laid piece's track as its one mutual
  partner (`Network::track_partner`), and then the station's curve carries on onto it, or it is a turnout on the
  curve and the edit is refused `NoRoomToSpread` (her rule). Pushed tracks the laid piece does not touch are left as
  they are (they keep ending loose, as at a dead end).
- This is count-free: k of a station's n curving tracks (1 <= k <= n, any n) carried on one to one onto a new k-track
  piece is the same test k times. Nothing in it reads a track count or a port count.
- **Why nothing simpler:** deleting the refusal alone leaves a 1.5-3 m break at the joint and a push "open" to an end
  that is no longer an end (the diagnosis table). The per-piece test ("two ports, same count") is what is wrong; the
  one-to-one fact already exists, stored once in the node's connections and read by `track_partner`, which the
  spread recompute already walks (`way_out` through `track_step` -> `track_on_past_crossover`). So the fix is to read
  that fact instead of guessing it from counts. No new state, no new rule, no new text.
- **Does any count need more than the per-track rule? No.** What each count already gets on master:
  - 4->2, 3->2, 6->3, 4->1: `bundle_ends` (wasm/route.rs) links each new track to one free track across
    (`Join::Link`, paired alone), side by side nearest the pointer. One to one, so the rule opens them.
  - 2->1: `single_track_pick` (route.rs) targets one track whenever a track is picked, or the route bends off to a
    side; that single is linked one to one and opens. A dead-straight single with no pick off a double's bare end
    stays `Join::Auto` (T-3609/T-3956), and `auto_rank` (net/conns.rs) then connects it to both tracks: a turnout,
    still refused. That is the existing `t5880_turnout_on_station_s_refused` part 2, and it stays as it is.
  - k = n: the T-5880 same-count case, now through the same test (same result as master).
  - Non-adjacent picks (tracks 0 and 2 of 4): the route parts into side-by-side runs with their own S
    (`bundle_ends`). Each run is still one to one, so the rule opens them; stacked on the station's S they may hit
    `NoRoomToSpread` in the recompute (`fit_room`). That refusal is correct (no room) and is left; not tested.
  - Uncarried pushed tracks: before the edit their end is a dead end (`is_loose_end`, ports <= 1), after it they have
    no partner (`has_track_partner` false), so `room_out` treats them as `Stop::Loose` both times: their pushes come
    out the same. The test checks this.

## Changes
- **ends.rs `Network::opened_spreads`:** drop the per-piece `plain` (two ports, same count). Per laid end, per port
  across, per push on that piece that is non-zero at the node and not already on the laid piece (`has_own_push`, kept:
  the station's own split halves):
  - the pushed track's slot on its piece (`slot_of(push.key)`); if `track_partner(oe, ow, slot)` is the laid end's
    piece and end, the owner goes to `opened` with the laid piece;
  - else, if the pushed track connects to the laid piece at all (`connects_key`, kept: compiled moves or hand
    links, the T-5880 fix for t5173/t5232), the node goes to `refused`;
  - else skip.
  - Crossover singles stay exempt (`is_crossover_single(e)` on the laid piece, E16). `track_partner` (not
    `track_on`) because the station usually sits at that very node, and `track_on` stops at a station.
  - Rewrite its doc comment: one to one per track, turnout refused.
- **world/ops.rs `SpreadPlan`:** doc lines of `opened` and `refused` say "a pushed track carrying on one to one" and
  "a pushed track meeting the laid piece as a turnout". No code change.
- **docs/track-rules.md R8:** "... platform edits, track-count changes, or a track carrying on one to one where a push
  reaches (turnouts there are refused, crossovers exempt) ...". Test column adds `t6115_...`.
- Nothing else: `apply_spread_updates` already recomputes an opened owner over its pieces plus the laid ones
  (`compute_station_spread_in`), and `end_ops` stores push-free ends.

## Deletes
- The `plain` local in `opened_spreads` and its doc words "a plain continuation (two-port node, same track count)".
- "plain continuation" in the `SpreadPlan.opened` doc (ops.rs) and in R8.

## Readers, from a search (one owner each)
| Thing | Owner | Readers |
|---|---|---|
| `opened_spreads` | ends.rs:236 | world/reroute.rs:106 (edits, previews); wasm/mend.rs:106 (only `.1`, refused, to keep a sketch); **queued: T-6070's load step** (`TrackWorld::ends_push_free` in world/load.rs, notes/T-6070-plan.md step 2) |
| `SpreadPlan.opened` / `.refused` | ops.rs:1006, :1008; written only at reroute.rs:106 | ops.rs:207-209 (early out), :219-223 (refusal issues), :313-325 (recompute per opened owner) |
| `track_partner` | net/conns.rs:623 (`track_partner_inner` :583) | wasm/polylines.rs:574; wasm/route.rs:416; wasm/conns_tests.rs:1124; new: `opened_spreads`. Same inner fn: `track_on` (:629, via `track_step` net/corridor.rs:83) and `track_on_past_crossover` (:642, corridor.rs:85, which `way_out` net/spread.rs:1457 walks) |
| "carries on" wording | track-rules.md:79 R8 | T-6070's plan also edits R8 (see below) |
| `issues.noRoomToSpread` | app i18n en.json:1223 | unchanged, reused |

- **mend.rs:106** reads only whether anything is refused. Mend lays cycle crossovers (exempt) and split halves (which
  carry the push already, `has_own_push`), so `opened` is empty there and it never needs to apply it. No change.
- **T-6070 (queued) must use the same rule by calling, never copying.** Its load step already calls
  `opened_spreads`, so it gets the per-track rule for free once T-6115 lands. Its plan needs these edits (the
  orchestrator or T-6070's builder makes them; this planner is read-only outside this file):
  - Land T-6070 **{after:T-6115}**. Both edit R8 and spread_tests.rs, and T-6070's "kept as stored" reasoning
    assumes the rule.
  - "Kept as stored: a ramped end at a node `opened_spreads` refuses (a branch, or a change in track count ...)"
    becomes "(a turnout: a pushed track meeting the ramped end with more than one partner)". An old save's 4->2 or
    any k-of-n one-to-one extension is now opened: its ramps are stripped and the station re-spread onto it.
  - Step 4's second keep ("ramped ends on an opened owner's extra pieces when its stored spread still lacks them")
    is tested per track, not per piece: a ramped end is kept unless its own track now carries the owner's push at
    that end (the same question `has_own_push` asks). No count or port test anywhere in the load step.
  - Its "Refused joint" test must build a real turnout (the dead-straight unpicked single off the double's end, Auto,
    joined to both tracks); a single linked to one track would now be opened. Add one case: an old quad island with
    a double linked onto two of its tracks, ramps holding the push, loads with no ramps on the double, the spread on
    it, and rails meeting at the node within 1 mm.
  - Its R8 edit appends "and once when a save from before T-6070 loads" to T-6115's wording.

## What the player will see
Laying track on from the end of a station whose tracks curve apart now works when the new track carries on some of
the station's tracks one to one: two of a quad station's four tracks as a double, one track as a single, three of
six, and so on. The station's S curve runs onto the new tracks and the rails meet at the joint; the station's other
tracks end where they ended. A switch inside the curve (a new track joining two of the station's tracks, or two new
tracks joining one) is still refused with the same "No room to spread out tracks here." The ghost of such a route
still starts a little nearer the centre line than the rails (T-6113's). No new text. Changelog: none (T-5880, which
added the refusal, is unreleased).

## Edit time
Per laid end: the ports across times the pushes on that piece at the node, from the cached `spread_all` index (as
now), plus one `track_partner` per pushed track there, which reads one node's ends and connections. No whole-world
scan, nothing per stop or line, no cache skipped. Previews run the same.

## Derived state
None new. The station's pushes are written once by the existing recompute (`Op::Spread`); connections are read, not
stored.

## Production files
- trainworld/sim/src/track/ends.rs#opened_spreads
- trainworld/sim/src/track/world/ops.rs#SpreadPlan (doc lines only)
- trainworld/sim/src/track/wasm/spread_tests.rs#t6115_tracks_carry_on_one_to_one_from_a_station_curve
- Read only: net/conns.rs (`track_partner`), net/spread.rs (`way_out`, `room_out`, `is_loose_end`), world/ops.rs
  `apply_spread_updates`, wasm/route.rs (`bundle_ends`, `single_track_pick`).
- Docs: docs/track-rules.md R8.
- **Overlap:** t6081 edits net/conns.rs (`bundle_pick`, `nearest_pairs`), wasm/route.rs and adds track-rules rows
  R56/R57; T-6115 edits none of those functions, and only R8's row. Rebase only. t5862, t6080, t5900, t5933: none of
  these files by their plans.

## Tests (what each must show)
**wasm/spread_tests.rs `t6115_tracks_carry_on_one_to_one_from_a_station_curve`**, one test over the cases
(n, k) = (4,2), (4,1), (3,2), (2,1), (6,3), each on the T-5880 scene: `api()`, `route(a, n)`, an island at its dead
end `nb` (`add_station_as` at `nb`, as `t5880_station_past_extension_keeps_rails_joined`), then a k-track route on
from `nb` taking k side-by-side tracks, at least one of them pushed (assert that first, as
`t5880_turnout_on_station_s_refused` asserts its joint is inside the S). Tracks named the way the app does it:
`set_route_pick` before `add_route` for the single, the join point for k >= 2. Per case:
- The edit is laid (returns 0). The new piece has no stored eases; the station's spread has pushes on it; each
  carried track's rail meets its partner at `nb` within 1 mm.
- The station's uncarried tracks: their pushes equal the ones before the edit (1 mm).
- Remove the station: every rail of both pieces meets at `nb` within 1 mm and `end_eases` over every piece is empty;
  undo brings back the first state (1 mm every 10 m on the new piece).
- **Turnout still refused at every count:** on the laid case, a single drawn from `nb` linked onto a carried pushed
  track (picked) gives that track two partners: preview and edit refused with `NoRoomToSpread`, spread unchanged.
  If that shape can't be built in 2 tries at some count, use `t5880_turnout_on_station_s_refused`'s branch at a
  joint inside the S at that count instead, and say so.
- Existing tests that must pass unchanged in meaning: every t5880 and t5127 test (`t5880_turnout_on_station_s_refused`
  part 2, the unpicked straight single, stays refused), `t5578_cut_and_laid_parts_meet_at_every_end`.
- **Stop rule:** the first unexpected failure (a case refused, or a carried rail more than 1 mm off), stop and report
  the case, what it expected and got. Don't change the expectation or the code to make it pass first.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`:
  no more I1/I2/I3/I5 breaks than master's count in the same run (the builder runs it once before editing).
- `node trainworld/checks/gates.mjs --change fix`
- Budget "Trip figures, sim", without `--full`: no route or capacity rule moves; a new S on an extension only adds
  its curve speed limit there, and only on edits made after landing. No figure diff needed.

## Estimate and builder
- About 15 lines in `opened_spreads`, doc lines, one table-driven test (~120 lines). T-5880's last run took 68 min
  (+274/-181); T-6098, a small one-function track fix, landed in one short run (+14/-14). **About 60-70 min,
  Gemini Neon** (track work; Neon built T-5880 and has its context, so resume it if still at hand).

## Unsure
- That `track_partner` and `connects_key` agree at every node: both read the node's stored connections
  (`compile_node` takes its moves from `connector`). If a case shows `connects_key` true with no partner on the laid
  piece where the layout is plainly one to one, stop and report the node.
- A non-adjacent pick (tracks 0 and 2) is not tested; it may still be refused for room, which is correct.

VERDICT: simplest
