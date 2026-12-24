# T-7619: changing a station re-lays the track that joins it as one smooth curve

One landing; it stands alone. It uses the end distance (`EdgeData.shift`) that T-7617 stored (80fbad913) and must keep T-7631's crossovers
(2164ee2c0) working. Read from the code only; nothing was built or run for this plan.

## Rule

After a station edit, what all tracks of a joining piece have to move sideways together moves the end of that piece's line, and the line is laid
again there as one curve. Only a change of spacing between the tracks is still a ramp. Where that curve has no room, the edit is refused and
changes nothing (Anita, 12-24: "lets refuse"). Undo and redo are never refused. Loading a save refuses nothing and changes nothing.

Two things keep today's sideways ramp: a crossover or tail merge (its line is a copy of the track beside it, so its one long S is right), and
track laid again while a save loads.

## What the player will see
- Widen or narrow a station, or add or delete a platform: the joining track is laid again as one smooth curve. Today it is slid sideways. Past its
  first corner it stays where it was. A joining track with no corner is laid again between its two ends, as a fresh stroke would be.
- Track already constructed waits for Construct, as now. The quote includes the new curve.
- No room for the curve: "No room to spread out tracks here." (existing text). In 11 saves this was 1 of 4,284 stations (notes/T-7619.md); that
  count is without later widening, so it may be low. High-speed track needs far longer pieces (about 118 m for 7 m sideways at 500 m radius).
- **Where that text misleads:** narrowing or deleting a station brings tracks together, and there "spread out" is the wrong word. Fitting text would
  be "The track joining this station has no room for its new curve." It needs a new `Issue`, so it is not in this plan unless Anita wants it. "The
  curve is too tight..." is no substitute: it names the radius of the drawing tool's track kind, not of this track.
- Old saves look the same until the player edits a station; then only the ends joining that station change.

Changelog line: "Changing a station now lays the track joining it again as a smooth curve."

## Model

**One function lays a moved end: `relay_ends` in the new `net/relay.rs`.** It is the re-laying half of `moved_by_inner` (wasm/edits.rs, about
l.1009-1066), taken out. Node drags and station edits both call it. Drawing already uses the same lead-in helpers and is not changed.

    relay_ends(net, e, d: &mut EdgeData, moved: [Option<EndMove>; 2], keep_corners: bool, cap: f64)
        -> Result<Vec<[f64; 2]>, ()>      // old chainage to new, for whatever sits on the piece

- `EndMove`: the end's new point and shift, whether it holds its heading, and `cover` (metres of this end under a platform, 0 for a drag).
- 2 or more corners, or 1 with a loose far end: the corner nearest the end moves by the same amount, so the first leg stays parallel. Otherwise
  the ends get lead-ins from `end_leads`. Both ends of one piece are handled in one call.
- Then `design_corners` and `rescale_eases`, as today.
- A curve may not start under a platform: the first corner's curve begins past `cover`. If it can't, this attempt has no room.
- `keep_corners` false drops the corner next to the moved end first.

`design_corners`, `end_leads`, `lead_half_room`, `lead_full_room`, `stretch_lone_lead`, `lead_in_capped`, `tighten_leads` and `kk` move from
wasm/stroke.rs to `net/relay.rs` unchanged, because `world/` can't reach `wasm/`. stroke.rs re-exports them, so stroke_fit.rs and crossovers.rs
(which T-7618 also changes) need no edit.

**The station's caller, `end_ops` (world/reroute.rs), now returns `Result<Vec<Op>, Vec<Issue>>`.**

1. `end_eases` (ends.rs) is cut in two: `ends_owed` (what each track owes at each end, after `replace_end` has taken out the old ramp there) and the
   part that makes ramps of it. An old save's slide is therefore absorbed the first time its end is laid again, and only then.
2. When every track of the piece owes something at an end, the part they share goes to the line. The sum is the one `spacing_ramps` (lateral.rs)
   already does; use that function, not a copy. For a single track that is all of it. The rest becomes ramps.
3. The line is tried with its corners kept, then once more without the corner next to the station (this is what the count called room). Each try
   must fit with no issue and no track, the inside one included, below the smallest radius of the piece's own kind. Neither fits:
   `Err(Issue::NoRoomToSpread { node, split: false })`, `node` being the station at that end.
4. `cap` is `design_radius(kind.spec().v_cap_kmh)` of the piece's own kind. Never `edit_cap`: that reads the drawing tool, and the same station
   edit would give different track with another tool selected. Drags keep `edit_cap`.

**What sits on the re-laid piece goes with it.** The piece's length changes by up to a few decimetres, so everything stored by distance along it
must be carried over, or it moves and a push no longer lines up with its joint. The returned pairs go through `lateral::beside_s`:

- station pushes: `Op::JoinSpread { target: e, parts: [JoinPart { piece: e, along, .. }] }`, which joins already use for this;
- platforms in the middle of the piece (`Where::Mid`) and blueprint junctions (`blueprint_nodes`): their distance, and their node's position. For
  platforms, `anchor_follow_ops` then places the node; it runs today before the spreads, so call it once more for the re-laid pieces.

(Neither the old plan nor the check had this.)

## The check's six gaps, settled

**1. Crossovers and tail merges: real.** `crossover_single_data` stores no ramp and relies on the single-track case in `end_eases` for its S.

- A single with the stored mark `Tracks::is_crossover()` skips step 2 above: all it owes goes into its one S. The `n == 1` ramp and the single
  fold in ends.rs stay, for marked singles and for loading. `crossover_single_data` is not touched.
- The mark is the test, not `host_run`: since T-7631 `host_run` also recognises singles a player drew from rail to rail. Those are ordinary track.
- When a host is re-laid, both its shift and its corners change, so the marked single beside it gets its line made again. Before the edit, collect
  the marked singles on `pieces_near(e)` whose `host_run` chain holds `e`, and keep the chain. (`crossovers_on` is not enough: it finds only those
  with one whole host.) After it, build the line from the chain with `line_along`, the part of `lay_along` (wasm/manual_crossover.rs)
  that runs `line_asides`, `stretch_plan`, `line_beside`, `concat_part_pis` and sets the shifts. It moves to world/join.rs and both call it.
- A crossover between two single tracks past a split has no host. It keeps its line and its S, as today.

**2. Loading: real, and wider than the check says.** Besides `store_missing_ends` and `meet_old_joins`, the edits made while loading
(`apply_rerouted`, `apply_rerouted_except`, `mend_one`) reach `end_ops` through `lay_joins`.

- `lay_joins`, `end_ops`, `apply_spread_updates` and `apply_rerouted_inner` take `ends: Ends`, with `Ends::Relay` for the player's edits and
  `Ends::Slide` for loading. `Slide` is today's `end_eases`, unchanged, and never returns `Err`. The checked edit and the sketches pass `Relay`;
  the three load callers pass `Slide`.
- `EndsState` can't make this choice: `lay_old_loops` sets it to `PushFree` while it loads.
- So `TrackEase::slide_to_end` stays, for loading and marked singles. Correct its comment, which says T-7619 removes it.

**3. Edits held until Construct: real.** ops.rs checks the held pushes but not the joining track.

- Cut the first half of `sketch_spread` (apply, then `apply_spread_updates`) into `lay_spread_trial`, which returns the inverse or the issues.
- After the existing held checks pass, for each station in `pv_roots` and `pn_roots`: run it on `Op::Station` with `built: true` and every
  platform's `face_planned` (the data Construct writes), take it back, and add its issues to the edit's.
- Only this edit's stations and the neighbours whose held plan was valid before it are tried, as those checks do now. `pn_roots` covers a
  short track drawn onto a station that has a held change.
- The trial has no held sides left, so it does not call itself again. `t6566_held_island_keeps_the_built_connectors_ease` must pass unchanged: its change is the same on both sides, so no line moves.

**4. Bulk redraw of 0.4 stations: real.** `upgrade_all_legacy_stations` (wasm/stations.rs) tries clusters one after another, then commits all in one
batch, and a refusal gives up on every station.

- Tried alone, a cluster whose joining track has no room fails in `sketch_spread`, keeps its old shape and counts as failed.
- In the batch, two stations sharing a joining piece owe at both its ends at once, and `relay_ends` lays both in one call.
- If the batch is still refused, take out the cluster that holds the refusal's `node` (the last one, if none does), count it as failed, and
  commit again, until it is accepted or nothing is left. Keep `good_ops` as a list per cluster for this.

**5. Quote equals charge: real for `station_tracks_cost` only** (wasm/onetrack.rs). The other quotes already come from a trial of the edit.

- `station_one_op` builds its op in a helper; `station_tracks_cost` gives the same op to `trial_light` and returns `replacement_charge(0.0)`, the
  same function `EditMode::charged()` uses. It releases the ids `with_loops` took. Refused: 0. The separate price sum goes.
- It becomes `&mut self`, and so does `station_picture` (wasm/platpic.rs), its only caller in the game. No app file changes; test helpers that
  take `&TrackApi` and read the picture need `&mut`. The trial runs only for a constructed one-track station whose panel is open.

**6. File list: real.** `lateral.rs#ramp_lens` was out of date. `links.rs`, `rebuild.rs` and `way.rs#covered_shift_ends` need no change: they go
through the checked edit, or already give the right moves. mend.rs changes by one argument.

## Is there a simpler model?

- One function for every moved end is the simplest that fits, and is what is planned. The cost is that the slide code stays for loading.
- Not chosen: turning crossovers into direct strokes from rail to rail. It would remove the single-track case, but it changes the curve, speed and
  refusals of every crossover, which nobody has approved.
- Not chosen: laying old saves' slides again on load. It moves track in old saves.

**Lines, estimated and not counted:** about 90 production lines go (re-laying in edits.rs, the shared part of `lay_along`, the price sum) and about
210 come, so roughly **120 more than today**, not fewer. About 150 more lines move from stroke.rs unchanged. The growth is the carrying of
pushes and platforms, the crossover's line, the held trial and the load choice. Tests: about 200 lines.

## Steps
1. Move the helpers to `net/relay.rs`, take `relay_ends` out of `moved_by_inner`, and call it from there. Every drag test passes with no change.
2. Cut `end_eases` in two and add `Ends`. Everything still slides; every test passes with no change.
3. `end_ops` calls `relay_ends`, returns `Result`, and carries pushes, platforms and blueprint junctions. Pass its `Err` up through both callers;
   in `apply_spread_updates` the `covered` call adds it to `spread_issues`, which already takes the moved ends back.
4. Marked singles: skip in step 2 of the model, and remake the line beside a re-laid host.
5. The held trial, the bulk retry, the quote.
6. The fuzz check, the rule rows, the docs paragraph (docs/track-and-service.md l.949: "ease only the new track's end onto the moved rail" becomes
   "lay the new track's end again onto the moved rail").

## Production files
- trainworld/sim/src/track/net/relay.rs (new)
- trainworld/sim/src/track/net.rs (one `mod` line)
- trainworld/sim/src/track/ends.rs#end_eases
- trainworld/sim/src/track/lateral.rs#slide_to_end (comment)
- trainworld/sim/src/track/world/reroute.rs
- trainworld/sim/src/track/world/ops.rs#apply_spread_updates
- trainworld/sim/src/track/world/history.rs#sketch_spread
- trainworld/sim/src/track/world/join.rs
- trainworld/sim/src/track/wasm/edits.rs#moved_by_inner
- trainworld/sim/src/track/wasm/stroke.rs
- trainworld/sim/src/track/wasm/manual_crossover.rs#lay_along
- trainworld/sim/src/track/wasm/stations.rs#upgrade_all_legacy_stations
- trainworld/sim/src/track/wasm/onetrack.rs#station_tracks_cost
- trainworld/sim/src/track/wasm/platpic.rs#station_picture
- trainworld/sim/src/track/wasm/mend.rs#mend_one
- trainworld/sim/src/bin/edit_fuzz.rs
- trainworld/docs/track-rules.md
- trainworld/docs/track-and-service.md

world/load.rs, loops.rs and passing.rs keep their calls: `store_missing_ends` calls `end_eases` directly, and `apply_rerouted*` passes `Slide` itself.
T-7618 also changes the two docs files, in other rows and paragraphs. No code file is shared.

## Tests
New, in trainworld/sim/src/track/wasm/stroke_direct_tests.rs:
- `t7617_a_station_edit_relays_the_joining_track`: widen, narrow, add and delete a platform; joining track of 1 and 2 tracks; one-sided edits, since
  an even one changes only the spacing. No shared slide is left. With corners, the track past the first one is within 5 cm of before; without, it is
  within 5 cm of a fresh stroke between the same ends. Undo and redo are exact. The same edit with another tool selected gives the same track.
- `t7619_no_room_refuses_and_changes_nothing`: a 25 m joining piece, 2 tracks widened to 4. Also as a held edit on a constructed station: refused
  at the edit. A held edit that was accepted constructs.
- `t7619_the_quote_is_the_charge`: joining track in blueprint and constructed, `station_tracks_cost` included.
- `t7619_a_crossover_stays_on_its_relaid_host`: a crossover on the joining track, one across the joint, and a tail merge; `host_run` finds the
  same chain before and after, and each is still one S.
- `t7619_what_sits_on_the_piece_stays_put`: a second station at the far end, one in the middle, and a blueprint junction, each within 5 cm.
- `t7619_bulk_redraw_keeps_the_rest`: two 0.4 stations sharing a short joining track, a third elsewhere; the third is redrawn.
- `t7619_the_curve_starts_past_the_platform`: a platform running over the joint onto the joining piece.

Must pass unchanged: `t6566_*`, `t6233_*` (it calls `slide_to_end`), `t7617_crossovers_and_tail_merges_are_one_curve`, T-7631's tests, `t7350`'s price check.

edit_fuzz: after every edit, no piece the edit touched may have all its tracks slid the same way, except marked singles. A worker compiles it only.

Commands: `agent_cargo.py check`, then `agent_cargo.py test --full` (routes and capacity read the lengths), and
`node trainworld/checks/held-saves.mjs` on the tree. The landing agent compares that with master: no loaded save may differ.

## Rule rows (both wordings as approved; R91 26 words, R59 27)

- **R91** now: "Placing, changing, deleting or constructing a station may shorten or restore only closing curves meeting its platforms or curves, once
  in that edit." New: "A station edit may shorten or restore only the closing curves meeting its platforms, and re-lay the ends of track joining
  them, once in that edit."
- **R59** now: "Only loose ends may close a spread, which stays open to joints where continuing track keeps its own shift and later station edits ease
  only its end." New: the same, ending "...later station edits re-lay only its end."
- R59's tests: `t7617_a_station_edit_relays_the_joining_track` takes the place of `t6395_carrying_on_into_a_platform_just_past_a_station_says_why`
  (5 is the limit; the old test stays in the suite). No new row. The other new tests go on R91 as far as the limit allows, or point to it.
- GOALS.md T9 is Anita's. A line she could add: "the track joining it has no room for its new curve".

## Risks
- **Deleting or narrowing a station can be refused**, in the same rare case. She was asked about widening. The player can delete the joining track
  first. This plan refuses there too, so that there is one rule.
- A change held in a save from before this update can be refused at Construct, because its joining track was never checked. Only where there is no
  room. Loading does not touch it.
- An edit that is no station edit could reach the refusal. It should not: strokes share no slide since T-7617, and drags keep the shift. If the fuzz
  or the suite finds one, that edit has a bug of its own; report it, don't make an exception.
- The held trial adds one spread calculation to each held edit. Compare the time of a held edit on a large station before and after.
