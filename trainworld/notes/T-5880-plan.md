# T-5880 plan: a station's push is stored once, in its spread

Written 12-10 against master 2d09c6a81 (T-5861 landed). Paths are under `trainworld/sim/src/track/` unless they start
with `app/`. Nothing here was run: the code settles the case (below), and the builder's first test shows it on master.

## The case, confirmed by reading
- An island at a double's dead end stores an open push (±3 m, `l[1] == 0`) on piece `e` up to node `nb` (spread.rs:1173-1184).
- Extending from `nb`: route.rs `end_target_offs` reads the drawn rails (`track_off_at`, push included; route.rs:1849-1858)
  and `pin_end_ramps` stores a ±3 m `TrackEase` on `ext` (route.rs:1456). `end_eases` does the same for unpinned ends
  (ends.rs:53, `end_off` adds `spread_push_at`). So `ext`'s own profile holds a copy of the station's push.
- Delete the station (`remove_station` -> `delete_pieces`, links.rs:1280): the spread goes, nothing touches `ext`'s
  record. `e` ends at ±2 m, `ext` starts at ±5 m.
- Lengthen it (`set_station_props` -> `apply_spread_updates`): the engine now runs the S across `nb` onto `ext`
  (`pushed_legs`, spread.rs:1281-1294) on top of the stored ±3 m: ±8 m at `nb`.
- Cousin: a branch laid at an inline node inside a station's S eases onto the pushed rail the same way.

## Simplest model and invariant
- **Invariant: no stored ease holds any part of a station's push.** Ease targets are the rail across *without* its push;
  a push that reaches a node where track is laid is carried onto that track by its station's spread, worked out by the
  same engine that placed the station. So at every joint the rails meet both with and without pushes, and deleting or
  re-spreading a station moves both sides of the joint together.
- Two parts, one landing:
  1. **Push-free ends.** `end_eases` and the route's pinned ends ease onto stored offsets only.
  2. **The station carries its push.** A forward edit that lays a track end at a node where a stored push is non-zero
     works that station's spread out again over its stored pieces plus the laid ones (`compute_station_spread_in`, the
     T-5170 call that never pulls in parallel track drawn since). Extending past the island then gives exactly the rails
     the island would get if placed after the extension. If the S finds no room (a junction, ramp or other station too
     close on the new track), the edit is refused `NoRoomToSpread`, as placing that station there would be.
  3. **Laid ends are checked against the invariant.** After the opened pass, a laid end whose rail still misses the rail
     across it (with pushes) is refused `NoRoomToSpread`. This is how a turnout laid on a station's S ends: the S
     runs on past it (`way_out`'s `past_turnout` step onto an allowed piece, spread.rs:1465-1466), so the branch can't
     carry the push. No turnout on a station's S curve, as no station is placed with a junction inside its S.
  4. **Facing S curves seam.** Today two matching pushes facing each other on one track seam only when the room is
     below the least S (`Stop::Station`, spread.rs:1186-1201); above that both S curves are laid and overlap, and the
     rails dip between the stations (Neon's check: 9.24 m against 10 m on `t5399`'s 140 m gap). They now seam whenever
     the two full S curves don't both fit in the gap (`2 * full > dist`). This is the engine's rule, so it applies to
     placing stations as well.
- **Why nothing simpler works.**
  - Repair (re-ease the ends at a joint after any spread change, from `touch.spread_edges`) keeps the copy and needs to
    know which end's ramp holds it. Lengthening past `nb` makes `ext` a platform piece, so "re-ease only non-platform
    pieces" misses it, and re-easing both ends moves the platform's rails.
  - A hand-built push leg on the laid track (T-5127's S length, stored in the spread instead of the ease) never refuses,
    but a short piece joining two open ends (`t5399_spread_double_to_spread_double_invariant`) gets two overlapping
    legs that add up. Fixing that is a second copy of the engine's seam rule (`Stop::Station`, spread.rs:1186-1209).
- R8's wording gains one case: spread is also worked out when track is laid at a node its push reaches.

## Changes
- **drawn.rs `push_v_at`:** deleted (its readers below go).
- **lateral.rs**
  - `taper_lens`: the `v` argument and T-5127's station-S length go; ramps are `EASE_M`/`TAPER_M` again.
  - `pin_end_ramps`: targets are plain offsets per slot (no speed).
- **ends.rs**
  - `end_off`: stored offset only (own + records + owed), no `spread_push_at`.
  - `end_target`: returns the target offset only; the `push_v` closure goes.
  - `end_eases`: `owed_v` goes; `taper_lens` without speeds.
  - `leads_at`: leads are drawn where rails are, so its `from`/`to` add `spread_push_at` back at that end.
  - `LaidEnds`: new field `pinned` (ends the laying code eased itself). `end_eases` ignores it; part 2 reads it.
- **wasm/route.rs**
  - `end_target_offs` returns push-free offsets (`Vec<f64>`; `route_end_targets` is its only caller, :1773, :1775): at
    each return it subtracts that rail's `spread_push_at` at the same chainage, with the sign taken from the piece end
    (`w`, `target.w`, `p.w`) as the offset's was, never from the offset's own value (it can be 0). That includes the
    narrower-piece branch (:1864-1874), whose `slot_offs_at` carries pushes per slot. `push_v_at` calls go.
  - `route_end_targets`: plain offsets; its `mid` (the whole-route shift) is push-free, so a side platform's push never
    shifts a route laid off it.
  - `route_op_as`: the pin block (:1460-1463) moves pinned ends into `LaidEnds.pinned` instead of dropping them.
- **wasm/draw.rs `preview_route_pieces`:** the `taper_lens` call loses its fourth argument. Nothing else.
- **net/spread.rs `opened_spreads` (new):** for `LaidEnds` (ends and pinned), the stations owning a stored push that is
  non-zero (`push_at`, > 1e-6 m) at the end of a piece across the same node, each with the laid pieces it meets. Reads
  `spread_all().on(piece)` per port. Skips laid ends that follow by E16 (`linked_end_offs` is Some there).
- **world/ops.rs**
  - `SpreadPlan`: new field `opened: Vec<(u32, Vec<u32>)>`.
  - `apply_spread_updates`: in the first pass, after `laid_validate`, each opened owner runs
    `compute_station_spread_in(owner, its stored push pieces + the laid pieces, &[])` through `record_result`, strict
    when `validate` (so a refusal is a `NoRoomToSpread` and seamed neighbours get the existing S-only pass). The
    early-return check includes `opened`.
  - After that pass, part 3's check over the opened laid ends adds `NoRoomToSpread` when `validate`.
- **net/spread.rs `spread_group`, `Stop::Station` arm:** part 4's seam condition (matching shift and `2 * full > dist`);
  the non-matching branch is unchanged.
- **world/reroute.rs**
  - `marked`: also collects `l.pinned` from each `Op::Laid` (else the route's pinned ends never reach `opened_spreads`).
  - `apply_rerouted_inner`: `spread_plan` becomes `mut`; after `end_ops` is applied,
    `spread_plan.opened = net.opened_spreads(&laid)`. Trials run the same step, so previews and edits agree (I4).
- **wasm/mend.rs:** unchanged. Stop rule: if a mend sketch can lay a piece end where `opened_spreads` is non-empty (an
  auto turnback stub past a dead-end island), stop and report; don't add a second path.

## Deletes
- drawn.rs `push_v_at`; lateral.rs `taper_lens`'s `v` and `pin_end_ramps`'s per-slot speed; ends.rs `owed_v` and
  `end_target`'s second value; `spread_push_at` inside `end_off`.
- route.rs: the six `push_v_at` calls in `end_target_offs`; the drop of pinned ends from `Op::Laid`.
- Tests: offset_tests.rs:584-585 (`taper_lens` with a speed); spread_tests.rs `t5127_...` step 4b (rebuild uses the
  station S length) becomes "rebuild gives `ext` no ease".

## Readers, from a search (one owner each)
| Thing | Owner | Readers |
|---|---|---|
| `end_off` | ends.rs:49 | ends.rs:111, :148, :185, :271, :272 |
| `push_v_at` | drawn.rs:62 | ends.rs:115; route.rs:1808, :1813, :1820, :1849, :1854, :1870; offset_tests.rs:1797-1798 |
| `taper_lens` | lateral.rs:91 | drawn.rs:22; ends.rs:217; lateral.rs:281; draw.rs:761; offset_tests.rs:567, :575, :584-585, :1800 |
| `pin_end_ramps` | lateral.rs:274 | route.rs:1456 |
| `route_end_targets` | route.rs:1768 | route.rs:1224 (targets :1451-1452, shift :1225) |
| `end_eases` | ends.rs:166 | ends.rs:233; reroute.rs:379; save/tests.rs:1861; offset_tests.rs:2221, :2277, :2310, :2359; spread_tests.rs:1376 |
| `end_ops` | reroute.rs:377 | reroute.rs:98; mend.rs:108 |
| `Op::Laid` contents | ends.rs:35 | reroute.rs:394 (`marked`); route.rs:1461-1463 |
| `end_target_offs` | route.rs:1794 | route.rs:1773, :1775 |
| `Stop::Station` seam | spread.rs:1186 | spread.rs:1197-1201 (seam), `refresh_stored_spread_s` and every compute through `spread_group` |
| `LaidEnds` literal | ends.rs:35 | route.rs:2591 (`part_route`); `Default` at stations.rs:1602 |
| `Station::spread` writers | net/stations.rs:1039 `set_station_spread` | ops.rs:331 (`cluster_spread_ops`); spread.rs:1585 (`init_legacy_spreads`); new: opened owners via ops.rs `record_result` |
| `compute_station_spread_in` | spread.rs:519 | ops.rs:419; new: ops.rs opened pass |

## What the player will see
Deleting or lengthening a station at the end of a double track that was extended later no longer leaves the rails
broken 3-8 m apart at the old end. Track laid past such a station curves back in the way it would if the station had
been built after the track, and trains slow on that curve as on any station's. Extending track past a station into a
junction, ramp or another station too close for its tracks to rejoin is refused with the existing "No room to spread
out tracks here." (reused, no new text). The same refusal meets a turnout laid on the curve where a station's tracks
spread apart. Two stations close together on one double whose spread tracks would curve in and straight back out now
keep the tracks spread between them. The refusals change what track can be laid, so the orchestrator files an ack (the
filed one, a-2026-12-10-5, gains the turnout refusal and the close-stations change).
Changelog: one fix item (area track, `--fix`): "Deleting or lengthening a station at the end of extended track no
longer leaves the rails broken there."

## Edit time and derived state
- Edit time ok. `opened_spreads` is a few ports times the pushes on one piece, per laid end, from the cached index. The
  spread compute runs only when a laid end meets a push, at the cost of one platform edit. No whole-world scan, no
  per-stop or per-line loop. `end_off` loses a `spread_push_at` call.
- Derived state: one copy fewer (the ease that mirrored a push). Nothing new to keep in sync.
- Old saves: eases already laid onto pushes stay as stored (saves are hers; no migration). Deleting such a station in an
  old save still shows the jump. Say so in the report.

## Tests (what each must show)
- **spread_tests.rs `t5880_station_past_extension_keeps_rails_joined`**, fixture as `t5127_...` (`route(&mut a, 2)`, island
  at `nb`, `add_route` 600 m from `nb`):
  - after the extension: `ext` has no stored eases, the station's spread has pushes on `ext`, rails meet at `nb` within
    1 mm, the platform stays ±5 m;
  - the same rails on `ext` (within 1 mm, every 10 m) as a world where the extension came first and the station second;
  - `remove_station`: every rail of `e` and `ext` at ±2 m, rails meet at `nb`, and `end_eases` over every piece is empty;
    `undo` brings back the first state;
  - `set_station_props` to a longer platform: rails meet at `nb`, no rail on `ext` beyond ±5 m + 1 mm;
  - the same delete check with `ext` drawn toward `nb` (its b end at `nb`).
- **Turnout on an S**, same file: a double in two pieces with the joint 80 m past an island's platform end (inside its
  S); laying a single branch at the joint is refused `NoRoomToSpread`, preview and edit alike. If the shape doesn't
  place in 2 tries, stop and report the shape needed.
- **Updated:** `t5127_...` steps 2-5 keep their figures; step 5 (80 m extension) keeps "far end at ±2 m" if the engine
  fits a shortened S, otherwise it asserts the engine's open push and the report says so. `t5399_...` decides its
  short and long cases from the stations' stored pushes on the connecting piece (seamed or not), not `taper_lens` with
  speeds; its mid width assertions stay as they are, and its 140 m case now seams (part 4).
- **Stop rules:** `t5578_cut_and_laid_parts_meet_at_every_end`, `t5399_...`'s mid widths and save/tests.rs:1861 must pass
  unchanged in meaning. A failure there is the first unexpected failure: stop and ask.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (the change moves rails, not routes or capacity: no
  `--full`).
- `node trainworld/checks/gates.mjs --change fix`.
- Budget row "Trip figures, sim": no figure diff in the tree. Part 4 drops the S speed limits between close stations
  with matching spreads, so the orchestrator's landing figure diff on the NYC save is worth running.
- Docs (not code, so not in the list below): track-rules.md R8 row (track laid at a node a push reaches) and the
  turnout-on-S refusal, in the same section.

## Production files
- trainworld/sim/src/track/ends.rs#end_off#end_target#end_eases#leads_at#LaidEnds
- trainworld/sim/src/track/drawn.rs#push_v_at
- trainworld/sim/src/track/lateral.rs#taper_lens#pin_end_ramps
- trainworld/sim/src/track/wasm/route.rs#end_target_offs#route_end_targets#route_op_as
- trainworld/sim/src/track/wasm/draw.rs#preview_route_pieces
- trainworld/sim/src/track/net/spread.rs#opened_spreads#spread_group
- trainworld/sim/src/track/world/ops.rs#SpreadPlan#apply_spread_updates
- trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner#marked
- trainworld/sim/src/track/wasm/spread_tests.rs#t5880_station_past_extension_keeps_rails_joined#t5127_extending_past_dead_end_island_station_keeps_station_s
- trainworld/sim/src/track/wasm/offset_tests.rs#t5171_draw_params_and_golden_vectors#t5399_spread_double_to_spread_double_invariant

## Overlap with open trees (checked 12-10: no tree has changes in these files)
- T-6004 (polylines.rs, compile.rs), T-6024 (wasm/lines.rs), T-5877 (wasm/vias.rs, paths.rs, runs.rs): no shared file.
- T-5861 landed; its `home_ops` step sits right after `end_ops` in `apply_rerouted_inner`: read as it is now.
- T-5881 (P3) will fold `end_target_offs` and `end_target` into one function; this plan edits both, so T-5881 is
  planned after it lands.

## Estimate and builder
- Similar: T-5127 (same code, +133/-108) took 79 min launch to landing; T-5724 (ends refactor) 115 min.
- This: about 160 lines changed plus one new test: **90-100 min, Gemini Neon** (Neon's check folded in, +10 for the
  seam rule and the laid-end check). Over the task's 45-minute guess, which assumed a repair.
- Neon's check (notes/T-5880-check.md): fixes 1 (`marked`), 3 (route signs, push-free return) and 4 (facing S seam)
  folded as written; fix 2 (turnout inside an S) folded as a refusal, not a shorter S; fix 5 (docs in the file list)
  not taken, since the brief lists code files only: the doc rows are named under Done command.

VERDICT: simplest
