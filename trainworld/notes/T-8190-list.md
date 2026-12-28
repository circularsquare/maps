Here are the **12 too-wide** skips, early returns, and loosenings of track-refusal checks in `trainworld/sim/src/track` (exact skips are left out of the list and counted at the end), ordered from most to least likely for a player to hit.

---

### 1. `parts_across` skips all crossing checks without checking height or overlap
- **File & function:** [net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L639-L645) `Network::find_crossings` + [net/rail_end.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/rail_end.rs#L106-L114) `parts_across` (and companion [wasm/bridges.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bridges.rs#L227) `flat_spans`).
- **Check skipped:** Crossing detection (`CrossKind::Bad` height `< LEVEL_H`, `CrossKind::Flat`, `CrossKind::Overlap`).
- **Meant for:** T-7617 / R6 — a branch off the far rail of a multi-track piece whose centre line crosses the other piece on the same level as it parts from their shared node.
- **Lets through as written:** Any crossing of a parting branch regardless of height, ramp state, or overlap (including < 1 level apart on a ramp, or a shifted branch curving onto and overlapping the other piece's centre line).
- **Player could hit it?** **Yes (already hit at Tong Mi / T-8186):** a single branching off the far rail of a double and ramping up or down crosses the near rail > 25 m from the node less than a full level apart.
- **Narrowest condition:** Skip only when `!overlap`, `!ring`, and both tracks are level (not on a ramp) at the same height (`dz < 1e-6`), in addition to `parts_across` (as in [T-8186-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8186-plan.md)).

### 2. `new_faults` / `same_issue` excuses Construct and new/worsened faults on the same piece or station
- **File & function:** [world/reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L772-L796) `TrackWorld::new_faults` & `same_issue` (called from [world/history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1578) `apply_checked_core` and [world/history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L575) `new_faults_rechecked`).
- **Check skipped:** All validation refusals (`Crossing` height/overlap, `FlatCrossing`, `GroundOverWater`, `WaterTooLong`, `Geom`, `PlatformCrossing`, `TrackPlatformBlock`, `PlatformRoom`, `PlatformNotLevel`, `StationGroundOverWater`, `NodeHeading`, `Cable`) when a matching issue existed `before`.
- **Meant for:** [world/history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1534-L1535) ("Problems already there (an old save under a newer water mask, say) must not block fixing things nearby") and R108 (`t8103_a_cut_keeps_an_old_tight_curve`).
- **Lets through as written:**
  - **Construct of non-`Geom` blueprint faults:** the `built <= net.built_tracks(host)` guard (L782) only covers `Issue::Geom`; `same_issue` (L784) lets Construct build blueprints with `Crossing` (< 1 level or overlap), `GroundOverWater`, `WaterTooLong`, `FlatCrossing`, `PlatformCrossing`, etc.
  - **Second or moved faults on the same piece/station:** `same_issue` ignores `(x, y)` on `Crossing` (L791), `s` on `GroundOverWater` (L792), and which crossing piece blocks the platform on `PlatformCrossing`/`TrackPlatformBlock` (L793).
  - **Tightening or moving an old `Geom` fault:** `edge == host && issue == old` (L782) matches by vertex/ramp index alone without checking `there()` or that the radius wasn't tightened / ramp shortened.
- **Player could hit it?** **Yes:** Construct a blueprint that has a bad crossing or ground-over-water fault; draw a new track across a station that already has an old platform crossing; reshape an old ground-over-water piece into a second river; or drag an old tight corner to make it tighter.
- **Narrowest condition:** Never excuse any fault when constructed state increases on its piece/station; match `Crossing` and `GroundOverWater` by ground position within `SAME_FAULT_M`, `PlatformCrossing`/`TrackPlatformBlock` by `(node, crossing_edge)`, and `Geom` only at `there()` with radius/ramp no worse than `before`.

### 3. `clearance_neighbor` skips `spread_clear` and `strips_clear` for any piece sharing a node
- **File & function:** [net/spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1370-L1374) `Network::clearance_neighbor` (called by [net/spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1429) `spread_clear` and [net/spread/lanes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/lanes.rs#L369) `strips_clear`).
- **Check skipped:** Station spread 4 m track clearance (`spread_clear`, R87) and 6 m platform strip clearance (`strips_clear`).
- **Meant for:** Excluding a piece meeting `e` end-to-end at a joint or an arm of the same fork (R87: "excluding arms of the same fork").
- **Lets through as written:** Any piece `f` sharing *either* end node with `e` is skipped along its *entire* length — even if `f` curves back parallel beside `e`'s platform or spread S-curve, or leaves a node right beside a platform and runs through the platform strip.
- **Player could hit it?** **Yes:** draw a branch or balloon loop off one end of piece `e` that curves back to run parallel 4–5 m beside `e`, then place a station on `e` — both `strips_clear` and `spread_clear` skip `f`, letting the platform or spread rails overlap it.
- **Narrowest condition:** Do not exclude all of `f` for sharing a node with `e`; in `spread_clear` exclude only fork arms (`spread_siblings`, already checked at L1430) and samples inside the shared node's frog clearance, and in `strips_clear` never skip a piece solely for sharing a node.

### 4. `strips_clear` skips non-parallel tracks entering a platform strip
- **File & function:** [net/spread/lanes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/lanes.rs#L388) `Network::strips_clear` (`if !parallel(ft, th) { continue; }`).
- **Check skipped:** Platform strip 6 m clearance (`strips_clear`).
- **Meant for:** Skipping tracks that cross the station at an angle (which `PlatformCrossing` catches when they cross the platform's rail).
- **Lets through as written:** Any same-level track at > ~5.7° (`LANE_SIN = 0.1`) that curves past or ends inside the 6 m platform strip without crossing the platform's own rail (so `PlatformCrossing` does not fire either).
- **Player could hit it?** **Yes:** draw a siding or branch that curves past a station 2 m from its platform rail at a 10°+ angle (or terminates inside the platform strip at an angle) without crossing the platform rail; the station/platform is accepted with the track running through the platform.
- **Narrowest condition:** Drop the `!parallel(ft, th)` skip in `strips_clear` so any same-level rail entering the platform strip fails clearance.

### 5. `check_anchor` ignores `ObstacleKind::BpBranch` (and `check_station` never checks blueprint branches)
- **File & function:** [net/stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1192) `Network::check_anchor` (`shift::ObstacleKind::BpBranch => {}`), and [net/stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1117-L1122) `check_station` (checks `bp_crossover_hits_span` only).
- **Check skipped:** R42 station-at-junction refusal (`PlatformRoom { meets: Junction }`) for a planned branch (`BlueprintNode`) sitting partway along a built piece.
- **Meant for:** Leaving built track unsplit while a branch off it is still a blueprint (only `platform_shift` avoids `BpBranch` when resizing a platform, [net/stations/shift.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations/shift.rs#L252-L256)).
- **Lets through as written:** Drawing a planned branch off a built piece inside an existing station's platform, or placing a station on a built piece over an existing planned branch — accepted until Construct splits the host and then fails.
- **Player could hit it?** **Yes:** draw a planned branch off a built double track right in the middle of an existing station's platform (or place a station over a planned branch on built track); it is accepted as a blueprint and only fails later on Construct.
- **Narrowest condition:** Refuse `ObstacleKind::BpBranch` in `check_anchor` (and check `bp_branch_touches_keys` in `check_station`), unless a `MovePlan` moves the branch clear.

### 6. `added_track_pushes` uses `Room::Squeeze`, skipping clearance and spread radius checks
- **File & function:** [net/spread/lanes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/lanes.rs#L78-L81) `Network::added_track_pushes` (passing `Room::Squeeze` into [net/spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1091) `spread_groups_at` / [net/spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1110-L1114) & [L1331](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1331) `spread_group`).
- **Check skipped:** `spread_clear` (4 m clearance, R87), `hits_outside`, and spread S-curve minimum radius (`need < m.least`, R104).
- **Meant for:** R16 / R90 — pushing a newly added track around an existing station's platform without failing on unrelated stored spreads.
- **Lets through as written:** Adding a track on the outside of a station when another parallel track sits right outside it (pushes the added track onto/across the neighbour), or when a junction/station sits just past the platform end (clamps the S-curve below `min_radius_s_len`, down to 0 m).
- **Player could hit it?** **Yes:** use the add-track tool on the outside of a station that has a parallel track 4 m away or a junction right past its platform; the added track is pushed into the neighbour or given a kink tighter than `min_radius`.
- **Narrowest condition:** Run `added_track_pushes` with `Room::Others(&[])` (`clamp_room = false`) and return `Result<_, Issue>` so adding a track is refused when the new track itself lacks clearance or S-curve room.

### 7. `SHARED_NODE_CLEAR` (25 m) skips crossings by Euclidean distance rather than chainage
- **File & function:** [net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L627-L630) `Network::find_crossings` (`eligible`).
- **Check skipped:** All crossing checks (`CrossKind::Bad` height < 1 level, `CrossKind::Flat`, `CrossKind::Overlap`, and `rail_hits` confirmation at L661).
- **Meant for:** Turnout frogs where two pieces meeting at a shared node cross within 25 m of that node (and 6 real saves where a ramp starts at a junction and rails cross 1–2 m apart close to the node).
- **Lets through as written:** Any hit within 25 m Euclidean distance of the shared node's end point, even if one piece looped around and returned at a far chainage (flat, overlapping, or mid-ramp < 8 m apart), or a steep ramp starting at a node that is already 2+ m apart at 24 m out.
- **Player could hit it?** **Yes:** draw a tight tram hairpin or balloon loop off a node that curves back across the stem within 25 m of the node (at the same level or on a ramp); no crossing or height refusal fires.
- **Narrowest condition:** Require chainage from the shared node to be `< SHARED_NODE_CLEAR` on *both* pieces (not Euclidean distance to the end point), and never skip `overlap`.

### 8. `only_moving_blueprint` drops any issue touching a `MovePlan` edge
- **File & function:** [world/history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1562) `TrackWorld::apply_checked_core` + [net/move_plan.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/move_plan.rs#L389-L418) `Network::causes` & `only_moving_blueprint` (and [net/stations/shift.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations/shift.rs#L129-L135) `platform_causes`).
- **Check skipped:** `Geom`, `GroundOverWater`, `WaterTooLong`, `Crossing`, `FlatCrossing`, `NodeHeading`, `PlatformRoom`, `PlatformNotLevel`, `NoRoomToSpread`, `TrackPlatformBlock`, `PlatformCrossing`.
- **Meant for:** [world/history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1561) — "Nobody sees planned track that is to move where it lies now, so what only that track is in the way of goes ahead."
- **Lets through as written:** Any issue whose `causes` list contains *any* `waits_to_move` blueprint piece is dropped, including: (a) a newly drawn unbuilt edge with an illegal `NodeHeading` at a node that happens to have another moving blueprint (`causes` L394 lists all ports at `node`); (b) a station with `PlatformRoom` or `NoRoomToSpread` placed on a moving blueprint (`platform_causes` L132-135 lists `[home]`); (c) a crossing with a moving blueprint at a spot the `MovePlan` does not actually move away.
- **Player could hit it?** **Yes:** drag a corner of a blueprint piece (creating a `MovePlan`), then place a too-long station on it or draw a new unbuilt branch off one of its nodes at an illegal angle; `only_moving_blueprint` suppresses the refusal.
- **Narrowest condition:** Suppress an issue on the old network geometry only when the edited piece/station is not itself the moving blueprint and the issue does not exist in the `MovePlan`'s planned geometry.

### 9. `spread_clear`'s `flat_cross` band is unbounded for shallow angles and unkeyed by pushed piece
- **File & function:** [net/spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1392-L1399) & [L1482](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1482) `Network::spread_clear`.
- **Check skipped:** `spread_clear` (R87: 4 m track-to-track clearance against piece `f`).
- **Meant for:** R87 / T-6206 (`t6206_a_crossing_track_never_stops_a_spread`) — a track crossing a pushed piece flat on one level is not a parallel neighbour.
- **Lets through as written:** `inv_sin = 1.0 / sin_a` grows without bound at shallow crossing angles (skipping hundreds of metres of `f` if `f` curves parallel beside the spread), and `flat_cross` is not keyed by the pushed piece `ep` (so `f` crossing one pushed piece `ep1` skips `f` near `csf` against a *different* pushed piece `ep2` of the same spread).
- **Player could hit it?** **Yes:** draw a track crossing one leg of a station's spread at a very shallow angle and curving parallel beside the spread (or crossing one pushed piece while running parallel beside another pushed piece of the same station); `spread_clear` skips `f` and lets the spread squeeze within 4 m.
- **Narrowest condition:** Key `flat_cross` by `(ep, f)`, and skip only samples where the two tracks are actually crossing (`!parallel(th0, fth)`) within a bounded crossing band.

### 10. `scope.allowed` skips newly drawn parallel tracks when an S-curve is restored
- **File & function:** [net/spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1494) `Network::spread_clear` & [net/spread/lanes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/lanes.rs#L373) & [L396](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/lanes.rs#L396) `strips_clear` (called via [net/spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L731-L740) `refresh_stored_spread_s` and [world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L437)).
- **Check skipped:** `spread_clear` (4 m clearance) and `strips_clear` (6 m strip clearance) against unpushed tracks on pieces outside `scope.allowed`.
- **Meant for:** T-5170 ([net/spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1379-L1381)) — "so S-only refreshes do not fail against parallel track drawn after the spread was stored."
- **Lets through as written:** When deleting or editing a neighbouring station *restores* (lengthens) a previously shortened closing curve (R91), `refresh_stored_spread_s` skips any unpushed parallel track `f` drawn beside that stretch in the meantime, allowing the restored S-curve to move within 4 m of (or across) `f`.
- **Player could hit it?** **Yes:** place two stations close together so station A's S-curve is shortened, draw a parallel track `f` beside the unpushed gap, then delete station B; station A's S-curve lengthens back out and pushes into `f`.
- **Narrowest condition:** Only skip unpushed pieces outside `allowed` where the refreshed push does not move the rail closer to `f` than the stored push before the edit.

### 11. `tight_track` reads `track_laid_at`, skipping inward station spread pushes on curves
- **File & function:** [net/validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L329-L360) `Network::tight_track` (`track_laid_at` at L340-349).
- **Check skipped:** Inside-rail minimum curve radius (R108) for tracks pushed inward by a station spread on a curved piece.
- **Meant for:** T-5170 (checking piece-level laid offsets independently of station spreads).
- **Lets through as written:** A curved double/quad piece near `min_radius` where a station spread pushes an inside track further inward by 2–6 m, dropping its actual drawn radius below `min_radius` (and `spread_group` only checks the S-curve's own radius, not host curvature minus push).
- **Player could hit it?** **Yes:** place an island or side-platform station on a curved double/quad track whose centreline radius is right at `min_radius`; the spread pushes the inside rail below `min_radius` with no refusal.
- **Narrowest condition:** Check `inside_tight(r, inward, min_r)` against the full drawn offset (including active spread pushes) during station spread validation.

### 12. `crossover_pair_exempt` and `edge_sep` return early before overlap and height checks
- **File & function:** [net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L539-L558) `Network::crossover_pair_exempt` & [L594-L600](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L594-L600) `find_crossings`.
- **Check skipped:** All crossing checks (`lies_on` overlap, `CrossKind::Overlap`, `CrossKind::Flat`, `CrossKind::Bad` height < 1 level) for `edge_sep` pairs (imported real-network track and its crossovers) and for crossover/host or same-host crossover pairs.
- **Meant for:** T-5121 / T-5261 (skipping centreline overlaps between a crossover/tail-merge single and its host, or scissors diamonds) and T-7641 / R10 (skipping flat crossings between imported real-network tracks or their crossovers).
- **Lets through as written:** For `edge_sep` pairs (L594, L548), skips `lies_on` overlap and `CrossKind::Bad` height < 1 level too — if a player reshapes an imported track (which keeps `sep` unless cleared) onto or at a ramp across another imported track, it isn't refused. For crossover pairs (L541, L551, L555), skips `CrossKind::Bad` height too (harder to hit since crossovers are laid level on their host).
- **Player could hit it?** **Edge case:** reshaping an imported real-network (`edge_sep`) piece onto or across another imported piece on a ramp skips both overlap and height checks.
- **Narrowest condition:** Clear `edge_sep` when a player reshapes an imported piece (or exempt only `CrossKind::Flat`, not `lies_on` / `CrossKind::Bad`); for crossover/host pairs, exempt only `Overlap` (and same-level scissors diamonds for two crossovers on one host).

---

### Summary
- **Places in all:** **32** (12 too wide listed above + 20 exact skips left out: `StreetTram` `GroundOverWater`, bored tunnel `WATER_SPAN_MAX`, upper-half ramp `low_over_water`, double-track `inside_tight` pitch/2, `MIN_TURN` straight noise, `at_least` tram 15 m, empty-piece `NodeHeading`, stemless fork `NodeOneSided`, port/BRT `check_station`, T-4520 single-built-track anchor, `node_flying` in `continues_across`/`bp_branch_touches_keys`, blueprint `over_crossovers`, `lies_on` crossover drift, `crossed_at` ignoring old `Overlap`, `spread_clear` 5 cm `dist0` tolerance, `spread_siblings` fork arms, `apply_checked_core` `NoRoomToSpread` shadowed by `PlatformRoom`, `validate` `flat_other`/`anchors_near` scope, `keep_curve` preserving pre-existing tight curves on split, and `world/ops.rs` `Room::Others(&skip)` for `under` neighbours re-validated strictly on the next pass).
- **Too wide:** **12**.
- **Would one shared rule cover them?**
  - **No single code predicate** covers all 12, because they split into three mechanisms:
    1. *Whole-pair / whole-piece early returns* (#1, #3, #7, #9, #12) that skip all checks for a pair/piece by a geometric or topological proxy instead of checking only the meant condition.
    2. *Edit-gate / scope bypasses* (#2, #6, #8, #10) that excuse faults by edit history or `MovePlan` membership without checking whether the edit constructs, moves, or worsens a fault.
    3. *Omitted obstacle/offset classes* (#4, #5, #11) where a check drops one case (`!parallel`, `BpBranch`, spread pushes) assuming another check covers it.
  - **One shared design rule** (backed by exception-free post-edit invariant checks like the one in `T-8186-plan.md`) *does* govern them: **an exception to a refusal may suppress only the exact fault kind at the exact ground point, height, and built state it was meant for — never a whole piece/pair, never across Construct (blueprint → built), and never on newly moved geometry.**
