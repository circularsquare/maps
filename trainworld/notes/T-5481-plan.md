The plan file couldn't be written because Write is disabled in this session, so the whole plan is below. Nothing was run and no files were changed.

# T-5481 plan: a station on a joint or track end stored on one home piece (landing 1 of notes/T-5481-design.md)

Read-only round (Opus, 2026-12-09). Written against master bcd6fc4d2, with T-5532 as it stands uncommitted in `.tw-trees/t5532`. Its `world/remap.rs` is built; line numbers marked "tree" come from that tree and may shift a little before it lands. Paths are under `trainworld/sim/src/track/` unless they start with `docs/`.

## Context
- **Today:** a station on a joint or a track end stores its platforms as `PlatformAt::Slot(s)`, counted from the left of the node's compass axis.
  - An edit such as a north-south drag can turn that axis round.
  - T-5655 added `turned_ops`, which mirrors the slots and stop sides after the fact. That is derived state repaired after edits.
- **The design** (notes/T-5481-design.md, after Carbon's review) stores every station on track on one **home piece**, the way stations in the middle of a piece already are.
  - The platform is `PlatformAt::On { piece, key, .. }`, with its place typed as `Where::Mid(m) | Where::End(0|1)`.
  - Four landings: (1) type, lookup, carry; (2) readers and edit tools (T-5860); (3) switch every station over (T-5861); (4) delete the slot form (T-5862).
- **Order:** T-5532 lands first and this plan uses its `TrackRemap`.
- **Her 12-08:** T-5481 is the last must-land before beta, and anything over about 150 minutes splits into one-landing tasks.

## Split: two landings, not one
Landing 1 as TASKS.md describes it is about 175 minutes of work. That is over her 150-minute line and far over one 90-minute run. It splits where the design itself expected ("if the type change fills the run, it lands alone"):

| Task | What | Min | Why master works alone after it |
|---|---|---|---|
| **T-5481** (L1a) | `Where` typed; `home_of`; validate accepts a home-piece station; its heading pointed along its home piece; `turned_round` skips it | ~80 | Nothing writes `Where::End`, so every saved and live station is unchanged |
| **new id** (L1b), `{after:T-5481}` | Split, join, re-lay and delete carry a home-piece station: T-5532's remap gains an `End` arm and a `Hand` variant | ~95 | Still nothing writes an `End`; the carries run only in tests |

T-5860 then waits on L1b, not on T-5481. Filing text for L1b is at the end.

## 1. Simplest model and invariant
- **Model (the design's, kept).** A station whose node has 0, 1 or 2 track ends names its platforms on one home piece: `PlatformAt::On { piece, key, along: Where, face }`.
  - The home is whatever the platforms name. It is chosen once, at placement or at T-5861's load conversion.
  - It changes only when that piece is split, joined or deleted, and then only through that edit's own remap.
  - `Where::End(i)` says which end of the home piece the station's node is.
- **Invariant:** *no edit changes which physical track a platform or a pinned stop is on, or which way its trains arrive, unless the player edited it.* Rows R14, R15, R18, R22, R32; precedence line 2. No new row.
- **Why the problem disappears.** A stop's side is counted along the home piece. Only the three structural edits can renumber that piece, and each of them states its renaming once, in T-5532's `TrackRemap`. Nothing is worked out from the compass and fixed up afterwards, so `turned_ops` has nothing to do for these stations.
- **Why nothing simpler works:**
  - **Keeping `mid: f64` and storing an end as 0 or `len`.** The piece's length changes on every reshape, so the stored number goes stale and needs a repair pass. A typed `End` has nothing to go stale.
  - **Deriving the home instead of storing it** (say, "the wider piece, lowest id"). Edits would re-pick it, and every key named on it would need renaming each time. That is the derive-and-repair shape again.
  - **Rails with ids that splits never change** (T-5522 option 2). These would delete every carrier, this one included, but Anita declined them on 12-06 (no save change before 0.5). Within her call, this model is the simplest.
- **On the edge:** `End(i)` restates which end of `piece` the node is, which the node id already implies.
  - It changes only where `piece` changes (split, join, delete), in the same remap arm, so it adds no repair step.
  - Validate checks `end_node(piece, i) == n`.
  - An `End` with no index would need the node passed into every remap call, so it is not simpler.

## 2. Changes from the design, found in master's code
1. **The heading is the node's axis line, pointed by the home piece, not the home piece's exact heading.**
   - Every end at a node must leave within `HEADING_TOL` = 0.003 rad of the node heading (params.rs:47, checked at validate.rs:253-266).
   - Two pieces may meet at up to twice that (join.rs:75).
   - With the home piece's exact heading, the other end could be up to 0.006 rad off and raise `NodeHeading`.
   - So `derive_node` keeps `node_axis`'s line and turns it by pi where it points against the home piece's a-to-b way. The check still holds and the compass flip goes.
2. **The heading line moves into L1a** (the design had it in landing 3).
   - T-5532's join flips a stop's side at every station in a flipped part (remap.rs:149-168, tree).
   - If home-piece stations joined that list while their sides still counted by the compass, the flip would be wrong.
   - If their sides counted by the home piece while `turned_round` still fired for them, a flipped join or a hand-over would flip the side twice (Carbon's finding 3).
   - So from L1a a home-piece station follows the new rule fully: heading pointed by its home, and left out of `turned_round`.
   - No existing station changes, because none is stored this way until T-5861.
3. **`Op::Back` no longer exists** (removed by T-5484). A line's return lives in `LineData::back`, and `lines_renamed` writes the whole `LineData`. "Op::Back re-pushed" in the task text is out of date.
4. **The delete hand-over is a `TrackRemap` variant (`Hand`),** so T-5532's invariant stays true: no other code rewrites a reference across these edits.
   - It is built before the piece goes, because the key map needs that piece's track links.
   - It is applied inside `Op::DeleteEdge`, as `Op::Split` applies its remap inside its own op.
5. **Edit tools that still assume slots stay with T-5860:** `axis_relay_ops` (oneway.rs:303), `shift_slot_stations` (links.rs:1240), segment_ops' `slots_moved`, and platpic. L1a and L1b tests drive edits through world ops (`a.run(Op::..)`, `add_point_middle`, `move_node`), never through `delete_tracks` or the platform picture.

## 3. Steps

### L1a (T-5481)
1. **net.rs:406-409, `PlatformAt::On`.**
   - Field `mid: f64` becomes `along: Where`. It is renamed so the compiler lists every site.
   - New `#[derive(Clone, Copy, Debug, PartialEq)] pub enum Where { Mid(f64), End(u8) }`, with:
     - `fn s(self, len: f64) -> f64` (chainage: `Mid(m)` is m, `End(0)` is 0, `End(_)` is len);
     - `fn mid(self) -> Option<f64>`.
   - `at_mid` (net.rs:345-350) writes `Where::Mid`.
2. **Every site the compiler lists, by one rule:**
   - **Anchors, spreads or faces only.** A site behind an `anchor_of`, `anchors_by_record` or `stops_cut_on` guard or `ports.n == 0`, or one about spreads and faces, takes `Where::Mid(m)`. An `End` takes the arm a `Slot` takes there today (skip, or None).
   - **Needs a chainage for any station** (heading, template, sampling): use `along.s(edge_len[piece])`.
   - **Builds a platform from a distance:** `Where::Mid(x)`. **Copies one:** copy `along` as is.
   - **The save:**
     - `put_place` (save.rs:582-586) writes `Mid` as today. It writes `End(i)` as its chainage for now; T-5861 adds the marker and the level.
     - `resolve_place` (save.rs:596) and decode.rs:1748 build `Mid`.
     - save/frame.rs:113 scales `Mid` only.
     - Bytes are unchanged for every existing save.
   - **Anchor laying:** `anchor_laid_on` (stations.rs:495) wraps `Where::Mid(mid)`. `anchor_at`, `anchor_laid` and `anchor_followed` keep their f64 signatures in L1a.
   - **T-5532's `platform`** (world/remap.rs:126-135, tree) carries `Mid` through `place` as now and returns false for `End`; L1b adds the `End` arm.
3. **net/stations.rs, new `home_of(n) -> Option<(u32, Where)>`** beside `anchor_of` (:375).
   - It returns the piece and place that the station's first `On` platform names.
   - `anchor_of` becomes `home_of` filtered to `ports.n == 0` and `Mid`. Its signature is unchanged, so its 145 callers do not change.
4. **net/derive.rs, `derive_node` (:319-360).**
   - Where `home_of(n)` is `Some((e, Where::End(i)))` with `e` live, add pi to `h` after `let h = node_axis(..)` (:335) whenever `(h - d).cos() < 0.0`.
   - `d` is the home piece's heading at `End(i)`: `geom::pos_at(edge_pieces(e), w.s(len)).2`.
   - Sides and ranks then follow from `h` as now.
5. **net/derive.rs:153:** push to `d.turned` only where `home_of(n)` is not an `End` station.
6. **net/validate.rs:298-304, `check_node_with`.**
   - A by-track node station passes when the slot rule holds (as now), or when the home rule holds.
   - Home rule: every platform is `On { piece: h, along: End(i), .. }` with one shared `h`; `h` is live and among the node's ends; `end_node(h, i) == n`; every key is on `h` (`slot_of`).
   - Mixed forms stay `Issue::Tracks`.
7. **Docs:** in the axis paragraph of docs/track-and-service.md (:1146-1151), say that a station stored on its home piece has its axis line pointed the way that piece runs, so no reshape turns it and `turned_ops` never touches it.
8. **Tests:** see section 10.

### L1b (new id)
1. **net/stations.rs, `homed_ends(e) -> impl Iterator<u32>`.** It returns the stations at `e`'s two end nodes whose `home_of` is `(e, End(i))`, with `end_node(e, i)` equal to that node. It reads records only, so it works inside a batch before derive.
2. **world/remap.rs (tree):**
   - **`platform`** (:126-135) gets the `End` arm through a private `end(piece, key, i)`:
     - Split: `End(1)` on `edge` becomes `(new_edge, key, End(1))`; `End(0)` is unchanged.
     - Join: with `j = i ^ flip`, the platform becomes `End(j)` on `onto` when its part is the first and `j == 0`, or the last and `j == 1`. Otherwise it becomes `Mid(off + j * len)`, which cannot happen because `plain_joint_other` refuses station nodes (conns.rs:497).
     - The key maps through `p.key`, and the face is swapped where the part is flipped.
   - **`JoinPart::new`** (:24-36): `stations` also takes `net.homed_ends(piece)`, added after `cuts` is counted from the anchors. Then `station_ops` (join.rs:208, legacy.rs:441), `stop` (:154) and `touches` (:206) cover these stations, and `cuts` is unchanged.
   - **New `TrackRemap::Hand { node, from, end, to: Option<(u32, u8)>, flip, keys: [Option<u8>; MAX_TRACKS] }`**, built by `TrackRemap::hand(net, node, from)` while `from` is still live.
     - `to` is the node's other end.
     - `flip` is `end == to.end`: both pieces end at the node, so they run opposite ways.
     - `keys` come from `Network::home_mate`.
     - `stop`, at `node`: flips the side where `flip`, and maps the place. `None` drops the pick.
     - `touches`: true for a line with a run stop at `node`.
     - `platform`: maps an `End(end)` platform on `from`.
     - `path` and `via`: leave entries alone. The piece is gone, and T-5417's single pass reroutes those lines.
     - `TrackRemap` derives Clone and Debug.
3. **net/conns.rs, `home_mate(n, c_from, slot, c_to) -> Option<usize>`,** beside `joint_slot` (:507).
   - It uses `joint_slot` where the track counts match, otherwise the first of `linked_ends(c_from, slot)` on `c_to`'s piece.
   - It is the one owner of this lookup; T-5860's matching of a train's track to the home track reads the same function.
4. **world/ops.rs, `Op::Split` (tree :882-909).**
   - Beside `anchors`, read `let ends: Vec<u32> = n.homed_ends(edge).collect()`. This must come before the first apply, because the split moves `edge`'s b end.
   - Pass `anchors.iter().map(|a| a.0).chain(ends)` to `station_ops` (:907).
5. **world/ops.rs, `Op::DeleteEdge`** (master :975-1001, tree :918).
   - Before `set_edge(id, None)`: `hands = homed_ends(id).map(|m| TrackRemap::hand(net, m, id))`.
   - After the delete, write one `Op::Station` per hand from `Network::handed_at(m, &hand)`:
     - map the platforms and drop any with no matching track on `to`;
     - then `anchor_followed(to, End(j), one, &at, false).unwrap_or(at)`;
     - leave the station with no platforms where there is no `to`.
   - Then `carry_lines(net, &mut ops, &[], &hands)`.
   - Apply these ops and combine the inverses as Split does (tree :910-916).
   - Push the hands into `self.net.touch.handed`.
6. **Telling `Frozen`:**
   - net.rs `Touch` (:1085-1112) gets `pub handed: Vec<TrackRemap>`.
   - world/impact.rs `Frozen` (:24-67) gets `carry(&[TrackRemap])`. It renames its `plats` entries by the same rule `stop` uses (one shared function in remap.rs), as `turn` does for `Turned`.
   - world/reroute.rs, after the first apply (:92): `if let Some((frozen, _)) = pre.as_mut() { frozen.carry(&t.handed) }`.
7. **world/reroute.rs, `anchor_follow_ops` (:224-249).**
   - For each edge, also visit `net.homed_ends(e)`. Write no `Op::Node` for them, since the node is the piece's end; only call `anchor_followed(e, w, d.one, &d.at, planned)`.
   - `anchor_followed`, `anchor_laid` and `anchor_laid_on` now take `w: Where`. Callers with a distance pass `Where::Mid`.
8. **Docs:**
   - docs/track-rules.md: the R22 and R32 Code columns add `TrackRemap::Hand`.
   - docs/track-and-service.md: T-5532's sentence naming `TrackRemap` (:1131-1132) adds "and hands a station on a deleted piece to the piece in line".

## 4. Readers, from grep, with the owner after

**`PlatformAt::On`'s place** (`mid` becomes `along`). Owner: `PlatformAt::On`. Only `Where::s` and `Where::mid` turn it into a number.
- **Anchors, spreads or faces only** (take `Mid`; an `End` behaves as a `Slot` does today):
  - net/stations.rs:380 (`anchor_of`, now via `home_of`), :509 (`anchors_by_record`), :852 (rounding), :1014 and :1022 (`check_anchor`)
  - net/move_plan.rs:316; wasm/move_plan.rs:66; wasm/edits.rs:830; wasm/links.rs:353
  - net/spread.rs:177, :648, :1891
  - world/ops.rs:562, :1178, :1189, :1252
  - wasm/across.rs:54, :79
- **Chainage for any station** (`s(len)`): net/stations.rs:171 (`platform_one_way`); wasm/layout.rs:30.
- **Built from a distance** (`Where::Mid`):
  - net.rs:347 (`at_mid`); net/stations.rs:341 (compare by piece and key instead), :495
  - passing.rs:298; save.rs:596; save/decode.rs:1748
  - wasm/across.rs:192, :238, :248, :271; wasm/draw.rs:172; bin/lanes_parity.rs:372
- **Copied as is:** wasm/copy.rs:333; wasm/platpic.rs:229, :272, :312, :622.
- **Written:** save.rs:582-586 (`put_place`). **Scaled:** save/frame.rs:113.
- **T-5532:** world/remap.rs:127-133 (tree). `carried_onto` (net.rs:369) is already gone with T-5532.
- **Tests** (the compiler lists them):
  - overtake/tests.rs:542-545; save/tests.rs:1463-1465, :1582
  - derived_tests, derived_route_tests, legacy_merge_tests
  - wasm/across_tests, anchor_tests, plats_tests, trackflip_tests, trackplat_tests
  - world/remap_tests (tree)

**`home_of`** (new). Owner: net/stations.rs.
- L1a readers: `anchor_of`, `derive_node`, derive.rs:153, validate.rs:298-304.
- L1b readers: `homed_ends`, `TrackRemap::hand`.
- T-5860 moves the tool branches and `slot_place` onto it. `slot_place` (stations.rs:543-557) already finds the piece a node station's platform names.

**`node_heading`.** The code is unchanged. For a home-piece station it now points along its home piece. None of these readers assumes east:
- perdir.rs:125-208, :625, :680, :723; runs.rs:468
- net/stations.rs:616, :703
- wasm/lines.rs:1023, :1479; wasm/platforms.rs:45, :153; wasm/onetrack.rs:98
- wasm/edits.rs:939, :991; wasm/flyover.rs:461; wasm/stroke.rs:427, :485-489
- wasm/draw.rs:30, :165, :1161; wasm/move_plan.rs:553, :569
- building.rs:273; complexes.rs:85; wasm/snapshot.rs:793; wasm/stations.rs:1035; world/load.rs:212
- The platform picture's frame mirrors with it. That is T-5860's, which moves platpic onto the home piece. Sites: platpic.rs:91, :417, :470, :500; wasm/service.rs:1074-1091; net/spread.rs:1888.

**`turned_round` and `Derived::turned`.**
- Writer: derive.rs:153. Readers: world/reroute.rs:108 (`turned_ops`), :403 (merge).
- Owner stays `derive`. T-5861 deletes both once no slot station is left.

**`JoinPart::stations`** (tree).
- Readers of `stations`: remap.rs:154 (`stop`), :206 (`touches`); join.rs:208; legacy.rs:441.
- Readers of `cuts`: remap.rs:88; join.rs:202; legacy.rs:440; `JoinPart::new` :27.
- Owner: `JoinPart::new`.

**`Op::DeleteEdge`.**
- Writers: wasm/links.rs:1161; wasm/crossovers.rs:1669 (a crossover's ends are junctions, never a station's home); bench.rs:386.
- Matchers: invariants.rs:308; world/impact.rs:114; wasm/route.rs:156.
- Apply: world/ops.rs:975 (master). The apply owns the hand-over.
- links.rs builds its line ops on a sketch of the whole batch (:1271), so they already see the hand-over.

**`Frozen` plats:** impact.rs:47 (capture), :61 (`turn`), :369-373 (`diff_impact`). Owner: `Frozen`, told by `turn` and the new `carry`.

**`anchor_followed`, `anchor_laid`, `anchor_laid_on`** (signatures change in L1b):
- net/stations.rs:312, :391, :430, :446, :452, :467; world/reroute.rs:243; legacy.rs:460; wasm/rebuild.rs:1007
- Tests: station_join_tests.rs:337; template_tests.rs:49, :108, :301.

## 5. Deletes
```
## Deletes
- PlatformAt::On's `mid: f64` field (replaced by `along: Where`)        L1a
- anchor_of's own platform scan (net/stations.rs:379-382), now home_of  L1a
```
Nothing else goes in these two landings; they add the new form beside the old one. As the design says, T-5861 and T-5862 delete Slot, Turned, turned_ops, turn_old_axes, axis_relay_ops, axis_slots, axis_swap and shift_slot_stations.

## 6. What the player will see
Nothing. No station is stored on its home piece until T-5861 switches them over, so every save loads, every edit works and every figure comes out as before. The new code runs only in tests. No player text and no changelog item.

## 7. Edit time
**Ok.**
- `home_of` reads one station's few platforms. `derive_node` and the `turned` check call it once per derived node.
- `homed_ends` looks at two nodes.
- Validate's home rule is per station node.
- The hand-over runs one `carry_lines` pass over the lines, and only when a deleted piece is some station's home (at most two such stations per piece). `Op::Split` already does the same.
- No whole-world scan inside a loop over stops, pairs or lines; no cache skipped; nothing added per preview.

## 8. Derived state
**None new.**
- A home-piece station's heading direction now comes from what is stored (its home), which takes it out of `turned_ops`' derive-and-mirror for good.
- `Where::End(i)` is kept in step with `piece` by the same three remap arms, and validate checks it.
- `Touch::handed` lives for one edit only.

## 9. Production files
- **L1a code:**
  - net.rs, net/stations.rs, net/derive.rs, net/validate.rs, net/move_plan.rs, net/spread.rs, passing.rs
  - save.rs, save/decode.rs, save/frame.rs
  - wasm/across.rs, wasm/copy.rs, wasm/draw.rs, wasm/edits.rs, wasm/layout.rs, wasm/links.rs, wasm/move_plan.rs, wasm/platpic.rs
  - world/ops.rs, world/remap.rs, bin/lanes_parity.rs
- **L1a tests:** the files the compiler lists (section 4), plus new cases in wasm/platpic_tests.rs and save/tests.rs.
- **L1a docs:** docs/track-and-service.md:1146-1151.
- **L1b code:** net.rs (`Touch`), net/stations.rs, net/conns.rs, world/remap.rs, world/ops.rs, world/reroute.rs, world/impact.rs. legacy.rs only if the `JoinPart::new` call changes.
- **L1b tests:** world/remap_tests.rs, wasm/platpic_tests.rs, save/tests.rs, and the four `anchor_followed` test callers.
- **L1b docs:** docs/track-rules.md (R22 and R32 Code columns); docs/track-and-service.md (T-5532's sentence).
- **Overlap with open trees:**
  - t5532 must land first (remap.rs, ops.rs, join.rs, legacy.rs, net.rs).
  - t5348 edits net/validate.rs:629-640, away from :298-304. Whichever lands second rebases.
  - t5901 and t5910 touch docs/track-and-service.md in other sections.

## 10. Done command, tests, fixtures
- **Commands (both landings):**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. No `--full`, because no route moves.
  - `node trainworld/checks/gates.mjs --change refactor` for L1a, `--change feature` for L1b.
  - L1a only: `rg "PlatformAt::On \{[^}]*\bmid\b" trainworld/sim/src` must find nothing.
  - No WASM build, no app typecheck, and no NYC figure diff: no save holds the new form and no route moves.
- **L1a tests:**
  1. **`t5481_validate_takes_a_station_on_its_home_piece`** in wasm/platpic_tests.rs.
     - Fixture: `node_station(east, one, at)` at :465 (double track from the west into M, then `east` tracks on).
     - `End(1)` on the west piece's two keys passes with `east` set to 0, 2 and 1 (terminus, even joint, wider home).
     - Each of these gives `Tracks`: `End(0)` on that piece; a piece not ending at M; a `Slot` mixed with an `End`.
  2. **`t5481_home_station_swung_across_north_south_never_turns`** in save/tests.rs.
     - Copied from `t5655_swinging_a_terminus_across_north_south_keeps_its_tracks` (:2003), without its add-track step.
     - East of `scenes::node_station()` (wasm/tests/scenes.rs:311) is restated as `End(1)` on its piece by `a.run(Op::Station)`, then swung twice as in that test.
     - After each swing:
       - `node_heading` points the way the piece runs at East, and `der.turned` never holds East;
       - East's platforms read the same tracks (`t5600_off`, :1888);
       - L's stops there keep their side, and L runs;
       - `edit_impact()` is empty.
     - If the move tool rewrites East's platforms, use `Op::Node` through `a.run` instead, and name that tool for T-5860.
- **L1b tests:**
  1. **world/remap_tests.rs** (pure, like T-5532's):
     - `end_station_carried_by_split_and_join`: Split moves `End(1)` to `new_edge` and keeps `End(0)`. A flipped outer part's `End(0)` becomes `End(1)` on `onto`, with its key mapped, its face swapped, and a stop there flipped once.
     - `hand_maps_keys_and_flips_once`: `Hand` with and without `flip`.
  2. **`t5481_home_station_carried_by_split_join_and_relay`** in save/tests.rs, with East set up as in L1a test 2.
     - `add_point_middle` on East's piece puts East's platforms on the new piece as `End(1)`, on the same tracks, with L running and no impact.
     - A join back across that point leaves them on the same tracks. Make the join by placing a station near it, or call `join_within` directly if two tries don't join.
     - Making East's piece single with `a.run(Op::Edge)` re-lays both platforms on the one track, as a passing place.
     - Undo restores the bytes (`a.save()`).
  3. **`t5481_deleting_the_home_piece_hands_the_station_on`** in wasm/platpic_tests.rs, using the `node_station(2, ..)` fixture with a line from M to a station further east.
     - Deleting the west (home) piece hands M to the east piece, with keys matched through the joint.
     - The line keeps running, with its stops at M on the same side and track, and `edit_impact()` is empty.
     - Repeat with the east piece drawn from the east into M. This is the flipped case: sides flip exactly once.
     - Undo restores the bytes.
- If a shape doesn't come out in 2 runs, stop and report the shape needed.

## 11. Estimate and builder
- **Similar finished runs** (launch to landing):
  - T-5677: 77 min (+124/-143, Neon refactor)
  - T-5654: 107 min (+136/-43, station compass)
  - T-5655: 134 min (+73/-8, the `turned_ops` step, the closest kind of work to the hand-over)
  - T-5680: 38 min (+152/-200, delete)
- **L1a:** about +150/-90, mostly renames the compiler leads plus four small rules. **About 80 minutes** (70-100).
- **L1b:** about +260/-20, three carriers and the hand-over. **About 95 minutes** (80-120).
  - Safe stop if the run fills: land steps 1, 2 (the `End` arm and the `JoinPart` change), 4 and 7 with their tests.
  - File the hand-over as its own task: the `Hand` variant from step 2, plus steps 3, 5 and 6.
- **Together:** about 175 minutes, up to about 230 with a fix run. The design priced its whole landing 1 at 90.
- **Builder:** Gemini Neon for both (track work), with an Opus review before landing.

## 12. Notes for the later landings
- **T-5861:**
  - The heading line is already in (L1a), and the hand-over's side flip is already in (L1b).
  - T-5861 does the load conversion and writes `End` with its marker and a save-level bump.
  - It deletes `turned_round` and `turned_ops` once no slot station is left.
- **T-5860:** these still reset or renumber a home-piece station until T-5860 fixes them:
  - the four holds-slots guards, `axis_relay_ops` at oneway.rs:303 among them;
  - `shift_slot_stations` at links.rs:1240.
  - Also, platpic's picture frame follows `node_heading`.

## 13. Found on the way (not these landings; check before filing)
1. **A join may report "stop moved" when nothing moved.**
   - `Frozen` is told about `turned_ops`' renames (impact.rs:61) but not about a join's.
   - A flipped join renames keys and flips sides at stations with two or more platforms on one side (4-track anchors).
   - `diff_impact` (impact.rs:369-373) then compares against the old names.
   - If this reproduces, `Op::JoinSpread`'s apply can push its `TrackRemap::Join` into `Touch::handed`, and L1b's `Frozen::carry` covers it.
2. **T-5481's TASKS.md text is out of date:** it says "Op::Back re-pushed" and "Opus" (see section 2).

## Filing text for L1b (new id)
- **Line:** track-simplify. **Priority:** P1. **After:** `{after:T-5481}`. T-5860 becomes `{after:<new id>}`.
- **Title:** End stations carried across split, join, re-lay and delete
- **Context:** Landing 1b of notes/T-5481-plan.md. T-5532's remap gains the End arm (split, join) and a Hand variant: a delete hands the station to the piece in line, with keys matched through the joint and Frozen told. anchor_follow_ops re-lays it. Nothing writes an End yet. Neon, about 95 minutes.
- **Goal:** A station stored on its home piece stays on the same tracks through a split, a join, a track count change and a delete of its piece

VERDICT: simplest
edit time ok
derived state: none new
visible: nothing
on the edge: `End(i)` restates which end of the piece the node is; it moves only with `piece`, in the same remap arm, and validate checks it
