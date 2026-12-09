Write is turned off in this session, so I couldn't create the plan file. The whole plan is below. Nothing was run and no files were changed.

# T-5860 plan: edit tools and readers find a station's home piece (landing 2 of notes/T-5481-design.md)

Read-only round (Opus, 2026-12-09). Written against master a57dbc460 (T-5481 L1a is 9e704aec2) plus the L1b section of notes/T-5481-plan.md. T-5914 is building L1b now in `.tw-trees/t5914`; I read its uncommitted diff on 12-09, and "t5914 tree" below marks code that diff already has. Paths are under `trainworld/sim/src/track/` unless they start with `docs/`. Save this as `trainworld/notes/T-5860-plan.md`.

## Context
- After L1a and L1b, a station on a joint or track end can be stored on one home piece, as `PlatformAt::On { piece, key, along: Where::End(i) }`. Split, join, re-lay and delete carry it. Nothing writes one until T-5861.
- Readers and edit tools still assume such a station holds `Slot`s. Once T-5861 switches every station over, they would:
  - rename its keys as if they were slots;
  - reset it to by-axis;
  - refuse it;
  - miss trains arriving on its other piece.
- T-5860 makes every reader and tool right for a home-piece station. Every existing station keeps the branch it takes today.
- This is one landing, about 85 minutes.

## 1. Simplest model and invariant
- **Model.** A home-piece station is read as an anchor on its home piece, standing at that piece's end:
  - its platforms are that piece's tracks;
  - a train arriving from side 0 runs a to b on it (L1a points the heading along the home piece, for End(0) and End(1) alike);
  - nothing about it is counted across the node.
- **What an anchor never has** is a second piece at its node. A train on that piece stops at the platform of the home track its stored link leads to. One function finds it: `home_track(n, t)`, built on T-5914's `home_mate`.
- **Invariant.** *Every reader and edit tool finds a home-piece station's platforms through `home_of`, and a train's platform there through `home_track`. At an even joint whose tracks carry on slot to slot, each answer is the one the same station stored by slot gives today.*
  - The second half is what lets T-5861's switch leave trip figures alone.
  - Rows R14, R15, R22; precedence line 2. No new row.
- **Why nothing simpler works:**
  - *Derive slots for a home-piece station on each read.* That is the derive-and-repair shape T-5481 removes, and it fails where the track counts differ.
  - *Have `anchor_of` return home-piece stations too.* Its ~130 readers mean "stands inside a piece" (cuts, chainage, `platform_cover`, `anchor_stretch`), and an `End` has no chainage. Only the readers whose node branch does slot arithmetic widen (17 sites).
  - *Map trains through the node's axis (`axis_swap`).* That is right only at even, straight joints. The links are what is stored (R9).
- **On the edge: the pick among several mates.**
  - At a count change, one single track links to several home tracks. T-5914's `home_mate` takes the first.
  - T-5860 takes first the mate whose track runs away from the node on the home piece, else the first.
  - Without this, a train coming off single track can be told to stop at the other direction's platform.
  - It is a rule over stored ways and links, not a repair.

## 2. Changes from the design, found in the code
1. **`is_staying_node_station` (links.rs:1316) is not a "holds slots" guard, so it stays.**
   - It means "a node station" and sets the no-cut zone. Narrowing it would let a removal cut through a home-piece station's platforms.
   - The real slot-only sites are links.rs:969 (Step 2's equal-count fixed point) and crossings.rs:326.
   - The design's other three guards are right: oneway.rs:303 and :653, links.rs:1484.
2. **Readers the design did not list**, each wrong for a home-piece station:
   - `place_track` (platgoal.rs:419) reads a pick as an axis slot.
   - `node_tracks` (stations.rs:300) and `active_node_tracks` (capacity.rs:681) take the most tracks at the node.
   - `layout_of` (layout.rs:29-36).
   - The `Slot`-only matches in `station_clear_off` (crossings.rs:414-420), `node_station_has_slot` (links.rs:1337-1341), reduce (rebuild.rs:477-492) and `one_way_station_tracks` (lines.rs:1164-1177, a hand copy of `platform_on`).
   - `one_track_ops` (rebuild.rs:1005) resets a non-anchor to by-axis.
3. **`Issue::StationClear` is skipped for a home-piece station. The design said the move "stays".**
   - The move (crossings.rs:327, draw.rs:133 `clear_station_ops`) exists because slots can't hold where counts differ. A home-piece station can.
   - Moving it breaks precedence line 2, and `clear_on` (draw.rs:171-177) would refuse it anyway, since it only maps `Slot`.
   - After T-5861 nothing on track reaches the move, so T-5862 can delete `clear_station_ops`. Orchestrator's call; I recommend it.
4. **A removal at a home-piece station drops only the track removed.**
   - `through_station`'s peers (oneway.rs:232-246) and Step 2 exist only to keep slot counts equal (precedence line 1).
5. **T-5914's tree already matches a train on the other piece**, inline in `platform_on_as` (t5914 tree stations.rs:626-641).
   - T-5860 moves that into `home_track`, so `axis_slot` reads the same function.
   - T-5860 adds the way pick to `home_mate`.
6. **For T-5914's review: `one` means two different things in that tree.**
   - It lays End platforms with `along = 1` (t5914 tree stations.rs:520), so there `StationData::one` means "with the home piece".
   - `platform_one_way` (stations.rs:169-185), `one_side` (:713), `axis_along_heading` (:708) and platpic's `by_axis` (:525) read it by the compass. The design leaves it as "the compass for every station".
   - Result: a station whose home piece runs west gets the other way's platform.
   - Fix: `one_for_travel(th)` for `End` too. Step 12 assumes the compass meaning.

## 3. Steps

### A. One lookup (net/conns.rs, net/stations.rs)
1. **conns.rs `home_mate` (T-5914).** Where `linked_ends` gives several mates on `c_to`:
   - take first the one whose `slot_ways` bit runs away from the node on `c_to` (`WAY_AB` where `c_to & 1 == 0`, else `WAY_BA`);
   - else the first.
   - The `joint_slot` path is unchanged.
2. **stations.rs, new `home_track(n, t) -> Option<u8>`, beside `home_of`.** Only for `(h, End(i))`:
   - `t`'s own key where `t` is on `h`;
   - else `home_mate(n, c_t, slot_of(t), h << 1 | i)` as a key on `h`, where `c_t` is the port end of `t`'s piece at `n`;
   - None means no platform for that track.
3. **stations.rs `platform_on_as` (:586).** An `End` platform matches when `home_track(n, t) == Some(key)`, computed once per call. T-5914's inline arm becomes this call.
4. **stations.rs `axis_slot` (:526).** After the anchor check, `(h, End(_))` returns `h`'s slot of `home_track(n, t)?`.
   - So `stop_point_as`'s key (stops.rs:66) is the platform's home slot from either piece.
   - Capacity keys platform tracks by it (capacity.rs:708, :756, :772).
5. **stations.rs, new `slot_station(n)`** = `by_track(n) && home_of(n).is_none()`. It goes with `Slot` in T-5862.

### B. Station readers (`home_of` where the node branch does slot arithmetic)
6. **stations.rs:**
   - `node_tracks` (:301) and `station_tracks` (:311) read `home_of`; `station_tracks` calls `anchor_followed(e, w, ..)`.
   - `slot_place` (:549-564) tries `home_of` first and returns `(e, w.s(len))`; otherwise a by-track station gets its first end. The named-piece search (:556-560) goes.
7. **capacity.rs `active_node_tracks` (:683):** `home_of`.
8. **platgoal.rs:**
   - `place_slot` (:319): `home_of`.
   - `place_track` (:423): the home branch returns `(h, slot_of(place), side 0 → WAY_AB, side 1 → WAY_BA)`.
9. **store.rs `station_base_built` (:775):** `home_of(n).is_some()` prices on `platform_tracks_now`, as an anchor is priced.
10. **loops.rs `wants_loop` (:48):** `home_of`.
11. **layout.rs (:29-36):** an `End` platform has no faces, so it is counted with the slot platforms by `(m, key)`.

### C. Edit tools
12. **onetrack.rs `station_for_one` (:126):** `home_of`, then `anchor_laid(e, w, one, false)` plus `keep_faces`. One call covers both kinds.
13. **passing.rs `passing_parts` (:277):** `home_of`.
    - New platforms are `On { piece: e, key, along: w, face }`, with face 0.
    - No `plats_renamed`, since keys don't move.
    - The cuts run first, so `e` is already the home after T-5914's split remap.
14. **platpic.rs:**
    - `station_place` (:430): `slot_place(n).or_else(node_place)`.
    - `add_station_platform` (:212): `home_of`. A home-piece station gets face 0, is charged as the `Slot` branch is, and gets no `FACE_BLUEPRINT`.
    - `edit_platform_edges` (:271-304): on an `End` platform, removal and a move to another key are taken (face kept at 0, uncharged as a slot trade); edges are refused, as for `Slot`.
    - `station_rows` (:621): edges are read for `Mid` platforms only.
15. **oneway.rs `through_station` (:197-205).** `place(e, s)` becomes:
    - home piece: its `On` platform by key;
    - otherwise, at a `slot_station`: the `Slot` path;
    - otherwise None, so no peer is removed.
    - `anchor` stays for the cut parts (:223).
16. **Guards to `slot_station`:** oneway.rs:303 and :653; links.rs:969 and :1484; crossings.rs:326.
    - At crossings.rs:326 a home-piece station `continue`s: no rename, no `shifted`, no StationClear.
    - A home piece that loses a track is re-laid by T-5914's `anchor_follow_ops` before `check` runs (world/reroute.rs:120, :311).
17. **`platform_on` replaces the hand copies.** It gives slot stations the same answer, because `axis_slot` does the same `as_is` arithmetic.
    - links.rs:1337-1341
    - crossings.rs:414-420
    - lines.rs:1169-1176
    - rebuild.rs:477-492, as one count per track
18. **rebuild.rs `one_track_ops` (:1005):** `home_of`. Lay on `wide` where the home is the piece being widened, else on the home's own tracks.
19. **net.rs `slots_moved` (:361):** the `On` arm goes.

### D. Docs
20. **docs/track-and-service.md :1089-1093.** After "or on a piece's tracks for a station off the track, an anchor", add: "or on its home piece's tracks for a station on a joint or track end (`Where::End`, T-5481), whose pieces may then differ in count: a train on the other piece stops at the platform of the home track its stored link leads to (`home_track`; at a count change the one running away from the node first), and no link means no platform for it".
21. **docs/track-rules.md R15:** the Code column adds `net/stations.rs` `home_track`.

**Safe stop if the run fills:** land A and B with tests 1 and 2, and file C (steps 12-19 and test 3) as its own task. Any subset is safe, because nothing writes an `End` yet.

## 4. Readers, from grep, with the owner
- **`home_track` (new):** owner net/stations.rs. Readers: `platform_on_as`, `axis_slot`.
- **`home_mate`:** owner net/conns.rs (T-5914). Readers: t5914 tree world/remap.rs:83, and `home_track`.
- **`platform_on` / `platform_on_as`:** owner net/stations.rs:582-597.
  - Readers today: stops.rs:65; perdir.rs:83, :162; crossovers.rs:230; platgoal.rs:452; platpic.rs:539.
  - New readers: links.rs:1337, crossings.rs:419, lines.rs:1172, rebuild.rs:477-492.
- **`axis_slot`:** owner stations.rs:526.
  - Readers: stations.rs:588, :657, :667; stops.rs:66; crossovers.rs:235; lines.rs:1174 (goes); oneway.rs:204, :242; platpic.rs:184, :239, :508.
  - Only stops.rs:66 and stations.rs:588 reach a home-piece station.
- **`home_of`:** owner stations.rs:375.
  - Readers on master: :387, validate.rs:302, derive.rs:368. T-5914 adds `homed_ends` and `TrackRemap::hand`.
  - T-5860 adds: stations.rs:301, :311, :531, :549; platgoal.rs:319, :423; capacity.rs:683; store.rs:775; loops.rs:48; onetrack.rs:126; passing.rs:277; platpic.rs:212; oneway.rs:197; rebuild.rs:1005.
- **`slot_station` (new):** owner stations.rs. Readers: oneway.rs:303, :653; links.rs:969, :1484; crossings.rs:326.
- **`slots_moved`:** owner net.rs:357. Callers: crossings.rs:331, links.rs:1496, oneway.rs:669, all behind `slot_station` after this landing.
- **`slot_place`:** owner stations.rs:549.
  - Readers: stations.rs:567; wasm/stations.rs:134, :1678; platpic `station_place`.
  - `slot_on` (:572) is only called with that piece, so it takes its `piece == e` arm.
- **`place_track`:** owner platgoal.rs:419. Readers: platforms.rs:75, :1029.
- **`place_slot`:** owner platgoal.rs:318. Readers: platgoal.rs:177, :258; platforms.rs:1093, :1109, :1119.
- **`node_tracks`:** owner stations.rs:300. Readers: stations.rs:351, :699, :704, :714; stops.rs:70; onetrack.rs:30, :84, :133, :328; passing.rs:32; wasm/stations.rs:1012, :1095.
- **`active_node_tracks`:** owner capacity.rs:681. Readers: stops.rs:63, :117, :121; overtake.rs:44.
- **`station_tracks` (prices):** owner stations.rs:310. Readers: costs.rs:64, :156; store.rs:719.
- **Unchanged.** Their node branch already reaches the home platform through `platform_on`: `side_places` (platgoal.rs:224), `aimed_platform` (:288), `platform_ways` (stations.rs:610), perdir.rs:59 and :89, `outer_plat_ops` (passing.rs:355), `station_rows`' platform rows (platpic.rs:537), `way_station_ops` (oneway.rs:608).
- **Also unchanged:** `on_loop` (loops.rs:90), `is_staying_node_station`, kept.rs.

## Deletes
```
## Deletes
- PlatformsAt::slots_moved's On arm (net.rs:361): a key is never renamed by a slot map
- slot_place's named-piece search (net/stations.rs:556-560): home_of answers it
- links.rs node_station_has_slot's slot arithmetic (:1337-1341): platform_on
- crossings.rs station_clear_off's slot arithmetic (:417-419): platform_on
- lines.rs one_way_station_tracks' copy of the platform match (:1169-1176): platform_on
- rebuild.rs reduce's Slot arithmetic for node stations (:480-491): platform_on per track
```
T-5862 then deletes `slot_station` and every branch it guards. If finding 3 is taken, it also deletes `clear_station_ops` and `clear_on` (draw.rs:133-200).

## 6. What the player will see
**Now: nothing.**
- Every new branch is reached only by a home-piece station, and nothing writes one until T-5861.
- Anchors still take the same branches (`home_of` equals `anchor_of` for them).
- Slot stations still pass `slot_station`, and by-axis stations are not `by_track`.
- The `platform_on` swaps give slot stations the same answer.
- No player text, no changelog item.

**After T-5861:**
- A train coming off single track into a station where double track starts stops at its own direction's platform.
- Adding a track beside a joint station no longer moves the station off the joint.
- Removing a track at a joint station removes only that piece's track.
- A station beside track still in the blueprint is priced as Construct will lay it, as anchors already are.

## 7. Edit time
**Ok.**
- `home_track` reads one node's few platforms, plus one joint's records and pair list or one `linked_ends`. It runs per stop point at a home-piece station, in place of `axis_slot`'s work of the same size.
- `slot_station` reads a node's few platforms.
- Reduce's `platform_on` runs once per track of a piece being reduced.
- No whole-world scan inside a loop over stops, pairs or lines; no cache skipped; nothing added per preview or per save.

## 8. Derived state
**None new.**
- `home_track` reads the stored links and ways on each call.
- The home piece is stored once (L1a), and only T-5914's remap arms change it.

## 9. Production files
- **Code:**
  - net/stations.rs, net/conns.rs, net.rs, capacity.rs, platgoal.rs, net/store.rs, loops.rs, passing.rs
  - wasm/layout.rs, wasm/onetrack.rs, wasm/platpic.rs, wasm/oneway.rs, wasm/links.rs, wasm/crossings.rs, wasm/lines.rs, wasm/rebuild.rs
- **Tests:** save/tests.rs, wasm/platpic_tests.rs.
- **Docs:** docs/track-and-service.md, docs/track-rules.md.
- **Overlap with open trees:**
  - t5914 lands first.
  - t5475 (crossings, lines, links, oneway, rebuild), t5900 (stations.rs, lines.rs), platform-seams-2 (loops, stations.rs, rebuild) and balloon-kind (capacity.rs) touch the same files. Whichever lands second rebases.

## 10. Done command, tests, fixtures
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. No `--full`: no saved station changes form.
  - `node trainworld/checks/gates.mjs --change feature`.
  - `git grep -n "PlatformAt::On { key, .. } => \*key = to" trainworld/sim/src` finds nothing. Use `git grep`, since Gemini workers can't run `rg`.
  - No WASM build, no app typecheck, no NYC figure diff.
- **Budget:** "Trip figures, sim", no benchmarks.
- **Caution:** compare `a.save()` bytes only and never load a home-piece station; it saves as a distance until T-5861 (T-5481 review, finding 5).
- **Tests:**
  1. **`t5860_home_station_reads_as_its_slot_station`** (save/tests.rs).
     - Fixture: `scenes::node_station()` (wasm/tests/scenes.rs:311). Mid stands by slot on three tracks at the even joint of `xm` and `my`.
     - Record before:
       - for each of L's stops at Mid, its stop point's physical track (`t5600_off`, save/tests.rs:1888) and its key;
       - `side_places(mid, 0/1)` as physical tracks;
       - `platform_ways`, `station_tracks`, price, upkeep and `run_passes`.
     - Restate Mid as `End(1)` on `xm` with the keys at the old slots, as `t5481_home_station_swung_across_north_south_never_turns` (save/tests.rs:2319) does for East.
     - After: every record the same, L runs, `edit_impact()` empty.
  2. **`t5860_trains_off_single_track_stop_at_their_ways_platform`** (platpic_tests.rs).
     - Fixture: `node_station(1, 0, vec![])` (:465), double from the west into M and single on the east.
     - Restate M with `anchor_laid(west, Where::End(1), 0, false)`. Add W (500, 0) and E (3500, 0) with `station` (:60), and line W-M-E with `line` (:96).
     - Assert:
       - L runs;
       - each run's stop at M is at the platform on the home track running its way;
       - `home_track` of the single track gives the westbound key;
       - `run_passes` is all false;
       - `side_places(m, s)` has one key per side;
       - `station_picture(m)` lists L beside both platforms.
  3. **`t5860_edit_tools_keep_a_home_station_on_its_tracks`** (platpic_tests.rs).
     - Fixture: `node_station(2, 0, vec![])`, restated as `End(1)` on the west piece, with line W-M-E and `construct_all`.
     - Steps:
       - a. `add_track` on the west piece: keys unchanged, no StationClear.
       - b. `set_station_way` one way, then both.
       - c. `move_platform` to the added track, then undo; `set_platform_edges` on an `End` platform is refused.
       - d. Delete the added bare track: still `by_track` and `End`.
     - After each step:
       - `home_of` is `End` on that piece;
       - platforms are on the same physical tracks;
       - L runs, and `edit_impact()` is empty;
       - undo restores `a.save()` bytes.
- **If a shape doesn't come out in 2 runs,** stop and report the shape needed.

## 11. Estimate and builder
- **Similar finished runs** (launch to landing, from launches.jsonl and landings.jsonl):
  - T-5481 L1a: 33 min (+139/-76 over 20 files);
  - T-5852: 67 min (+292/-50);
  - T-5677: 77 min (+124/-143);
  - T-5655: 134 min (the closest semantic care).
- **This landing:** about +130/-70 of production code over 16 files, every rule settled above, plus about 220 lines of tests.
  - **About 85 minutes (70-100).** The design priced it at 80.
  - Under the 150-minute line, so no split.
- **Builder:** Gemini Neon, with an Opus review before landing.

## 12. For the orchestrator
- **Finding 3** (a home-piece station skips StationClear): your call. I recommend taking it; record it in DECISIONS.md if you do.
- **Finding 6** goes to T-5914's review: `along = 1` in `anchor_laid_on` gives `StationData::one` a second meaning.
- **For T-5861:** the "After T-5861" list in section 6. Its station-price proof should expect stations beside blueprint track to be priced by the anchor rule.

VERDICT: simplest
edit time ok
derived state: none new
visible: nothing until T-5861 writes a home-piece station
on the edge: the way pick among several linked mates where the counts differ; it is a rule over stored ways and links, and it keeps a train off the other direction's platform
