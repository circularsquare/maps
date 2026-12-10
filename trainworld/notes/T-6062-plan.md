# T-6062 plan: old saves convert before anything reads them (split from T-5861)

**Orchestrator, 12-10 (part of the plan):** (1) the `PlatformAt::Slot` variant is deleted in T-5862, not here; (2) the
validate tightening moves to T-5862 as "a by-track station is on its home piece" (not "no home"), since blueprint track
gets no platform; (3) the merge change is taken: in saves at level 47 or older a by-track station on a straight joint now
merges into one piece and keeps its tracks (old saves are a nicety, her rule).

Read-only round (Opus, 2026-12-10), against master e3132afb9 (T-5861 landed in 88699f952). Sources: notes/T-5861-plan.md
section 2.3 and its filing text, notes/T-5481-design.md landings 3-4, notes/T-5861.md. Paths are under
`trainworld/sim/src/track/` unless they start with `bin/` (`trainworld/sim/src/bin/`). Nothing was run.

## 1. Simplest model and invariant
**Model:** a platform has one stored form at runtime: on its home piece (`On`), or by its node's axis where no built
track ends there. An old save's by-slot numbers are not platforms: decode puts them in the load table, and one load step,
`remap::home_saved`, reads them right after the first derive, under the save's own ruler (the T-5600 turn folded in),
homes every station, renames every stored stop at it (line runs and the table's old rows), and empties the table. Load
and paste call it; nothing else reads a saved slot.

**Invariant:** *after `reload_with`'s first derive, `load_table.stations` is empty, every station with 1-2 track ends
and a built track there has `home_end(n)`, and no code path outside the edit tools' by-slot branches (dead, T-5862)
constructs `PlatformAt::Slot`.* So `migrate_runs`, `keep_backs`, the fill loop, `merge_old_stations`, `lay_old_*` and
every later reader see one station form. Rows R14, R15, R18, R22, R32; precedence line 2. No new row.

**Why nothing simpler works:**
- **Decode homes directly:** it can't. Node ports and headings come from the first derive (`home_pick` reads both).
- **Leave `Slot` until after merge (master today):** four load steps then read two station forms, which is what this
  task removes, and `Turned` stays to turn slots for saves below level 76.
- **Drop old slots and lay by `one`:** moves platforms off the player's tracks, which changes service (T-5481 design,
  constraint 1).
- **Convert inside `convert_frame`:** its only production caller, bin/demand_mem.rs:367, loads the result at the
  save's own level, so a converted save would turn twice. Writing the table back as read is simpler.

**On the edge:** in place, not ops. T-5861's step writes lines through `set_line`, which before `migrate_runs` would
write unmigrated lines, and paste needs it on a bare `Network`. In place is `turn_old_axes`'s proven shape (set the
station, rename `line_runs` and table rows, one derive; `refresh_line_views` rebuilds the caches).

## 2. Findings that change the filing text
1. **The `Slot` variant can't go here.** Deleting it deletes every constructor: the by-slot branches of onetrack,
   oneway, platpic, passing and draw (T-5862's list) and about 33 test sites that build slot stations on the network.
   After this task those branches are unreachable (each is guarded by a slot station, which nothing can make), so
   **T-5862 deletes the variant with every arm the compiler lists**: `place`, `slots_moved`, `platform_one_way`,
   `platform_tracks_of`, `slot_on`, `platform_on_as`, `put_place`, store.rs:782, layout.rs:34, ops.rs:1138-1165, and
   `axis_swap` if `axis_slot`'s by-axis arm can read the links (T-5481 design: "axis_slot stays as a lookup").
2. **Validate's tightening moves to T-5862 too, and can't be "no home".** `home_at` lays no platform on blueprint
   tracks (`anchor_laid(.., planned: false)`), so a station placed on a blueprint joint stays by axis until Construct;
   refusing every on-track station without a home would refuse that. The rule is "a by-track station is on its home
   piece": `by_track(n) && !home_ok` refused, `slots_ok` gone. It lands with the variant, since tests that set slot
   stations on the network and then edit would all fail under it first.
3. **Merge must take home stations.** `station_merge_within` refuses `by_track` (legacy.rs:313), so after the move no
   station of a level-47 save would merge. It takes `home_end(n)` instead. The `Join` remap already carries an End
   platform at the joint to `Mid(len0)` with its keys and flips its stops' sides (`JoinPart::new` lists
   `homed_ends`); `merge_ops` re-lays by `one` only where that keeps every platform's track (step 10), so a by-slot
   station keeps its tracks.
4. **No save level.** No byte changes meaning: bundle 0 still means a slot across the node, read into the table; only
   `convert_frame` writes one, as it read it.

## 3. Changes
### A. The table (net.rs, save.rs, save/decode.rs, save/encode.rs)
1. `LoadTable` gains `stations`: per station node, its saved slots in file order. Doc: "filled by decode, taken by
   `home_saved`".
2. decode.rs station block (:1746-1768): a bundle-0 place pushes its slot to the table; only `On` goes in `at`. LPX1
   (:763-783): the same for its bundle-0 extras (an entry reaching 2 slots sets `one` 0, as now). Its
   `if !extra.is_empty()` guard counts both kinds: an entry of bundle-0 slots only is read, not counted unread, and
   still sets `one` 0 (check fix 3).
3. save.rs `resolve_place` loses its bundle-0 arm (callers handle it first). `plat_place`'s None arm reads the table's
   slots for `n` in place of `Slot` platforms.
4. encode.rs: the platform block (:1368-1402) and LPX1 (:790-810) write a table station's slots in place of its
   by-axis platforms, through a new `put_slot` (0, slot, 0). Only `convert_frame` reaches it; a load has taken the table.

### B. One conversion (world/remap.rs, the owner of renaming)
5. `TrackRemap::home(net, n, slots: &[u8], turned: bool)`:
   - empty `slots`: `home_at` as now (edits pass `&[], false`);
   - else each saved `s` mirrored to `count - 1 - s` when `turned` (count from the first end's piece), mapped onto the
     `home_pick` piece through `axis_swap` (made `pub(crate)`; `slot_on`'s Slot arm loses its last caller), `keys`
     indexed by the saved `s`;
   - `flip ^= turned` in both arms;
   - a slot it can't map falls back to the `home_at` arm (picks freed: keys None); with no home at all (blueprint,
     junction) and `turned` or slots given, `Home { node, flip: turned, keys: None }` and the station stays by axis.
6. **`home_saved(net: &mut Network)`**, replacing `turn_old_axes`, `Turned`, `TrackWorld::home_stations` and
   `carry_stations`:
   - takes `load_table.stations` and `axes_old`;
   - per live station with ports: `turned` by `turn_old_axes`'s test (lowest end's bearing against `node_heading`),
     counted into `axes_turned` as now (both counts, bin/demand_mem.rs:376 prints them);
   - `TrackRemap::home`, then `set_station` directly (no undo, as the turn did; a refusal leaves it by axis);
   - renames in place every live line's `line_runs` (indexed by node, as `carry_stations` does) and each
     `load_table.lines` row: `ones` side and `plats` side and place through `stop_place`, dropping a pick whose
     place maps to None;
   - touches what changed and derives once.
7. `homed` passes `&[], false`; `home_ops` unchanged.

### C. Callers
8. world/load.rs `reload_with`: `home_saved` under `if load`, after `faces_onto_pieces`, where `turn_old_axes` was;
   the `home_stations` call (:85) goes. `lay_old_loops` and `lay_old_passing` stay where they are.
9. wasm/copy.rs `paste`: always derive the clip (clips are small) and call `home_saved` on it, in place of
   `turn_old_axes`; the paste edit's home step then finds nothing to do for an old clip.
10. legacy.rs `station_merge_within`: `by_track(n)` refusal becomes `home_end(n).is_none()` (NotTrack). `merge_ops`
    keeps `carried_stations` (End at the joint to `Mid(len0)`, keys and stop sides carried) and its own re-lay
    (`anchor_laid_on` by `one`, faces kept as `keep_faces` does) only where the re-lay names the same set of keys as
    the carried platforms; otherwise the carried list stands. So a station homed from the axis comes out exactly as
    master's merge laid it, in `anchor_laid_on`'s order (a flipped join carries `[key 1, key 0]`, which
    `same_as_anchor`'s ordered compare at legacy_merge_tests.rs:37 would refuse: check fix 4), and a by-slot station
    keeps its own tracks. One rule: re-lay unless it would move a platform off its track.

## 4. Readers, from grep, with the owner
| Thing | Owner | Readers / callers |
|---|---|---|
| `Turned` (goes) | world/ops.rs:81-143 | world/load.rs:221 |
| `turn_old_axes` (goes) | world/load.rs:201 | world/load.rs:38, wasm/copy.rs:169 |
| `home_stations` (goes) | world/load.rs:242 | world/load.rs:85 |
| `carry_stations` (goes) | world/remap.rs:370 | world/load.rs:254 |
| `TrackRemap::home` | world/remap.rs:105 | world/remap.rs:397 (`homed`) <- remap.rs:404 (`home_ops`) <- world/reroute.rs:110 |
| `axis_swap` | net/stations.rs:661 | net/stations.rs:657, :694, :696; new: remap.rs `home` |
| `slot_on` | net/stations.rs:690 | world/remap.rs:116 (moves to `axis_swap`), wasm/stations.rs:137, :1687 (On arm, unchanged) |
| `LoadTable` | net.rs:557 | write decode.rs:115-116, :471, :792, :1127; read decode.rs:1123, encode.rs:18, save/migrate_runs.rs:179, world/ops.rs:128 (goes) |
| `plat_place` | save.rs:569 | decode.rs:791, :1126, :1156, :1250 |
| `resolve_place` | save.rs:605 | decode.rs:766 |
| `put_place` | save.rs:579 | encode.rs:806, :1400 |
| `plat_slot` (unchanged; its None arm writes a table station's slot) | save.rs:560 | encode.rs:1135, :1204 |
| `axes_old` | net.rs:1472 | set decode.rs:76; read world/load.rs:37, wasm/copy.rs:161, :168 |
| `axes_turned` | net.rs:1474 | world/load.rs:231; bin/demand_mem.rs:376; save/tests.rs:2014, :2019 |
| `station_merge_within` | legacy.rs:310 | world/load.rs:283; legacy_merge_tests.rs:195, :239, :267, :326 |
| `merge_ops` | legacy.rs:436 | world/load.rs:290 |
| `convert_frame` | save/frame.rs:14 | bin/demand_mem.rs:367, bin/realsave.rs:522, :825, wasm/saves.rs:222, tests |

## Deletes
```
## Deletes
- world/ops.rs:76-143 Turned: the turn folds into TrackRemap::home
- world/load.rs:196-236 turn_old_axes, :238-260 home_stations, and their calls at :37-39 and :85
- world/remap.rs:368-392 carry_stations (home_saved renames in place)
- world/remap.rs:114-119 the d.at Slot read in TrackRemap::home (reads the table's slots)
- save/decode.rs:1749-1750 and save.rs:606-608 the bundle-0 Slot construction
- save.rs:572 plat_place's Slot read
- wasm/copy.rs:168-170 the turn_old_axes call
```

## 5. What the player will see
Nothing in normal play. Old saves load with every platform and pinned stop on the same track and side; their lines are
worked out from stations already on their home pieces, so a save from before level 72 picks the same platforms. A
level-47-or-older save's station placed by track on a straight joint now becomes a station on one piece like its
neighbours, keeping its tracks (before, it stayed a joint). No new player text, no changelog item.

## 6-7. Edit time and derived state
**Edit time ok.** Load: one pass over nodes, one over lines' stops, one derive (one derive fewer than the turn plus
T-5861's step). Edits unchanged. Paste: one clip-sized derive. No whole-world scan in a loop; no cache skipped.
**Derived state: none new.** The table's slots are decode output, read once and taken.

## 8. Production files
- world/remap.rs#TrackRemap::home#homed#home_saved#carry_stations
- world/load.rs#reload_with#turn_old_axes#home_stations
- world/ops.rs#Turned
- net.rs#LoadTable
- net/stations.rs#axis_swap (visibility only)
- save.rs#resolve_place#plat_place#put_slot
- save/decode.rs#read_body (station block)#decode (LPX1 block)
- save/encode.rs#body_at (platform block)#encode_as (LPX1 block)
- legacy.rs#station_merge_within#merge_ops
- wasm/copy.rs#TrackApi::paste
- Tests: save/tests.rs, legacy_merge_tests.rs, tests.rs#unhome (merge callers drop it)

**Overlap with open trees, by function:** none edited in common. T-6013 changes `runs::autofill_in`, which
`reload_with`'s fill loop (world/load.rs:66) calls unchanged; T-6024 (wasm/lines.rs `order_gap`, `hop_reaches`) and
T-5877 (wasm/vias.rs, crossovers.rs, route_search.rs; net.rs's `VirtualHop` re-export near :1708, far from
`LoadTable` at :557) touch nothing here.

## 9. Done command, tests, fixtures
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`:
  unhomed none, NYC 109 and Tallinn 30 running, byte-same round trip (T-5861's result).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/load-invariants.mjs`
- `node trainworld/checks/gates.mjs --change refactor`
- First rewrite the doc comments that name the gone functions: net.rs:555 (`LoadTable`), net.rs:1471 (`axes_old`),
  save.rs:329 (`AXIS_LEVEL`), save/tests.rs:2007 (the t5600 test's doc), all to name `home_saved` (check fix 2). Then
  `git grep -n -e turn_old_axes -e "Turned" -e home_stations -e carry_stations trainworld/sim/src` finds nothing;
  `git grep -n "PlatformAt::Slot(" trainworld/sim/src -- ":!*tests*"` finds only T-5862's list (none in save/,
  world/load.rs, world/remap.rs, wasm/copy.rs).
- At landing the orchestrator runs the NYC figure diff; expect no line to move.

**Tests:**
1. Unchanged and green: `t5861_old_save_stations_go_onto_home_pieces` (same tracks, price, upkeep; `axes_turned`
   [2, 0] in `t5600_old_save_turns_its_west_station_once`), `t5861_pasting_an_old_clip_keeps_its_tracks`,
   `t5677_older_save_keeps_its_stops_through_load`, `t5677_frame_conversion_keeps_an_older_saves_stops`.
2. New `t6062_old_slot_station_converts_before_runs_are_made` (save/tests.rs): `t5600_pinned()` (the `node_station`
   scene with L's stop at Mid pinned; not `standin_plat_scene`, whose stations are anchors and would trip `unhome`'s
   `home_end` assert: check fix 1). Record `t5600_tracks`, put Mid back by slot with `tests::unhome(&mut s.a.w, s.mid,
   true)`, save with `older_save` (no LRS1). Loaded: Mid has `home_end`, `t5600_tracks` equals the recorded value
   (platforms and the pinned stop on the same tracks), L runs, `load_table` is empty.
3. New `t6062_frame_conversion_keeps_saved_slots` (save/tests.rs): the same bytes through `convert_frame` Lcc then Merc
   load to the same `line_runs`, station tracks and `home_end` as the direct load.
4. legacy_merge_tests.rs: the merge tests drop `unhome(.., false)` (stations as the tool homes them) with every count
   and `same_as_anchor` assertion kept, `t3961_chain_of_stations_with_flipped_pieces`'s `m2` (a flipped join)
   included. If one differs, stop and report it with both platform lists.

If a test shape doesn't come out in 2 runs, stop and report the shape needed.

## 10. Estimate and builder
Similar runs, launch to landing: T-5677 77 min (the load table, +124/-143), T-5914 81 min, T-5656 94 min (a load-time
turn), T-5861 third run 125 min. This: about +110/-140 production, 2 new tests, the merge tests' edits. **About 100
minutes (85-130)**, one landing; no clean split (every step reorders the same load). Builder **Gemini Neon** (track
rework), with an Opus review of the merge and ruler steps before landing (data correctness, as T-5861).

**What T-6062 leaves for T-5862** (its Context should gain these): delete `PlatformAt::Slot` with every arm the
compiler lists (section 2 item 1), rewrite the ~33 test sites that build slot stations (overtake, exact, oneleg,
trackflip, rebuild, platpic, anchor, save tests; `slot_parity_tests.rs` and `tests::axis_slots` / `unhome(by_slot)`
go), validate's "by-track means home" (item 2), and its own list (the five tools' by-slot and by-axis branches,
`axis_relay_ops`, `shift_slot_stations`, the `slot_station` guards). About 70-80 minutes, no longer pure deletion.

VERDICT: simplest
edit time ok
derived state: none new
visible: nothing in normal play; a level-47 save's by-track station on a straight joint now merges, keeping its tracks
on the edge: home_saved is in place, not ops, so it runs before lines are migrated and on a paste's bare clip
gaps: the Slot variant and validate's tightening move to T-5862 (filing text said T-6062); T-5862's estimate grows
