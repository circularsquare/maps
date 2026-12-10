# T-5862 plan: one way to save a platform, its track (T-5481 landing 4)

**Orchestrator 18, 12-10, after landing A's Opus review (artifacts/trainworld/claude-reviews/t6099-code-written.md, FAIL on two findings):** landing A fixes them in one place, which replaces the "one line, no new rule" for its fallback: (1) `home_pick` takes `has_built` as its first key, so at a built/blueprint joint the built piece wins and saves load as before (t5531 real saves byte-same); (2) one helper, `include_planned`, gives the planned-track fallback to both `anchor_laid_on` and `anchor_followed`, so homing and following an edit read one rule. Both are my calls, reversible.

**Folded at launch (orchestrator 16):** notes/T-5862-check.md (PASS WITH FIXES) is part of this plan: landing A (T-6099) does its "gaps" items under Landing A, landing B (T-5862) its items under Landing B; read them there. The call that blueprint track gets a home piece (reversing T-6062's note 2) is the orchestrator's, reversible, and Neon's check weighs it at its top (T-6062's note 2 mixed up planned tracks on a built piece with blueprint pieces): follow what the check says there.

Read-only round (Opus, 2026-12-10), against master d0ade8b2d (T-6062 landed in b6e5e83ef). Paths are under
`trainworld/sim/src/track/`. Nothing was run.

## Simplest model and invariant
**Model:** a platform on track is saved one way, `PlatformAt::On` on its station's home piece. `PlatformPlace::Axis` is
left for a station with no track ends. Nothing turns, mirrors, renumbers or moves a station after an edit; only the load
step `home_saved` reads an old save's slots (from `load_table`, never from a platform).

**Invariant:** *every station with 1-2 track ends on a live piece has a home piece after any edit or load, and nothing
constructs a platform any other way.* Rows R14, R15, R18, R22, R32; precedence line 2. No new row.

**Why nothing simpler works, and the one gap in it.** After T-6062 the slot form is built in play only by tools that
first turn a **by-axis station on track** into slots (`pinned_at`, platpic `axis_slots`, passing's no-home branch), and
`homed` then converts those slots in the same edit. Such a station exists only where `home_at` lays nothing: a home
piece whose tracks are all blueprint (`anchor_laid(.., planned: false)`). Deleting the variant alone would leave those
tools with nothing to write for a blueprint station, so they would refuse (a drag, a passing place, a pin). The general
fix is that blueprint stations take their home piece too: `home_at` lays on the blueprint tracks when no built one is
there. A platform on a blueprint track is already a supported state (T-4849, `on_planned`: it serves nothing and is
priced at Construct; `station_tracks` prices a home piece in the blueprint). Then no by-axis station sits on track, every by-axis branch at a node with track ends is
dead, and the docs already say so (track-and-service.md "Only a station with no track goes by its node's axis").
**This reverses T-6062 note (2)**'s premise ("blueprint track gets no platform"); its validate wording stays.

## Split: two landings (whole is about 130 min)
- **Landing A, new task, first: "Stations on blueprint track take their home piece"** (L:track-simplify, P1).
  Goal: a station on track always has a home piece, and nothing turns a station's platforms into slots or moves it
  off a joint. Neon, about 55 min. Its own section below.
- **Landing B, T-5862 {after: A}:** delete the slot form. Pure deletion after A. Neon, about 75 min.

## Landing A: changes
1. `net/stations.rs#home_at`: when `anchor_laid(.., false)` is empty, `anchor_laid(.., true)`. One line, no new rule.
2. `wasm/crossings.rs#segment_ops`: its per-station loop (slot shift, by-axis pin) goes, and its `shifted` result;
   `#add_track_plan_on` loses `shifted` and its `plats_renamed`; `#pinned_at` goes.
3. `wasm/oneway.rs#way_station_ops` goes (it only acts on `!by_track` stations); its callers `#oneway_plan_on` and
   `wasm/platforms.rs#flex_way_ops_for` drop the call.
4. `wasm/platpic.rs#move_platform`: after the `On` early return, refuse (`PlatformOffTrack`); its by-axis and slot
   tail goes. `#platforms_move` becomes "its platforms name their tracks"; `#axis_slots` goes.
5. `passing.rs#passing_parts`: the `None` (no home) branch refuses `PassingHere`.
6. With nothing left raising it: `Issue::StationClear`, `wasm/draw.rs#with_clear#clear_station_ops#clear_on#clear_lines`
   go (T-5860 finding 3, recommended there and taken here); `crossings.rs#add_track_plan` and `oneway.rs#oneway_plan`
   call their plan directly; `wasm/copy.rs#named` drops the arm.
7. Docs: ui-inspectors.md's drag text (the "by-axis node station" sentence, T-5444) goes.

## Landing B (T-5862): changes
1. `net.rs`: `PlatformAt::Slot` and its doc words; `PlatformAt#place` keeps the key arm; `PlatformsAt#slots_moved`;
   `LineData#plats_moved`. The enum keeps one variant (a struct rename is 226 mechanical sites, not this task); each
   `if let`/`let else`/`matches!` the compiler then flags as irrefutable becomes a plain `let`.
2. `net/stations.rs`: `#platform_one_way`'s Slot arm, `#platform_tracks_of`'s key pair, `#slot_station`, `#slot_on`'s
   Slot arm, `#platform_on_as`'s Slot arm and its `axis_slot` lookup.
3. `net/validate.rs#check_node_with`: `slots_ok` goes; refused is `(!by_track && piece_shares_a_way) || (by_track &&
   !home_ok)`: "a by-track station is on its home piece" (T-6062 note 2).
4. `net/store.rs#station_base_built`: the by-slot block after the `home_of` block. `save.rs#put_place`: the Slot arm.
   `wasm/layout.rs` (`layout_of`): the Slot pattern. `world/ops.rs#plan_spread_edits`: the three Slot arms.
5. `world/remap.rs#homed`: `TrackRemap::home(net, n, &[], false)` (T-6062 plan step 7). `world/ops.rs#plats_renamed` goes.
6. Edit tools' by-slot branches: `wasm/onetrack.rs#station_for_one` (the `!old.at.is_empty()` block);
   `wasm/oneway.rs#through_station` (Slot arm of `place`, the peers loop), `#axis_relay_ops`, `#removed_slot_stations`;
   `wasm/platpic.rs#add_station_platform` (the `by_track` block), `#edit_platform_edges` (`slot_of`, the Slot arm);
   `wasm/links.rs#plan_removal` (Step 2 fixed point), `#post_split_removal_ops` (relay, shift, `shifts` rename),
   `#shift_slot_stations`; `wasm/rebuild.rs#plan_edges` (relay, `singled` if then unread, `removed_slot_stations`, rename).
7. Tests (rule for each site below): a test whose subject is the slot form goes (`slot_parity_tests.rs`,
   `t5860_home_station_reads_as_its_slot_station`, the overtake slot helper, the `removed_slot_stations` and slot-trade
   tests); a test that only uses a slot station as its fixture places it with the station tool and asserts the same
   tracks by key. `tests.rs#unhome` loses `by_slot`; `tests.rs#axis_slots` goes, its two callers assert keys. The two
   T-6062 old-save tests build their old bytes from a by-axis station plus a `load_table.stations` entry (encode writes
   that through `put_slot`), not from a Slot platform.
8. Docs: test-scenes.md `node_station` row ("its platforms by slot on slots 1 and 2" becomes its home piece's two
   southern tracks); ui-building.md's "the slots past it move down"; any other `by slot` line in docs/ about stations.
- **Left as is:** `axis_slot`, `axis_swap`, `axis_platform_slots`, `TrackRemap::home`'s slot arm (load only),
  `save/encode.rs` `OutPlace::Slot` (a saved slot for `convert_frame`, not a platform), legacy.rs `merge_ops`'s
  by-axis fallback (old saves; unreached after A, left to the code health review).
- **`StationData::one`:** already read from the platforms for every by-track station (`station_one` -> `one_way_of` ->
  `platform_one_way`, compass at the platform); stored only by-axis. Nothing to do; T-5656 is closed. No task.

## Readers, from grep (owner first)
| Thing | Owner | Readers |
|---|---|---|
| `PlatformAt::Slot` | net.rs:418 | net.rs:339, :359; net/stations.rs:209, :352, :696, :711; net/store.rs:782; net/validate.rs:298; passing.rs:312, :317, :326; save.rs:588; wasm/crossings.rs:369; wasm/draw.rs:172; wasm/layout.rs:34; wasm/onetrack.rs:136-137, :162; wasm/oneway.rs:192, :231, :634, :642; wasm/platpic.rs:191, :248, :252, :273, :279, :529; world/ops.rs:1101, :1115, :1128; world/remap.rs:505 |
| (tests) | | overtake/tests.rs:82, :524, :550, :605; save/tests.rs:1123, :1440, :1908, :2606, :2645; tests.rs:70, :75, :87, :973-974, :1698-1699, :1931-1932; net/stations.rs:1871; wasm/anchor_tests.rs:669; exact_tests.rs:62-63, :471-472, :978-979; oneleg_tests.rs:864-865; platpic_tests.rs:378, :568-573, :677; rebuild_tests.rs:891; slot_parity_tests.rs (file); tests/scenes.rs:536; trackflip_tests.rs:293, :430, :581, :617, :653; trackplat_tests.rs:110 |
| `slot_station` | net/stations.rs:385 | wasm/crossings.rs:325; wasm/links.rs:957, :1471; wasm/oneway.rs:191, :291, :623; save/tests.rs:2611, :2686 |
| `axis_relay_ops` | wasm/oneway.rs:288 | wasm/links.rs:1227; wasm/rebuild.rs:1256 |
| `shift_slot_stations` | wasm/links.rs:1466 | wasm/links.rs:1228 (its `shifts` read at :1287-1293) |
| `removed_slot_stations` | wasm/oneway.rs:617 | wasm/rebuild.rs:1271 (`shifts` :1277-1283); trackflip_tests.rs:667 |
| `slots_moved` | net.rs:357 | wasm/crossings.rs:330; wasm/links.rs:1483; wasm/oneway.rs:639 |
| `plats_renamed` / `plats_moved` | world/ops.rs:53 / net.rs:674 | crossings.rs:192; draw.rs:195; links.rs:1288; passing.rs:331; rebuild.rs:1278; world/ops.rs:59; tests overtake/tests.rs:89, world/impact_tests.rs:570 (R1 M2 test: use `ones_flipped`, the same `lines_renamed` path) |
| `axis_slots` | wasm/platpic.rs:514; tests.rs:74 | platpic.rs:180, :507; tests/scenes.rs:536, trackflip_tests.rs:622 |
| `unhome` | tests.rs:83 | by slot: save/tests.rs:2446, :2468, plats_tests.rs:146; by axis: addtrack_tests.rs:610, :642, platpic_tests.rs:450 |
| `pinned_at` (A) | wasm/crossings.rs:354 | crossings.rs:339; oneway.rs:597 |
| `way_station_ops` (A) | wasm/oneway.rs:549 | oneway.rs:537; platforms.rs:1170 |
| `platforms_move` (A) | wasm/platpic.rs:501 | platpic.rs:96 |
| `StationClear` (A) | net.rs:1002 | raised crossings.rs:323, oneway.rs:600; read crossings.rs:176, draw.rs:229, copy.rs:93; bundle_ways_tests.rs:258-286 |
| `with_clear` / `clear_station_ops` (A) | wasm/draw.rs:225 / :133 | crossings.rs:133; oneway.rs:510 / draw.rs:233 |
| `homed`'s Slot read (B) | world/remap.rs:505 | remap.rs:512 (`home_ops`) <- world/reroute.rs:113 |
| `home_at` (A) | net/stations.rs:450 | world/remap.rs:134 (`TrackRemap::home`, from `homed` and `home_saved` remap.rs:424); platpic_tests.rs:534, :546 |

## Deletes
```
## Deletes
- A: crossings.rs segment_ops' station loop, pinned_at; oneway.rs way_station_ops; platpic.rs move_platform's by-axis/slot tail, axis_slots
- A: passing.rs passing_parts' no-home branch; Issue::StationClear; draw.rs with_clear, clear_station_ops, clear_on, clear_lines
- B: net.rs PlatformAt::Slot, PlatformsAt::slots_moved, LineData::plats_moved; world/ops.rs plats_renamed
- B: net/stations.rs slot_station and the Slot arms; store.rs station_base_built's by-slot block; validate.rs slots_ok
- B: oneway.rs axis_relay_ops, removed_slot_stations, through_station's slot peers; links.rs Step 2, shift_slot_stations
- B: onetrack.rs station_for_one's by-slot block; platpic.rs add_station_platform's by-slot block; remap.rs homed's Slot read
- B: slot_parity_tests.rs; tests.rs axis_slots and unhome's by_slot
```

## What the player will see
A: a station placed at a joint or track end on blueprint track has its platforms on the blueprint tracks at once: its
picture lets you drag platforms and add a passing place before Construct, and Construct lays the same tracks. The rare move of a station off a joint when added track made
the track counts differ is gone (nothing has asked for it since T-5861). B: nothing. No player text, no changelog
item, no ack (no control added, no rule a player reasons about changes).

## Edit time and derived state
Edit time ok: A removes a sketch and unsketch from every one-way edit (`way_station_ops`) and the move loop from add
track; `home_at` makes one more `anchor_laid` call only where the first is empty. B removes branches only. Save: no
byte changes, no save level (nothing writes a Slot platform since T-6062). Derived state: none new.

## Production files
- A: net/stations.rs#home_at; wasm/crossings.rs#add_track_plan#add_track_plan_on#segment_ops#pinned_at;
  wasm/oneway.rs#oneway_plan#oneway_plan_on#way_station_ops; wasm/platforms.rs#flex_way_ops_for;
  wasm/platpic.rs#move_platform#platforms_move#axis_slots; passing.rs#passing_parts;
  wasm/draw.rs#with_clear#clear_station_ops#clear_on#clear_lines; net.rs#Issue; wasm/copy.rs#named;
  docs/ui-inspectors.md
- B: net.rs#PlatformAt#PlatformsAt#LineData; net/stations.rs#platform_one_way#platform_tracks_of#slot_station#slot_on#platform_on_as;
  net/validate.rs#check_node_with; net/store.rs#station_base_built; save.rs#put_place; wasm/layout.rs#layout_of;
  world/ops.rs#plats_renamed#plan_spread_edits; world/remap.rs#homed; wasm/onetrack.rs#station_for_one;
  wasm/oneway.rs#through_station#axis_relay_ops#removed_slot_stations; wasm/platpic.rs#add_station_platform#edit_platform_edges;
  wasm/links.rs#plan_removal#post_split_removal_ops#shift_slot_stations; wasm/rebuild.rs#plan_edges;
  tests: the sites in the readers table, wasm/slot_parity_tests.rs#*; docs/test-scenes.md, docs/ui-building.md

## Done command, tests, fixtures
- Both: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`;
  `... agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture` (unhomed none, NYC 109 and
  Tallinn 30 running, byte-same round trip, as on master); `agent_cargo.py wasm`, then `node trainworld/checks/load-invariants.mjs`;
  `node trainworld/checks/gates.mjs --change delete` (A: `--change fix`).
- B also: `git grep -n -e "PlatformAt::Slot" -e slot_station -e axis_relay_ops -e shift_slot_stations -e removed_slot_stations -e slots_moved -e plats_renamed -e pinned_at -e axis_slots -e way_station_ops -e StationClear trainworld/sim/src` finds nothing.
- **A's one new test**, `t5862_blueprint_end_station_takes_its_home` (world/remap_tests.rs): scene `straight(2, 3000, &[])`
  (blueprint), a station placed with the station tool at its east track end. Must show: `home_end` is Some right
  after placing, its platforms name the two blueprint tracks; after Construct the same keys and home; the blueprint
  total's station price equals what Construct charged. **Stop rule:** if on master (compare in the same run, before
  step 1) that station is already homed, stop and report: then the fallback is not needed for this shape.
- A: bundle_ways_tests.rs part B (the StationClear move) goes; addtrack_tests.rs:610/:642 and platpic_tests.rs:450
  build by-axis stations on built track to test pins: each goes if pinning is its subject, else places the station as
  the tool does. If more than 3 other tests fail, stop and list them with what each expected.
- B: if more than 10 fixture tests (not slot-subject tests) need a new shape, stop at a compiling point and list them.
- At landing the orchestrator runs the NYC figure diff; expect no line to move (her saves load homed already).

## Estimate and builder
Similar runs, launch to landing: T-6062 75 min (+243/-228), T-5860 70 min (+154/-118), T-5677 77 min (+124/-143),
T-5861 125 min over three runs. A: about -350 production, 1 new test, 4 test edits: **about 55 min (45-75)**.
B: about -450 production, about 35 test sites and one test file: **about 75 min (60-95)**. Builder **Gemini Neon** both
(track rework). Overlap with T-6082 (platforms.rs `place_flexible`, not `flex_way_ops_for`): none by function.

## T-6094
**No, its cause is not in what T-5862 deletes.** Removing a stop runs `wasm/lines.rs#drop_stop` -> `#drop_stops` ->
`refill` -> `runs::autofill` (simple line) or `runs::remove_at` (exact), then `platforms.rs#commit_runs`. No station op is
written, no platform is read by slot, and her save's stations are homed at load (`home_saved`); the station turning code
went in T-6062. Where it is instead, from the code: the loop comes from the line being routed again over the three
stops left (`commit_line_in`, the stop router T-5537's landings replace); the one-way stop and "adding the other
direction drops the first" point at track ways, since an exact click runs `platforms.rs#flex_way_ops_for`, which sets
the station track's way (`set_slot_way_auto`), and automatic ways are voted by count (T-6082 removes those rules).
Which of the two it is I am **unsure** of without running her save. T-6094 stays its own task, re-checked on her save
after T-6082 and T-5684 land (her "come back once more lands").

VERDICT: simplest
edit time ok
derived state: none new
visible: A: blueprint joint and end stations get their platforms at once; the station move off a joint is gone. B: nothing
gaps: A reverses T-6062 note (2)'s premise (blueprint stations stay by axis); split into A (new task) and B (T-5862)
