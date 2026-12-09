Write and ExitPlanMode aren't available in this session, so I couldn't create the plan file. The full plan is below; please save it as `trainworld/notes/T-5978-plan.md`. I didn't run anything or change any files.

# T-5978 plan: joint stations allow mixed track counts on their home piece

Written against master 7917c8c4e. The `.tw-trees/t5861` tree is based on e0aecc83c, 12 commits behind master, with its uncommitted diff on top. Paths are under `trainworld/sim/src/track/` unless they start with `app/`, `docs/` or `notes/`.

## First: one landing on the t5861 tree, or master first?

**Master first is simpler.** The equal-count code itself can't be deleted on master; it goes with or after the switch.

- **The End platform move bug and the six routing failures are master bugs.** Both have been there since L1a (Landing 1a of the T-5481 design), in readers the switch doesn't touch.
  - In all six failing tests, every station is homed before any line exists. On t5861 this happens because `station()` and the station tool run the home step at once.
  - So master reproduces them exactly by homing the same fixtures in the test. T-5861's tree doesn't need to carry the diagnosis.
- **The equal-count code can't go before the switch.**
  - On master it still guards the two older forms, slot stations and by-axis stations.
  - Deleting it there turns T-4877's move into a refusal. For example, a by-axis station on a 2/4 joint fails validate with `Tracks` (validate.rs:308).
  - Replacing the move with "home it in place" would need `TrackRemap::Home`, which is T-5861.
- **One landing on the t5861 tree would be about 180-220 minutes**, over 150. It would hold the B fix, the six-test diagnosis, the T-4877 deletion and about 25 test rewrites.

**Three landings:**
1. **T-5978 (this plan), on master, about 115 min.** The End platform move, the routing readers for home stations, and one function that picks and lays a home. Proven on homed fixtures.
2. **T-5861, rebased onto it, about 100-120 min.** The switch, the station tool's 2-port anchor arm deleted (her rule becomes live for placement), and the tests that pinned the old rule rewritten.
3. **T-5862 grows by about 25 min.** The equal-count branches that are dead once every station is homed (list under "Deletes that ride later landings").

## Simplest model and invariant

**Model:** a station on a joint or track end stores its platforms once, on one home piece (`PlatformAt::On { along: End(i) }`).
- A track of the other piece serves the platform of the home track its stored link leads to (`home_track`, net/stations.rs:388), or none.
- Nothing compares the track counts of the pieces at the station's node.

**Invariant (for this landing):** every reader gives the same answer for a home-piece station as for the slot station on the same tracks. Her rule (R46 below) holds once T-5861 lands.

**Why nothing simpler works:**
- **Keeping equal counts** (re-gating on "2-port node station") is the option she rejected.
- **Slot numbering can't express mixed counts.** A slot means the same index on every piece. That is the only reason the equal-count rule existed.
- **Re-picking the home after edits** (say, always the widest piece) is derive-and-repair.
- **Letting platforms name tracks on any piece at the node** gives one station two owners for its platforms. Every reader and T-5914's hand-over would then need a "which piece" rule.
- **`home_track` is worked out from stored links when read, never repaired.** Storing per-platform "which tracks reach it" would need repairing after every connection edit.

**On the edge:**
- At a count change, `home_mate` (conns.rs:528-561) picks the connected home track running away from the node, else the first. It's derived from stored links, stable unless the ways change, and covered by R23.
- The diagnosis's R41 idea (merge joints where every track carries straight on) is bigger and not needed for her rule.

## What her call removes, rule by rule

- **T-4877 (a station moves off a count change): it goes.** Its parts and the landing each goes in:
  - The station tool's 2-port arm (wasm/stations.rs:913-920) is the only part still live after the switch. It goes in T-5861.
  - `StationClear`, `with_clear`, `clear_station_ops` and the rest serve slot and by-axis stations only. T-5860 already skips home stations (crossings.rs:335, DECISIONS.md:162). They go in T-5862.
- **T-4035 (two tracks running one way into a station refused, validate.rs:308 `!by_slot && piece_shares_a_way`): doesn't depend on equal counts. Keep it until the by-axis form goes.**
  - It belongs to the by-axis form: an axis platform serves "the side a train comes from", so it can't tell two same-way tracks apart. It fires on a plain 2/2 double laid A A too.
  - For home stations, R15 already covers it: each track has its own platform or runs past.
  - After T-5861 it can't fire for a placed station, and it goes with Axis in T-5862.
  - The slot half (`by_slot && !slots_ok`, validate.rs:299-301) is equal counts by definition. It goes with Slot.
- **T-5164 (stub kept under a station): the per-track rule stands on its own. Keep it.**
  - A platform track keeps its platform plus 4 m (links.rs:913-941).
  - Its Step 2 (links.rs:946-992), "drop a slot only if the other piece drops the same axis slot", exists only for equal counts. Its own comment cites validate. It goes (T-5862; dead after T-5861 because it's gated on `slot_station`).
  - So does `through_station`'s peer step (wasm/oneway.rs:222-247): "the same track on the other piece goes too, since the station has as many tracks on both".
- **`node_tracks` reads the home piece only (net/stations.rs:300-306): keep it.**
  - It is the home model's truth, not an equal-count rule. The home is picked as the piece with the most tracks, so this only differs from "max over ports" when the other side is widened later.
  - capacity/tests.rs:385 changes in T-5861 to expect 1.
- **Rails never move (I3) stays.**
  - t4033's "rail moved 200 cm" comes from the test's raw `Op::Edge` with `off: None` (trackpaths_tests.rs:133-135). Before, the by-axis refusal blocked that op; now it is accepted.
  - It isn't a player path. Add a track keeps offsets (`offs_widened`). T-5861 drops that raw step.

## Steps (T-5978, on master)

### A. End platform move (cause B), wasm/platpic.rs `edit_platform_edges`
1. **:276** becomes `let removing = target_key.is_none() && up + down == 0;`. A move never removes a platform.
   - `move_platform` (:164-165) sends an End platform with up = down = 0, which counted as removing and then refused (:285-287).
   - With this change it reaches the existing End trade (:323-331).
   - Setting edges on an End platform still refuses (:303).
   - A Mid (anchor) move with 0/0 edges now moves with no edges instead of refusing. The picture always sends real edges for anchors (t5444 reads them from `key_rows`).

### B. One function picks and lays a home, net/stations.rs
2. **`pub fn home_at(&self, n: u32) -> Option<HomePick>`** beside `home_end` (:404), with `HomePick { piece, end, flip, at }`.
   - It applies to a live station on 1-2 ports, not trackless, whose platforms go by the node's axis (empty `at`).
   - **Home:** the piece ending at `n` with the most tracks, lowest id on a tie.
   - **`at`:** `anchor_laid(piece, End(end), one, false)`, with `one` turned into the piece's compass frame.
   - Port it as is from `.tw-trees/t5861` world/remap.rs `TrackRemap::home`, its `None =>` arm and the `flip` line. They have had the Opus review fixes.
   - T-5861 then calls it from `TrackRemap::home`, so the pick has one owner.
3. **Test helper `pub fn home_stations(w: &mut TrackWorld)`** in tests.rs beside `station` (:43).
   - For each node with `home_at`: `w.apply(Op::Station { at, ..data })`.
   - Assert no Slot station is met (none in these fixtures).

### C. The six routing failures (cause C)
4. **In each of the six tests, call `home_stations` right after the fixture and before any line.** That is the state the t5861 tree runs them in. Don't change the shared fixtures, so the other tests on them stay as they are until T-5861.
   - turn_tests.rs:175 (`teardrop_west`, :41)
   - stop_edit_tests.rs:62 (`y_fixture`, :25)
   - stop_pass_tests.rs:89 (`barbell`, :23)
   - vias_tests.rs:719 (after the station loop)
   - conns_tests.rs:870 (after S, before the line)
   - oneway_tests.rs:399 (on the world from `triangle_ab`, tests.rs:2315)
5. **Trace each one to its first divergence.**
   - Run once homed and once not, printing `line_path`, `path_reversals`, `check_line`'s issue and the reader values below.
   - If the divergence sits in a rule that slot stations also read, build that station by slot (`axis_platform_slots`, equal-count stations only) as a tie-breaker:
     - **slot passes, home fails:** fix the home reader so it reads what the slot reader reads;
     - **slot fails the same way:** the by-track rules now apply where by-axis stations escaped them. Check the new route against R15, R17, R21, R24 and the T-4772 closing rule.
       - If the rows agree with the new route, report it; the test changes in T-5861.
       - If it breaks a row, fix the reader.
   - Stop after 2 runs per test without a trace, and report the shape.

   | Test | Shape after homing | Symptom | Readers to look at first |
   |---|---|---|---|
   | `both_ends_turn` (turn_tests.rs:174) | All doubles; A, B, M, K 2-port with equal counts; K on a balloon loop | turn tiers or loop count | validate.rs:412 (`closes_on_track` for a circle), paths.rs:1188-1206 and :1292-1298 (`close_place`, `closing_hop`), route_search.rs:206-212 |
   | `a_click_never_turns_a_line_round_a_loop` (stop_pass_tests.rs:87) | Same, plus X on the west loop | (loop, one-way) not (0, false), or one-way stops | runs.rs:598 `one_way_by_track` (`served_ways != 3`), perdir.rs:47-55 `way_limited` / `side_stops`, perdir.rs:653-690 `stop_ways`, runs.rs:774 |
   | `one_way_passaround_via...` (vias_tests.rs:696) | A, B, C 2-port doubles; loop [A, B, C, A] | loop flips one-way | as the row above, plus validate.rs:412 |
   | `branch_stops_go_in_route_order` (stop_edit_tests.rs:61) | S0, S1, T, M, B3 on single track (two End platforms on one key); B2 double/single (mixed) | extra reversals at M (node 4) and S1 (node 1) | stops.rs:64-67 (first platform for both ways), paths.rs:1086-1096 (start stand place), platgoal.rs:334-359 `run_places`, :384-403 `platform_misses`, validate.rs:422-424 `check_one_track` / `run_passes` |
   | `t4860_x_junction...` (conns_tests.rs:839) | Single-track termini A, B; stub S with one platform | `set_line_exact` gives `LinePath` | validate.rs:323 then :330-341 `pinned_open` (`station_places`, `exact_plat_exists`), paths.rs:1152-1162 `exact_valid`, :1213-1268 first-stand place |
   | `t5356_relaxing_bundle_track...` (oneway_tests.rs:397) | N0, N1 at double/single joints, homed on the double, then both double tracks made A A | dry run refused (effects `[]`) | conns.rs:528-561 `home_mate` after the way change, stops.rs:64, validate.rs:428-431 `runs_join` / `steps_on` |

   **The home-piece reductions the diagnosis named,** checked so the home arm reads the same tracks as the ports arm:
   - loops.rs:48
   - passing.rs:273
   - platgoal.rs:319 and :423
   - wasm/oneway.rs:184-194
   - capacity.rs:683

   (`place_track`'s way bit is right as long as derive.rs:336-340 aligns the heading. It does, because `set_station` touches the node, stations.rs:955-958.)
6. **Fix rule.** A fix reads through `home_of` / `home_track` (one owner). It never adds a home-only branch that copies a slot branch. If a fix would grow an if/else chain by one more case, unify the rule instead.

### D. End platform move proof
7. **platpic_tests.rs:496-507**, three shapes in t5444's list: "home at a joint", "home at the end of double track", "home, double into single". Build them as `node_station(east, 0, vec![])` followed by `home_stations(&mut a.w)`.
8. **t5431_move_slot (:354):** run its body a second time with `PlatformAt::On { piece, key, along: End(i) }` in place of `Slot(0)` and `Slot(3)` (keys equal slots in this fixture). Expect the same results.

### E. Docs
9. **DECISIONS.md:** add "2026-12-09 (Anita, T-5978): a station on a joint may have different track counts on each side. It keeps its platforms on its home piece and never moves or refuses for a count change. The equal-count rules go once every station is homed (T-5861, T-5862). notes/T-5978-plan.md". Mark :173 (11-30, T-4877) as superseded 12-09.
10. **docs/track-rules.md:**
    - No row states equal counts. I grepped `count|equal`: only R8, R23 and R36 match, for other reasons.
    - Add after R45: `| R46 | A station on a joint keeps its platforms on its home piece, whatever track counts the pieces there have. | rule | `net/stations.rs` `home_of`, `home_track`; `net/validate.rs` `check_node_with` | (target: T-5861) |`. Target cells are exempt from the link check (checks/track-rules.mjs:51).
11. **docs/track-and-service.md:** nothing in this landing. Placed stations behave as before until T-5861.

## Readers, from grep, with owners

- **`edit_platform_edges` / `removing`** (wasm/platpic.rs:261, :276):
  - called from platpic.rs:146 (`set_platform_edges`) and :165 (`move_platform`).
  - `move_platform` callers: app/src/workers/clockEdits.ts:272; exact_tests.rs:952; platpic_tests.rs:273, :280, :284-285, :298-299, :377-381, :402-403, :414, :418, :443, :519, :547, :926.
- **`home_at`** (new; owner net/stations.rs):
  - reads `anchor_laid` (:529), `node_ports`, `edge_recs`, `one_for_travel`;
  - callers: tests.rs `home_stations`, and later `TrackRemap::home` in T-5861.
- **The by-track rules homing switches on** (owner, the file named). This is where cause C lives:
  - validate.rs:323, :330-341, :412, :422-424
  - paths.rs:653-658, :840, :953, :1086-1096, :1156-1162, :1193-1200, :1219-1267, :1284-1297
  - platgoal.rs:76, :202-241, :282-315, :334-359, :365-378, :384-403, :407-414, :419-435, :439-450
  - perdir.rs:47-55, :98, :233, :595-619, :653-690, :745-767, :802-827
  - runs.rs:208, :377, :465, :497, :569, :598, :702, :774, :873-874
  - stops.rs:64-67, :116; service/build.rs:133, :155; route_search.rs:206-212, :668
- **Home-piece reductions:**
  - loops.rs:48; passing.rs:273; platgoal.rs:319, :423; wasm/oneway.rs:184-194; capacity.rs:683
  - net/stations.rs:301 (`node_tracks`); conns.rs:528 (`home_mate`)
- **The later deletes** (for T-5861 and T-5862):
  - `StationClear`: net.rs:1007, copy.rs:93, crossings.rs:176 and :323, draw.rs:229, oneway.rs:600
  - `with_clear`: crossings.rs:133, oneway.rs:510
  - `fresh_nodes`: crossings.rs:34 and :54, oneway.rs:492, draw.rs:268
  - `clear_station_ops`: draw.rs:233
  - `pinned_at`: crossings.rs:339, oneway.rs:597
  - `anchor_clear_of`: wasm/stations.rs:687, :722
  - `slot_station`: crossings.rs:325; links.rs:957, :1471; oneway.rs:191, :291, :623

## Deletes
```
## Deletes
- wasm/platpic.rs:276: "both edges 0 means removing" when a target track is given (a move never removes)
```

## Deletes that ride later landings (her 12-09 call)
```
T-5861 (live once the home step exists):
- wasm/stations.rs:913-920, anchor_clear_of's 2-port arm, and the first bullet of its doc at :893-895
- trackflip_tests.rs:436-527: the three t4877 tests become one t5861 test (placed, Add a track and a way change at a 1/2 joint: J stays on the joint, homed on the double, its line still stops and runs, undo gives the saved bytes back)
- anchor_tests.rs:493 t4870: the far piece keeps 4 tracks, the near one 3
- trackplat_tests.rs:107: placement on three tracks is accepted
- trackpaths_tests.rs:133-135: the raw-op refusal step goes
- capacity/tests.rs:385: node_tracks(b) == 1
- docs/track-and-service.md:352-357 and :527-529 (the T-4877 sentences)
T-5862 (dead once every station is homed):
- net.rs:1004-1007 Issue::StationClear; copy.rs:93's arm
- wasm/draw.rs:127-273: clear_station_ops, clear_on, clear_lines, with_clear, fresh_nodes; their uses at crossings.rs:34-38, :54-56, :133-135, :176 and oneway.rs:489-513
- crossings.rs:191-192 and :306-370 (segment_ops' station block, pinned_at)
- oneway.rs:542-609 way_station_ops; its doc at :72
- links.rs:946-992 (Step 2)
- oneway.rs:207-247's node peer branch (the anchor branch stays)
- validate.rs:299-301 slots_ok and :308's slot clause
- docs/track-and-service.md:771-772 ("matching cross-node track count") and :1091-1093's "both pieces then the same count"
```

## What the player will see

Nothing from this landing: on master no station in play sits on a home piece, so B and C only show up in tests. Once T-5861 lands on top:
- Dragging a platform to another track at a station on a track end or joint works. Without the End move fix it would do nothing.
- Lines through those stations route as they do today.
- A station clicked onto a joint where the track count changes stays on the joint, on the side with more tracks, instead of jumping half a platform onto the wider piece.
- Adding a track or changing a way beside such a station leaves it where it is.
- Deleting a track beside it removes only that track.
- A station whose home is the narrower side doesn't gain platforms when the other side is widened later. The player places it again to get platforms there.

There is no new player text, and no changelog item for this landing. No ack is needed: the rule change is her own call.

## Edit time

- **Edit time ok.**
- The End platform move fix does the same work as before.
- `home_at` costs ports times tracks per call. On master only tests call it; T-5861 calls it once per station that needs a home.
- Any routing fix must stay a per-station read (ports times tracks), with no scan over every station or line inside a routing loop.
- No cache is skipped, and nothing is added per save or preview.

## Derived state

**None new.** The home is picked once (stored by T-5861), and `home_track` stays worked out from stored links when read.

## Production files

- **Code:**
  - wasm/platpic.rs, net/stations.rs;
  - whichever files from the cause C reader list the fixes land in. Likely among platgoal.rs, perdir.rs, runs.rs, stops.rs, net/validate.rs and net/paths.rs.
- **Tests:** tests.rs, turn_tests.rs, stop_edit_tests.rs, stop_pass_tests.rs, vias_tests.rs, conns_tests.rs, oneway_tests.rs, platpic_tests.rs.
- **Docs:** DECISIONS.md, docs/track-rules.md.
- **Overlap with open trees:**
  - t5685 changes runs.rs, route_search.rs, platforms.rs and stop_edit_tests.rs.
  - t5900 changes net/stations.rs and stop_pass_tests.rs.
  - Launch after both land, or expect a rebase.
  - t5861 rebases onto this landing.

## Done command, tests, fixtures, budget

**Commands:**
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes can move).
- `node trainworld/checks/gates.mjs --change fix`.
- No app or WASM change, so no typecheck and no boot-smoke.

**Proof:**
- The six cause C tests pass with homed stations.
- t5444 passes with its three home shapes, and t5431_move_slot with its End case.
- The rest of the suite is unchanged.

**Fixtures:**
- `node_station` (platpic_tests.rs:465), `teardrop_west`, `y_fixture`, `barbell`, `triangle_ab`;
- the inline fixtures in vias_tests.rs:697-719 and conns_tests.rs:841-870;
- `crate::track::tests::station` (tests.rs:43) for the helper.

**Budget:** the "Trip figures, sim" row.
- **NYC figure diff:** skip it if the fixes change home-only branches; run it if a fix touches a rule slot stations also read.
- **If a test shape doesn't reproduce in 2 runs:** stop and report the shape.

## Estimate and builder

- **Similar finished landings (launches.jsonl to landings.jsonl):**
  - T-5860: 71 min (+154/-118), the reader work this continues;
  - T-5914: 81 min (+289/-79);
  - T-5655: 134 min, the closest in semantic care.
- **This landing: about 115 min (100-130).** The End platform move fix about 15, `home_at` and the helper about 15, the six traces and fixes 50-70, tests and docs about 15.
- **Builder: Gemini Neon** (track work, her 12-08).
- T-5861 after rebasing: about 100-120 min. T-5862 grows by about 25 min (Sonnet).

## For the orchestrator (nothing here is for Anita)

**T-5861's Context gains:**
- rebases onto T-5978;
- `TrackRemap::home`'s by-axis arm calls `Network::home_at`;
- drop `home_stations` and its six calls;
- delete the 2-port arm of `anchor_clear_of`;
- the test rewrites listed under "Deletes that ride later landings";
- docs/track-and-service.md:352-357 and :527-529.

**T-5862's Context gains:** the T-5862 list above.

**On the edge:**
- **`home_mate`'s tie-break at a count change.** It is worked out from stored links when read, never repaired.
- **A narrow home after the other side widens.** A station homed on the narrower side keeps its platforms there when the other side is widened later. Re-placing it re-homes it. If players hit this, a "move the home" action is the follow-up, not a re-pick on every edit.

VERDICT: PASS (landing order: master first; the switch's tree second)
edit time ok
derived state: none
visible: nothing from this landing; after T-5861, platform drags at joint and end stations work and a station on a count change stays on the joint
gaps: the six routing failures are traced to readers in the table, not yet to single lines; the builder's step 5 settles each, within 2 runs
VERDICT: simplest (PASS)
