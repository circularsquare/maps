# T-6625 plan: an old save's load moves no rail (T-6628 folded in)

**Call made mid-build, 12-16 17:12 (orchestrator, to t6625):** Orchestrator: t6553 also edits app/src/i18n/context.json and messages/en.json (it adds two waypoint-row strings; you delete the StationCurve ones). t6553 lands first. Keep your deletions as they are; if you report after it lands, run node trainworld/checks/agent-tree.mjs rebase t6625 and on a conflict keep both sides (its added entries and your removals), then agent-tree.mjs continue t6625. Never git add.

**Call made mid-build, 12-16 17:25 (orchestrator, to t6625):** Orchestrator, mid-build call after review (artifacts/trainworld/review/T-6625-code-review.md) and Neon diagnosis (r-6f523e92): the 1.0185 mm failure is chord-sagitta error, not a moved rail (exact distance on the real curve peaks at 0.125 mm on piece 593). Test fix only, plan step 6 changed: in assert_load_rails, when a piece's points differ, measure each before point against the after piece's actual curve (for each candidate after piece: project the point onto it, take track_pos_at at that position for the same key, ground distance), not dist_to against the 5 m snapshot_rails polyline. Candidates: the same piece plus every piece the split made with that key on the repaired stage. Keep MEET_M at 1 mm. Then run the full Rust suite (agent_cargo.py test --full), the held-save check (node trainworld/checks/held-saves.mjs, since this changes the load path), the source gates, and report. A failing test: CLAUDE.md 'A failing test' (ask before changing an expected result, loosening or skipping a check, or changing a rule; fix everything else). t6553 lands before you; if it has landed when you finish, rebase with agent-tree.mjs rebase t6625 and agent-tree.mjs continue t6625 on a conflict, never git add.

**Call made mid-build, 12-16 17:27 (orchestrator, answering t6625's question 1):** Orchestrator: leave them untouched and name them in your report (string key and what the check says); I file the fix separately. Carry on with the Rust and held-save checks. Question: "T-6625 i18n.mjs --no-scan failed on unrelated auto-track context notes and trackPicture.makeAuto missing {key} in all translations. My diff deletes only issues.stationCurve. Should I report the existing faults and leave them untouched (recommended to avoid editing unrelated translations) or fix them here? Continuing the requested Rust and held-save checks."

Read-only plan, 12-16, on master cbb32e760 (after T-6518, T-6576, T-6580, T-6611, T-6668; before T-6603 and T-6617).
Paths under `trainworld/sim/src/track/` unless they start with `trainworld/` or `app/`. Nothing here was run.
**One landing, Astra, about 50 min. T-6628 is folded in: same invariant, same test, closes with this landing.**

## Model and invariant
**A load writes no rail position. After the whole load (`TrackApi::load`), every rail the load stored
(`TrackWorld::loaded`: the decoded save plus its level's one-time stored-ends and linked-ends records) lies within
1 mm of where it was. A load repair (`drop_cross_pairs`, `settle_old_joins`, `mend_old_cycles`, `relay_load_lines`)
changes joins and routes and may add pieces (a crossover splits its host without moving it), never an offset, a ramp
or a push.** Owners: a rail's place is its `TrackRec` offset, its `TrackEase` list and its station's `Station::spread`;
a join is `node_conns`. Her 12-15 yes (a-2026-12-15-13): station track and kinks load exactly as saved.

**What master already does.** T-6518 deleted the load's push conversion (`ends_push_free`, `WithPushes`), T-6576 the
carry (`carried_pushes`, `carry_spread_ops`, `opened_spreads`, `ramped_ends`); `t6518_held_saves_keep_station_pushes`
asserts every ramp and push equal after the full load for levels 73-86. T-6628's 7.9 m was a *derived* linked end:
in T-6518's run (12-15) `Rail` drew a single's linked end from the joins live, so `drop_cross_pairs` dropping a cross
pair left piece 531 one wide target ([None, None] to [Some(-2.0), None], notes/T-6518.md). T-6580 (12-16, after
T-6628 was filed) stores linked ends once in `resettle` (`store_linked_ends`, inside `TrackWorld::loaded`, before
`drop_cross_pairs`) and no rail reads joins any more (`Rail::ends` is set only by `moved_to`, a lead in polylines).
A single's own offset is its record's (compile.rs `Track.off`), never a join. So, read from the code, 531 no longer
moves; nothing proves it, because the test's "repaired" stage only prints.

**So the landing is:** delete what is left of the conversion (dead since T-6576: `even_hold`, `held_push`,
`Issue::StationCurve` and its strings; test-only since T-6576: `EndFrame::Laid`), and make the "repaired" stage an
assertion over every held save the repair runs on with stored rails (levels 48-93).

**Why nothing simpler works.** Closing T-6628 with no test leaves 531 unproved and the next load repair that eases an
end unguarded; a second test would copy t6518's save loop and baseline. Keeping `EndFrame` keeps a frame no game path
reads, so "every end meets" tests check a rule the game does not hold (R4: stored profile, pushes included).

**Track rules (goal T8).** Rows added 0, removed 0, changed 1: R3's test column adds `wasm/mend_tests.rs`
`t6518_held_saves_keep_station_pushes` (a load is not an edit, so R3 says no rail moves); its wording is unchanged.
Row count unchanged; words +3 (test column only). E29 already went with T-6576.

## Changes
1. **First run, before any edit (the master compare):** the ignored t6518 test as on master, `--nocapture`. Read the
   `repaired piece ... moved` lines. Expected: none for Helsinki day 105/106 piece 531; only crossover hosts whose id
   now covers a shorter span (614 on day 105, 343 and 614 on day 106). **Stop rule:** if any piece other than a split
   host moves more than 1 mm, stop and report save, piece, key, metres, eases before and after, end nodes before and
   after. A rail moving with equal eases and pushes is another fault, outside this plan.
2. **ends.rs:** `EndFrame` goes. `end_off` reads the drawn rail only (`track_rail(t).stored_at`); `end_target` and
   `end_eases` lose the frame argument. **world/reroute.rs `end_ops`** loses it; its callers drop it:
   `apply_rerouted_inner`, world/history.rs `sketch_ended`, world/ops.rs `apply_spread_updates`, wasm/mend.rs
   `mend_one`, world/load.rs `store_missing_ends` (Drawn already, so no behaviour change anywhere in production).
3. **net/spread/parting.rs:** `even_hold` (no caller) and `held_push` (its only caller) go. `even_push`, `is_held`,
   `leaves_bundle` stay (readers below).
4. **net.rs `Issue::StationCurve`** (never raised since T-6576) goes with its arms in wasm/copy.rs `named` and
   wasm/rebuild.rs `culprits`; app/src/game/issues.ts `StationCurve`; `issues.stationCurve` in i18n/context.json,
   16 messages files, 15 sources files (32 lines). `issues.stationCurveTight` stays.
5. **Tests reading `EndFrame::Laid`** drop the argument (now the drawn frame): save/tests.rs
   `t5474_pre_ends_save_stores_ends_once_on_load`; offset_tests.rs `t6233_single_between_tracks_runs_straight`,
   `t5578_cut_and_laid_parts_meet_at_every_end`, `t5596_lengthened_loop_meets_at_its_new_ends_and_runs_on_unbroken`,
   `t5724_laid_ends_meet_after_passing_tracks_and_a_lengthened_loop`, `t5578_loop`; spread_tests.rs
   `t5880_station_past_extension_keeps_rails_joined` (two), `t6115_tracks_carry_on_one_to_one_from_a_station_curve`;
   `t5127_extending_past_dead_end_island_station_keeps_station_s` (already Drawn). **Stop rule:** any of these that
   then fails (a pushed end that met only in the laid frame) is an expected-result change: ask with question.py,
   with the test, the end and both frames' offsets.
6. **wasm/mend_tests.rs `t6518_held_saves_keep_station_pushes`** (name kept: R8 names it):
   - Runs every held save with `OLD_NODE_STATIONS < level < STORED_JOINS_LEVEL` (48-93; was 73-86). Helsinki day 75
     keeps its ramp check and then goes on to the rail check instead of `continue`.
   - Levels 73-93: saved pushes, `stored_spread` and eases equality as today (87-93 is new; stop rule: a failure there
     is reported, never loosened).
   - Levels 73-93: stored stage vs decoded save within 1 mm, as today.
   - **New, every level in range:** the repaired stage (`load_real_bytes`) vs the stored stage (`load_fill`): for each
     stored rail sampled every 5 m (`snapshot_rails`), if its piece has the same end nodes and length after the load,
     each point is within 1 mm of the same piece and key; otherwise (a split host) each point is within 1 mm
     (`dist_to`) of a rail with that key on that piece or on a piece not live in the stored network. Assert; print
     only on failure.
7. **docs/track-rules.md R3**: test column, as above. No other doc names these symbols (`even_hold`, `EndFrame`,
   `StationCurve` grep clean in docs/ and wiki/).

## Readers (grep of master cbb32e760)
```
EndFrame          ends.rs:30 (owner) 144 148 149 220 301 344  world/reroute.rs:2 119 404 415  world/history.rs:462 468
                  world/ops.rs:337  world/load.rs:198 221  wasm/mend.rs:255  save/tests.rs:1977
                  offset_tests.rs:640 680 2354 2410 2443 2492  spread_tests.rs:1812 1892 1938 3981
end_eases         ends.rs:301 (owner)  world/reroute.rs:415  world/load.rs:221  (+ the tests above)
end_ops           world/reroute.rs:404 (owner) 119  world/history.rs:468  world/ops.rs:337  wasm/mend.rs:255
even_hold         net/spread/parting.rs:180 (owner), no caller
held_push         net/spread/parting.rs:171 (owner) 190
even_push (stays) parting.rs:119 (owner) 186 237      is_held (stays) parting.rs:159 (owner)  net/spread/way.rs:168 172
leaves_bundle (stays) parting.rs:166 (owner) 192  way.rs:305
Issue::StationCurve  net.rs:1044 (owner), no constructor  wasm/copy.rs:93  wasm/rebuild.rs:915
                  app/src/game/issues.ts:41  i18n/context.json:1232  messages/en.json:1237 (+15)  sources/*.json (15)
t6518_held_saves_keep_station_pushes  wasm/mend_tests.rs:869 (owner)  docs/track-rules.md:77 (R8)
load_fill mend_tests.rs:169   load_real_bytes :952   save_net :748   snapshot_rails offset_tests.rs:1197   dist_to tests/util.rs:192
store_linked_ends drawn.rs:301 (owner)  world/load.rs:159  wasm/copy.rs:163-164 (paste, before its drop at :167)
drop_cross_pairs  net/conns.rs:780 (owner)  wasm/saves.rs:215  wasm/copy.rs:167
settle_old_joins  net/conns.rs:798 (owner)  wasm/saves.rs:258  wasm/copy.rs:168
Rail::moved_to    drawn.rs:108 (owner; the only writer of Rail::ends)
```
Owners after: unchanged. A rail's place: `TrackRec` offset, `TrackEase` list, `Station::spread`. Joins: `node_conns`.

## Deletes
- `EndFrame` (8 lines), its match in `end_off`, the frame argument at 3 definitions, 6 production calls, 9 test
  calls, 2 imports; `even_hold` (20), `held_push` (6), `Issue::StationCurve` (2), 2 arms, issues.ts entry, 32 i18n
  lines. About 45 Rust and 33 app lines out, about 25 test lines in.

## What the player will see
Nothing. No load behaviour changes; the landing proves what T-6580 made true. Every held save from level 48 to 93
loads with every stored rail where it was (Helsinki day 105 and 106: piece 531 where the save drew it). The refusal
"Track can't join both tracks where a station is curving them apart." has not appeared since T-6576; its text goes
(old -> removed). No changelog item (no player-visible change).

## Not asked for
- Should the rail check also cover the 6 held saves at level 47 or below (Korea 1737, game days 212 and 324, New
  York day 1, Polska, World Sandbox), whose load merges old stations into anchors and renumbers pieces?

## Edit time and derived state
Edit time: unchanged (one match arm fewer in `end_off`). Derived state: none new, none repaired.

## Production files
```
trainworld/sim/src/track/ends.rs#EndFrame#end_off#end_target#end_eases
trainworld/sim/src/track/world/reroute.rs#end_ops#apply_rerouted_inner
trainworld/sim/src/track/world/history.rs#sketch_ended
trainworld/sim/src/track/world/ops.rs#apply_spread_updates
trainworld/sim/src/track/world/load.rs#store_missing_ends
trainworld/sim/src/track/wasm/mend.rs#mend_one
trainworld/sim/src/track/net/spread/parting.rs#even_hold#held_push
trainworld/sim/src/track/net.rs#Issue
trainworld/sim/src/track/wasm/copy.rs#named
trainworld/sim/src/track/wasm/rebuild.rs#culprits
trainworld/sim/src/track/wasm/mend_tests.rs#t6518_held_saves_keep_station_pushes
trainworld/sim/src/track/save/tests.rs#t5474_pre_ends_save_stores_ends_once_on_load
trainworld/sim/src/track/wasm/offset_tests.rs#t6233_single_between_tracks_runs_straight#t5578_cut_and_laid_parts_meet_at_every_end#t5596_lengthened_loop_meets_at_its_new_ends_and_runs_on_unbroken#t5724_laid_ends_meet_after_passing_tracks_and_a_lengthened_loop#t5578_loop
trainworld/sim/src/track/wasm/spread_tests.rs#t5127_extending_past_dead_end_island_station_keeps_station_s#t5880_station_past_extension_keeps_rails_joined#t6115_tracks_carry_on_one_to_one_from_a_station_curve
trainworld/app/src/game/issues.ts
trainworld/app/src/i18n/context.json
trainworld/app/src/i18n/messages/*.json
trainworld/app/src/i18n/sources/*.json
trainworld/docs/track-rules.md
```

## Done command and tests
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6518_held_saves_keep_station_pushes -- --ignored --nocapture
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
npm run check --prefix trainworld/app
node trainworld/checks/i18n.mjs --no-scan
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/held-saves.mjs
node trainworld/checks/gates.mjs --change delete
```
- The first line runs before any edit (step 1) and last. It reads the held-saves folder by fixed path, as T-6580 ran
  it 12-16; no `--save`. It must reach Helsinki days 50, 75, 77, 95, 97, 99, 105, 106, Delhi 244, boblovespi New York
  489 (three copies) and any other held save at levels 48-93. If the runner refuses the folder, stop and say so; the
  orchestrator copies Helsinki days 105 and 106 (the T-6628 pair) to artifacts/trainworld/scratch/<worker>/fetched/.
- Old saves test only conversion (her 12-14): this test is that (same rails, same pushes), no edit on an old save.
  held-saves.mjs runs because the load path is touched; expected 0 route changes. Budget "Trip figures, sim", no
  figure diff, no benchmarks.

## Order and estimate
- **T-6603 lands first** (it rewrites `resettle` and adds a test in mend_tests.rs; this plan edits a call in
  `store_missing_ends` and `mend_one`: a rebase). Its `settle_net` keeps the links step inside `loaded`, so step 1's
  claim still holds; rerun step 1 after rebasing. T-6617 (reroute.rs `rekey_ops`, compile.rs) in either order.
- TASKS fields: T-6625's Context lists deletes T-6518 and T-6576 already made; the orchestrator rewrites it to this
  plan's list, and closes T-6628 at the same landing (`done` both).
- **About 50 min**: step 1 run 8, deletes 12, i18n 4, test 12, runs and held saves 15. Nearest: T-6668 (load repair
  deleted, Astra) 16 min worker; T-6580 (load path and held-save test, Astra) 31 min; T-6604 (old-save conversion,
  Astra) 82 min. Least sure of: step 1 (read from code, not run); if 531 still moves, this becomes a diagnosis task.

VERDICT: simplest
