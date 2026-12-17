# T-6827 plan: drop D5, stop clicks never change a track's direction

**Call made mid-build, 12-17 11:54 (orchestrator, to t6827):** Review findings: artifacts/trainworld/claude/t6827-review.md (Opus, FIX - 2). Mid-build call on its PLAN CHANGE, settled by orchestrator 11: accepted, since it is what the plan's own 'What the player will see' promises. A side's circles are the platforms whose track runs that way (side_places); only on the side this line ends by at that station do they also include stub-turn platforms (reachable_places). open_end owns it and passes whether the line ends there into exact_places_for_side; exact_plat_exists and pinned_open keep reachable_places; no change to stub-turn code. Fix the docs lines the review names. Finding 2: drop auto_off from t6827_stop_clicks_never_change_ways and compare only pieces that existed before each click. Leave t6080's edited expectations as the review says they pass. Then run agent_cargo.py check and the full suite (agent_cargo.py test --full) and report. On failing tests: fix your own code and carry on; ask before changing an expected result, loosening a check, or changing a rule.

**Call made mid-build, 12-17 12:13 (orchestrator, to t6827):** Heads-up: tree t6822 and tree t6827 both change sim/src/track/wasm/rebuild_tests.rs (t5009_wider_track_to_double_and_single). Keep going; whichever lands second rebases (agent-tree.mjs rebase) and keeps both edits, with the test's expected results unchanged unless you report why.

Written 12-17 against master 66f90db8c. Read-only; nothing was built or run. Paths are under `trainworld/sim/src/track/`
unless they start with `app/`, `docs/` or `notes/`. Source: her 12-17 "D5: yeah lets drop this i think its confusing
ing ameplay too"; diagnosis artifacts/trainworld/review/berlin-stops-2026-12-17.md section 3.

## Simplest model and invariant
- **Invariant:** a track's direction is stored once, in `TrackRec::way` (and `set`), and only a track edit changes it.
  A platform circle for a side is offered exactly where trains arriving from that side can stand on the tracks as they
  run (`Network::reachable_places`), which is the same test `pinned_open` (net/validate.rs) keeps a pinned stop by.
- So a stop click can never need a way change, and nothing has to clear an opening later: `TrackRec::opened`, the
  corridor walk and `close_ops`' clear-and-reopen batches all go. A player who wants the other way flips the track (R12).
- **Why `reachable_places` and not plain `side_places`:** it is `side_places` plus the platforms a far stub turn reaches
  running against the way into an end station (R27, R73). Those already exist without any way change, and they are what
  keeps R93's A at a double-track end with scissors (`t6543_exact_end_uses_all_turning_room`). It is an existing
  function, so it costs no new code, and it makes the circles and `pinned_open` agree, one rule instead of two.
- **Nothing simpler:** keeping D5 with a hover (the diagnosis's fallback) keeps a derived state that must be repaired
  after every edit. Not asked for, and she dropped it.
- **Rows:** removes 1 (D5); R55 loses its D5 clause. Adds 0. Goal Track 8 gets one row truer.
- **Goals:** none less true. Nothing new is refused: a circle that isn't offered can't be refused. Track 6 holds:
  old picks keep working (see Saves).

## Saves
- **Load (decode.rs `read_body`):** a level 15-16 save may hold opening bits. Each valid one becomes that track's way,
  set by the player: laid way OR'd with the opening, through `Tracks::set_slot_way`, then `repair`. A held track is
  skipped: it runs both ways until Construct anyway. Bits on a single or set track still count as unknown, as now.
- **What an old save looks like:** her Berlin save (`trainsworld-berlin-day-48 (1).save`) loads with both outer quad
  tracks from Golssener Strasse to Paul-Lincke-Ufer, and the north track at Friesenstrasse, as two-way tracks she set.
  Direction view shows them two-way. Line 11 runs as it did. To get right-hand running back she flips those tracks
  (Direction view, out to the junctions) and re-picks the stops on the matching platforms.
- **Why not drop the bits:** then those tracks load one-way, Line 11's pinned stops fail `pinned_open`, and the line
  loads broken. That would also fail held-saves' "lines come out the same". The conversion is about 6 lines.
- **Write (encode.rs `body_at`):** writes no opening bits. `OPEN_BIT` and `OPEN_BODY_LEVEL` stay, read-only, for the
  decode above. `BODY_LEVEL` is unchanged: a new save just never sets those bits.
- **Partners shift on converted pieces:** D5's compile paired an opened track with itself, while its double partner
  still pointed at it. After `repair`, the other track has no partner. If `held-saves.mjs` shows a route change, it is
  on a piece that held an opening: pin it with that reason, never re-pin the baseline.

## Fixes from the plan check (notes/T-6827-check.md, Neon, PASS WITH FIXES)
- docs/track-and-service.md has a second D5 passage under the platform-buttons bullet (about line 1749: the flexible
  buttons, `corridor_trace`, `TrackRec::opened`, `close_ops`); rewrite it with the one near line 368.
- save/decode.rs: run the opening-bit conversion only after `planned`/`held` are set on every slot and the `holds`
  cleanup has finished (`set_slot_way` clears `held`, and `holds` reads sibling slots); `repair` then runs before
  `valid()` as today.

## Changes
- **tracks.rs:** delete `TrackRec::opened`. `run_ways` keeps only `holds`. Drop the `opened` lines in `repair`,
  `own_ways`, `set_slot_way`, `mirror_ways`, `reversed`, `keep_one` and `valid`, and the field in `Tracks::new` and
  `Tracks::single`.
- **compile.rs:** `slot_way` drops `| r.opened`. `compile_piece` drops `|| r.opened != 0` from the partner rule.
  `slot_ways`' doc loses "with exact-stop openings".
- **net/stations.rs `anchor_laid_on`:** `ways[s]`, without the opening.
- **net/corridor.rs:** delete `corridor_trace` (its only callers are D5's) and `used_openings`. `alike_across`'s
  per-track tuple drops `opened`.
- **world/reroute.rs:** delete `close_ops` and its call and comment in the forward-edit pass.
- **wasm/platforms.rs:**
  - Delete `place_flexible` and `flex_way_ops_for`.
  - `exact_places_for_side` becomes `station_places(s)` filtered by `reachable_places(s, side)`. It keeps slot order,
    since `first_place` in `plat_pin` and `lights` reads the first one. `open_end` itself is unchanged.
  - `platform_sides_for` keeps its exact branch, because exact stops on multi-track stations store sides 0 and 1. Its
    doc changes: a side with no reachable platform shows no circle (`station_platforms` already skips an empty list).
  - `plan_click` returns `(Runs, EditKind)`; `platform_stop` passes no pre-ops to `commit_runs`. Delete `with_pre_ops`.
    `pick_best_runs` loses its `pre_ops` parameter; update its caller in wasm/lines.rs.
  - `add_exact_stop_after` drops `way_ops` and passes none to `commit_order`. A platform that can't be reached is
    refused by the commit, as any unroutable stop is today.
  - `commit_runs`, `commit_line`, `commit_order`, `run_line_turnbacks_*` and `CrossoverOffer.pre_ops` keep their
    pre-ops: turns.rs's crossover drop still sends some.
- **Struct literals** with `opened: 0`: addtrack.rs, loops.rs (three), save.rs, overtake/tests.rs (three),
  wasm/anchor_tests.rs, wasm/rebuild_tests.rs, wasm/trackpaths_tests.rs.
- **save.rs:** the level 15 doc says level 15-16 saves may hold openings, which a load makes the track's set way.
- **App:** no change. The circles come from `line_platforms` (`station_platforms`). No app code reads openings
  (searched `app/src`).

## Readers, from a search
- `TrackRec::opened` (owner tracks.rs): tracks.rs:130, :224, :241, :259, :268, :322, :341, :368, :374, :544, :643,
  :665, :709; compile.rs:314, :563; net/stations.rs:595; net/corridor.rs:371; world/reroute.rs:601-703;
  wasm/platforms.rs:1429; save/decode.rs:547; save/encode.rs:334; addtrack.rs:88; loops.rs:333, :449, :450; save.rs:662;
  tests: exact_tests.rs:850-1063, overtake/tests.rs:506, :533, :613, anchor_tests.rs:243, rebuild_tests.rs:888,
  trackpaths_tests.rs:36.
- `Tracks::run_ways` (owner tracks.rs): compile.rs:292 (`slot_ways`), passing.rs:17, tracks.rs:314 (`shares_a_way`).
- `corridor_trace` (owner net/corridor.rs): wasm/platforms.rs:86, :411; world/reroute.rs:614. All deleted.
- `used_openings`: world/reroute.rs:627 only. `close_ops`: world/reroute.rs:230 only.
- `place_flexible`: platforms.rs:93, :1404. `flex_way_ops_for`: platforms.rs:477, :1197.
- `exact_places_for_side` (owner platforms.rs): platforms.rs:158 (`open_end`).
- `with_pre_ops`: platforms.rs:1254, :1363, :1394. `pick_best_runs`: platforms.rs:1260, :1263, :1277; wasm/lines.rs:514.
- `reachable_places` (owner platgoal.rs, unchanged): platgoal.rs:226 (`exact_plat_exists`, read by validate.rs:481
  `pinned_open`), wasm/onetrack.rs:209, :242.
- `OPEN_BIT`, `OPEN_BODY_LEVEL` (owner save.rs): decode.rs:14, :497, :498; encode.rs:13, :334, :349; exact_tests.rs:1029, :1057.

## Deletes
- `TrackRec::opened` and every line that sets, flips, clears or ORs it.
- `Network::corridor_trace`, `Network::used_openings`, `TrackWorld::close_ops` (about 200 lines).
- `place_flexible`, `flex_way_ops_for`, `with_pre_ops`, `plan_click`'s pre-ops, `add_exact_stop_after`'s `way_ops`.
- Tests: `t6119_exact_stop_opens_without_setting`, `t6119_corrected_stop_closes_it`, `t6119_rider_keeps_it_open`,
  `t6119_cut_corridor_closes_the_unused_side`, `t6119_opened_track_saves_and_loads` (wasm/exact_tests.rs).
- docs/track-rules.md: the D5 row, and from R55 the clause "and an exact stop opens an automatic 2+ track while used
  (D5)", with `TrackRec::opened`, `world/reroute.rs` `close_ops` and the two t6119 tests in its columns.
- About 550 lines out, 30 in.

## What the player will see
On an exact line, a platform circle shows only for the ways its track runs, plus a platform at a line end that trains
can turn into at the end's crossover. On a quad laid for right-hand running, each track has one circle, not two. A
two-way track still has both. Clicking a stop never changes a track's direction. To stop going the other way, the
player reverses the track or makes it two-way in Direction view. The same applies to Pick platforms at a line end with
room to turn, which D5's code also reached. Old saves whose tracks were opened by stop clicks load with those tracks
two-way, set by the player, and their lines run as before.
- **Player text:** none added or changed. `stopMarkers.oppositeUsed` ("Used in the opposite direction") stays: it
  still means something on two-way track.
- **Changelog:** one item, area lines: "stop clicks in exact stops mode no longer change a track's direction; each
  platform shows a stop circle only for the ways its track runs".

## Not asked for
- On a track running the other way, a dim circle whose hover says "Reverse this track to stop here", instead of no
  circle? Players who don't know about flipping would see where it would go. Out of the build unless she says yes.

## Edit time and derived state
- **Edit time:** better. `close_ops` ran on every rerouted forward edit and, when openings existed, `used_openings`
  scanned every line (a whole-save scan per edit). Both go. A circle now costs `side_places` plus a binary search in
  `stub_arrivals` where it cost a `corridor_trace` walk per place. Nothing added.
- **Derived state:** one removed (openings and their clear-and-reopen repair). None added.

## Tests (each says what it must show)
- **Change `t6080_reversed_double_keeps_its_way`** (wasm/exact_tests.rs, R55's check). Her decision covers it:
  - before reversing, the automatic double offers no circle on slot 0 against its way (today it asserts one);
  - add a step: after the player makes slot 0 two-way (`set_tracks_way`), Mid offers slot 0 both ways, and a click
    there leaves both tracks' ways as set.
- **New `t6827_stop_clicks_never_change_ways`** (same file, on `scenes::double_line()`), the invariant check: for each
  circle `line_platforms` offers at Mid and at both ends, a click either commits or refuses, and `slot_ways` and every
  record's `way` and `set` on every piece are the same before and after.
- **Watch, don't edit:** `plats_tests.rs` `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it` (4 circles
  at a quad end) and `t6543_exact_end_uses_all_turning_room` (the A at a double end). If either fails, the end's
  circles came only from D5. Stop and report the counts. That goes to her as a loss of the A at plain double ends.
- **Saves:** no new unit test. `held-saves.mjs` passes, and one load of her Berlin save shows Line 11 running, as on
  master in the same run, with the outer tracks two-way and set.

## Done command and fixtures
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --new <tree wasm dir>`
- `node trainworld/checks/play.mjs start "C:/Users/anita/Downloads/trainsworld-berlin-day-48 (1).save" --port <tree vite>`,
  then `see`/`state.lines()` for Line 11 and `sim` the outer pieces' ways. The diagnosis's
  artifacts/trainworld/scratch/h-stops/readsave.mjs names the piece and line ids.
- `node trainworld/checks/gates.mjs --change delete`
- **Fixtures:** `scenes::double_line()` (wasm/tests/scenes.rs, as t6080 uses it); her Berlin save for the load.
- **Budget:** "App logic" row: typecheck plus the one Berlin load. The NYC figure diff can be skipped, since no NYC
  track holds an opening unless held-saves shows one.

## Production files
- trainworld/sim/src/track/tracks.rs#TrackRec#Tracks::new#run_ways#repair#own_ways#set_slot_way#mirror_ways#single#reversed#keep_one#valid
- trainworld/sim/src/track/compile.rs#slot_ways#slot_way#compile_piece
- trainworld/sim/src/track/net/stations.rs#anchor_laid_on
- trainworld/sim/src/track/net/corridor.rs#alike_across#corridor_trace#used_openings
- trainworld/sim/src/track/world/reroute.rs#close_ops#apply_rerouted_inner
- trainworld/sim/src/track/wasm/platforms.rs#place_flexible#exact_places_for_side#platform_sides_for#platform_stop#add_exact_stop_after#plan_click#with_pre_ops#pick_best_runs#flex_way_ops_for
- trainworld/sim/src/track/wasm/lines.rs#pick_best_runs caller (the click-order candidates at :514)
- trainworld/sim/src/track/save.rs#BODY_LEVEL doc#OPEN_BODY_LEVEL doc#(struct literal at :662)
- trainworld/sim/src/track/save/decode.rs#read_body
- trainworld/sim/src/track/save/encode.rs#body_at
- trainworld/sim/src/track/addtrack.rs, loops.rs (struct literals only)
- tests: wasm/exact_tests.rs#t6080_reversed_double_keeps_its_way#t6119_*#t6827_stop_clicks_never_change_ways;
  overtake/tests.rs, wasm/anchor_tests.rs, wasm/rebuild_tests.rs, wasm/trackpaths_tests.rs (struct literals)
- docs/track-rules.md (D5 row out, R55 shortened); docs/track-and-service.md "Stored ways and lay-time copying on 2+
  tracks" (drop the opening sentences); docs/ui-building.md exact-stops paragraph (the `2n` circles clause becomes "a
  circle per platform for each way trains can reach it"); DECISIONS.md one line (12-17, Anita: stop clicks never
  change a track's direction; D5 dropped).

## Overlap with T-6825 and T-6826
- **`plan_click`** (wasm/platforms.rs): all three edit it. This plan only removes its pre-ops; T-6825 touches the end
  path, and T-6826 touches `no_adj`.
- **`add_exact_stop_after`:** T-6826 changes its `StopTwice` check, the line just above this plan's `way_ops` removal.
- **`open_end`:** T-6825 edits it. This plan doesn't, but changes `exact_places_for_side`, which `open_end` calls. The
  A's placement and this plan's place list are independent.
- `move_target` (T-6826) and runs.rs (T-6825) are untouched here.
- **Order:** launch T-6827 first if it can go before T-6825's builder starts. It is short and only deletes, and
  T-6826's quad fixtures then see circles only in the ways tracks run, which is what they should assume. Otherwise
  launch it after T-6826 lands, never beside either.

## Estimate and builder
- **Similar work:** T-5773 (a delete, -306 lines) took about 73 minutes from launch to landing (launches.jsonl:432,
  landings.jsonl:269).
- **This one:** about 550 lines out, a 6-line save conversion, and two tests. **60-75 min**, Gemini Neon.

VERDICT: simplest
