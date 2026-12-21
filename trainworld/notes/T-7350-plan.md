# T-7350 plan: 0.4 saves where single track splits into double convert whole

**Call made mid-build, 12-21 09:39 (orchestrator, to t7350):** Anita just made the case by hand: a 0.4 save with single track turning into double, and the same save converted by 0.5. They are the first thing to probe, before the other held saves. Files, readable by you, in artifacts/trainworld/scratch/t7350/fetched/: new-york-2-0.4.save, new-york-2-converted.save (tell from the save level which is which: the names are from the download order), and her pictures of the converted one, 48th-av.png and middle-village.png. Her words: 'these stations look very wonky'. In the pictures the track change falls inside the station: at 48th Av the line swings off the straight track in the middle of the platforms and back, with the single drawn on one side and a sharp corner at each end; at Middle Village the two lines pinch together in the middle of the station and then stand apart again with a gap in the join. So look first at a station standing over the node where one track becomes two: where the converter puts the node, the platforms and the ease between them, against how 0.4 laid it. The fix must leave both stations with straight track along the platforms and the change of track count outside them, or say why that can't be. The two saves become the test for the fix.

Probed Anita's `new-york-2-0.4.save` (level 41, TWT6) vs `new-york-2-converted.save` (level 107, TWT7) and all held 0.4 / pre-level-94 saves in `artifacts/trainworld/held-saves/saves/` and `artifacts/trainworld/feedback/discord/bug-reports/`. Paths under `trainworld/sim/src/track/` unless noted.

## Shapes that really break (probe findings)

1. **Station on a 2-port double↔single node — `Middle Village` (`new-york-2-0.4.save`, `n3`, `-73.88398, 40.71436`, `L0` "Line 1"):**
   - In 0.4, `n3` (`plat=200`) sits between double `e2` (`n2->n3`, `±2 m`) and two-way single `e3` (`n3->n5`, `0 m`).
   - `wants_loop` (`loops.rs`) requires `ends.iter().all(|c| single)` and skips `n3`. The track-count change stays at `n3` inside the 200 m platform: `store_missing_ends` eases `e2` from `±2 m` to `0 m` over 40 m right into the middle of the platform, while `e3` draws paired two-way strokes apart, leaving a visible pinch and join gap (`middle-village.png`).
2. **Two-sided node station widened one piece at a time with `ends_state == None` — `48th Av` (`n8`, `-73.91372, 40.73735`) and `Fresh Pond Road` (`n5`, `-73.89558, 40.70741`) in `new-york-2-0.4.save` (`L0`):**
   - `merge_old_stations` pins line termini `n8` and `n5`, leaving two single ports (`e0`/`e7` at `n8`, `e3`/`e4` at `n5`).
   - `lay_old_loops` widens one `LoopPlan` (edge) per `apply_rerouted` call: when `e5` (`n9->n8`, 135 m) widens while `e7` is still single, `end_eases` pinches `e5` to `0.00 m` at `n8` (`d: [-40000, -40000]`). Then `e7` (`n8->n12`, 135 m) widens against pinched `e5` and also pinches to `0.00 m` at `n8` (`48th-av.png` hourglass kink in the middle of the platform).
   - Because `lay_old_loops` runs before `store_missing_ends` sets `EndsState::PushFree`, `end_eases` writes 40 m `Shape::Linear` ramps (`old_ramp`) ignoring platform cover, putting sharp corners 5 m inside the 200 m platform (`135 - 40 = 95 < 100 m`).
3. **1-double → 2-singles (`2s-1d`) with 0.4 side joins (`Left`/`Right`):**
   - `pair_window` (`net/conns.rs`) checks `old_side_joins` only when `carries_on.is_some()`. At `2s-1d` (and `1s-1d`) nodes, `carries_on` is `None`, so both singles fan to both double tracks and `end_target` pinches the double to `0.00 m`.
   - Observed across every held 0.4 save:
     - `singapore-day-292_1.save` (level 41): 34 `2s-1d` nodes (all 34 pinched, 60 `side_joined_fanned`); all 3 broken 0.4 lines touch them — `L87` "Laluan Rahang" (`StopsOffPath`, `n6587`, `n7792`), `L102` "Laluan Perlis" (`StopsOffPath`, `n8468`, `n8478`), `L169` "Laluan Bandar" (`StopsOffPath`, `n13481`, `n13487`).
     - `trainsworld-game-day-324.save` (level 41): 178 `2s-1d` nodes (175 pinched, 582 `side_joined_fanned`); broken `L48` (`NoWayBack`) touches `n1121` (`2s-1d`, `e1207`/`e1209`).
     - `trainsworld-world-sandbox-day-73.save` (17 `2s-1d`, all pinched), `trainsworld-game-day-212.save` (39 `2s-1d`, all pinched), `korea-day-1737.save` (2 `2s-1d`, both pinched), `polska-day-15922.save` (8 `2s-1d`, 7 pinched).
   - Non-Mercator (TWT4/TWT5): none exist in held saves, but `save::convert_frame` re-encodes as TWT7 before `decode_at`, dropping `old_side_joins` (fix in `TrackApi::load` by converting in memory or keeping side joins).
- **Screenshot-ready place:** `new-york-2-0.4.save` at `Middle Village` (`-73.88398, 40.71436`, `n3`) and `48th Av` (`-73.91372, 40.73735`, `n8`); for `2s-1d` side joins, `singapore-day-292_1.save` at `n8468` (`100.19380, 6.43769`, `L102`).

## Simplest model and invariant

- **Invariant:** A 2-platform station's passing loop lays all its single-track approaches together as smooth 0.5 track aligned to any meeting 2-track piece's offsets, moving every track-count change past `platform_reach + loop_run_out` (outside the platform); and any 0.4 single end with a saved side join (`old_side_joins`) pairs 1-to-1 to its saved track regardless of whether the wider piece carries on.
- **Why nothing simpler works:** Widening a two-sided station one edge at a time always sees a 1-track neighbour on the first edge; skipping a 2-port double↔single station leaves the taper inside the platform; ignoring `old_side_joins` when `carries_on` is `None` fans every `2s-1d` split.
- **Track rules & Goals:** Adds 0 rows and removes 0 rows in `docs/track-rules.md` (fulfills R3, R9, R13, R66, R68, R89; `passing_loop_end` already anticipates a loop on a single-track approach beside a double). Makes no goal in `GOALS.md` less true; serves Track 1, 3 and Lines 2.

## Places that change

- **`loops.rs` (`wants_loop`, `loop_tracks`, `loop_edges`, `lay_old_loops`):**
  - `wants_loop`: in `ports_two_way`, accept a 2-port opposite-side station where one port is 2-track and the other is a two-way single (matching `passing_loop_end`), in addition to all-single stations.
  - `loop_tracks` / `loop_edges`: when widening `parts` together, accept already-planned tracks for sibling parts in the batch so two halves of a node station align at the station node; when a plain-joint neighbour at either end is already 2-track (`ot.n() == 2`), match `ot`'s slot offsets (symmetric `±2 m` when `ot` is symmetric, or `laid_beside` when `ot` is offset), so `Middle Village` has zero ease across `n3`.
  - `lay_old_loops`: group `plans` by connected station component (plans sharing a station node) and split + widen each group in one `apply_rerouted` batch (with per-group rollback if any line breaks); temporarily set `ends_state = EndsState::PushFree` around the loop widening so new 0.5 passing loops get `Shape::Smooth` ramps respecting `end_room` / platform cover (`<= loop_run_out`), restoring `ends_state` before `settle_net` runs `store_missing_ends` on the remaining legacy edges.
- **`net/conns.rs` (`pair_window`):**
  - Look up `old_side_joins` for `ranks.port_count[pn] == 1` before branching on `carries_on`. When `join_side` is `Some(left)`, return the 1-to-1 `PairWindow` (`branch: true, m: 1, join_locked: true`) for both `carries_on` and `2s-1d`/`1s-1d` splits, so `settle_old_joins` stores 1-to-1 joins and `end_target` keeps the double at `±2 m`.
- **`wasm/saves.rs` (`TrackApi::load`) & `save/frame.rs` (`convert_frame`):**
  - Split `convert_frame` into `convert_network(&mut Network, FrameKind)` called by both `convert_frame` and `TrackApi::load`, so non-Mercator TWT4/TWT5 saves convert coordinates in memory after `decode_at` without re-encoding away `old_side_joins`.
- **`checks/held-saves.mjs` (`extract`, `compare`):**
  - Add a `stationPinches` check (any station node where an incident piece has an ease landing inside the platform or a track-count change at a 2-platform station node) and check `2s-1d` pinched/fanned single↔double joins, plus stop ignoring already-stopped lines when a 0.4 save has a non-empty saved path. (Or add `new-york-2-0.4.save` to held saves at landing.)

## Readers, from a search

- **`wants_loop`** (owner: `loops.rs:56`): `loops.rs:300` (`loop_stations`), `loops.rs:327` (`loop_plans`), `loops.rs:521` (`lay_old_loops`), `wasm/stations.rs:937` (`with_loops`), `wasm/passloop_tests.rs:49,90,128`.
- **`loop_tracks` / `loop_edges`** (owner: `loops.rs:345,501`): `loops.rs:546` (`lay_old_loops`), `wasm/stations.rs:951` (`with_loops`).
- **`lay_old_loops`** (owner: `loops.rs:520`): `world/load.rs:140` (`reload_with`), `overtake/tests.rs:375`.
- **`ends_state`** (owner: `net.rs:1463`): `ends.rs:476` (`end_eases`), `save/decode.rs:59-62`, `world/load.rs:222,309` (`store_missing_ends`).
- **`pair_window`** (owner: `net/conns.rs:310`): `net/conns.rs:396` (`beside_through`), `net/conns.rs:404` (`auto_rank`), `net/conns.rs:477` (`off_track_in`), `net/conns.rs:893,921` (`drop_cross_pairs`).
- **`old_side_joins`** (owner: `net.rs:1483`): `save/decode.rs:298,499,558`, `net/conns.rs:352` (`pair_window`), `wasm/saves.rs:345`, `wasm/copy.rs:183`, `wasm/conns_tests.rs:735,785`.
- **`convert_frame`** (owner: `save/frame.rs:14`): `wasm/saves.rs:234,445`, `wasm/copy.rs:157`, `span/gaps/tests.rs:137`.

## Deletes

- Delete `lay_old_loops`'s per-edge `for p in &plans` sequential widening (replaced by per-station-group batching).
- Delete `pair_window`'s `carries_on`-only scoping of `old_side_joins` (unified into one lookup before the `carries_on` branch).
- Delete `TrackApi::load`'s round-trip `convert_frame` encode-then-decode path for non-Mercator saves (replaced by in-memory `convert_network`). No legacy fallback kept.

## What the player will see

When opening a 0.4 save where single track meets double track, stations on the transition (like Middle Village) and stations on single track (like 48th Av and Fresh Pond Road) open with straight parallel tracks along the full platform and smooth curves outside the platforms where the track count changes, and lines running through single-to-double splits stay connected and running instead of pinching or stopping. No new controls, text, or side effects.

## Not asked for

None.

## Edit time and derived state

- **Edit time:** Zero impact on live edits (load-only in `lay_old_loops`, `old_side_joins`, `convert_network`; `wants_loop` / `loop_tracks` touch only the station's own 2 ports). No whole-world scan in any loop, no skipped cache.
- **Derived state:** None added; `ends_state` is restored before `settle_net`.

## Production files

- `trainworld/sim/src/track/loops.rs#wants_loop#loop_tracks#loop_edges#lay_old_loops`
- `trainworld/sim/src/track/net/conns.rs#pair_window`
- `trainworld/sim/src/track/save/frame.rs#convert_frame#convert_network`
- `trainworld/sim/src/track/wasm/saves.rs#load`
- `trainworld/sim/src/track/wasm/mend_tests.rs#t7350_anita_single_to_double_stations`
- `trainworld/sim/src/track/wasm/conns_tests.rs#t7350_2s_1d_old_side_joins`
- `trainworld/checks/held-saves.mjs#extract#compare`

## Done command and tests

- Copy `new-york-2-0.4.save` into a tracked fixture or ignored real-save test in `wasm/mend_tests.rs`: assert `48th Av` (`n8`), `Fresh Pond Road` (`n5`), and `Middle Village` (`n3`) all have 2-track pieces on both sides at matching offsets with zero ease inside the 200 m platforms, smooth (`Shape::Smooth`) eases strictly outside the platforms, `L0` running with zero I5 breaks.
- Unit test in `wasm/passloop_tests.rs` (synthetic 2-port double↔single station + two-sided single station) and `wasm/conns_tests.rs` (`2s-1d` with 0.4 `Left`/`Right` side joins keeps 1-to-1 joins and `±2 m` ends; TWT5 round-trip preserves `old_side_joins`).
- Verify `singapore-day-292_1.save` `L87`/`L102`/`L169` and `game-day-324.save` `L48` (note if `L87`/`L102`/`L169` also need `Join::Link` in `settle_old_joins` for `oneway == 0` singles).
- Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`, `agent_cargo.py test --full`, `agent_cargo.py wasm`, `node trainworld/checks/held-saves.mjs --landing`, `node trainworld/checks/gates.mjs --change fix`.

## Estimate and builder

- **75–90 min**, **Gemini Neon** (1 landing; comparable to T-6574 / T-7286 / T-7209 load-repair landings).

VERDICT: simplest
