# T-6363 plan: stations placed now never offer the legacy redraw

Written 12-12 against master 6fa7e8fc3. Paths are under `trainworld/sim/src/track/` unless they start otherwise. Nothing
here was run.

## Simplest model and invariant
- **Invariant: a station offers the legacy redraw only if a load of a save from before this landing marked it.** No
  edit ever sets the mark, so no placement path, today's or a future one, can make a new station legacy.
- **Store it once:** `Station::legacy: bool`, beside `Station::spread`, carried by the one place a station record is
  built (`Network::set_station`) the way `spread` is. A new station's record starts without it.
  - Set only on load: a save below `LEGACY_LEVEL` (this landing's level) marks, once, every station today's face rule
    calls legacy. A save at or above it reads the marks from a new block `LLG1`, written only when a station is marked.
  - Never cleared. `is_legacy_station(n)` becomes "marked and still unfaced", so a redraw ends it through the faces
    (undo brings it back), and a save after the redraw no longer writes it.
- **Why the face rule broke:** face 0 means two things: "from before faces" and "takes no room on purpose". The second is
  real modern state: a Side station on two-way single track (`[p, p]`, then `with_loops`), a pick with no room, the
  no-pointer path. Guessing the first from the second misfires on every new path that lays face 0. T-5295 fixed one.
- **Two concepts, two names.** Placement uses the face rule for something else: beside-placement and `join_op`
  auto-face any unfaced neighbour so the spread fits (T-5226 #1). That stays the face rule, renamed
  `is_unfaced_station`, so nothing about spreading changes. Only what the player is offered reads the mark.
- **Ruled out, "every placement lays faces":** the no-room path cannot have faces by definition, and facing passing
  loops would spread every new loop station's tracks (track geometry and cost change). A per-platform face bit was
  also ruled out: `spread_face_swap`, `face_planned` and the raw `face == 0` reads (spread.rs:190, :364, :432,
  net/stations.rs:31, save.rs:547, wedge.rs:264, :310-311) would each have to carry or mask it.

## Changes
- **net.rs:** `Station` gets `legacy: bool`. `Network` gets `legacy_old: bool` beside `balloons_old`; `Network::new`
  (net/store.rs) sets it false.
- **net/stations.rs `set_station`:** take `legacy` from the old record with `spread`, false for a new record.
- **net/spread.rs:**
  - Today's body of `is_legacy_station` moves unchanged into `is_unfaced_station(n)`.
  - `is_legacy_station(n)` = the station's `legacy` mark and `is_unfaced_station(n)`.
  - New `mark_legacy_stations()`: marks every station (by `spread_node`) that `is_unfaced_station` holds for.
  - `legacy_cluster_around_spans` and `legacy_cluster_of` switch to `is_unfaced_station`, as placement and redraw
    both want unfaced neighbours. `legacy_station_count` keeps `is_legacy_station`.
- **wasm/across.rs `pick_spread_inputs`, wasm/stations.rs `join_op`:** `is_unfaced_station`, no behaviour change.
  `station_legacy`, `upgrade_legacy_station`, `upgrade_all_legacy_stations` keep `is_legacy_station`.
- **wasm/stations.rs `upgrade_all_legacy_stations`** (Neon's check, gap 5, confirmed): a legacy station's cluster now
  can hold an unfaced station that is not legacy (a new passing-loop or no-room station beside it). Such a neighbour is
  still faced with the cluster, but `[upgraded, failed]` counts only the cluster's roots that `is_legacy_station`
  holds for, checked before the sketch. Today it adds `cluster_roots.len()`, which would put the neighbour in the
  "Redrew N legacy stations" notice (ToolNotes.tsx) and in tools/convert_legacy_saves.mjs's tally.
- **world/load.rs `reload_with`:** in the load block after `lay_old_passing`, take `legacy_old` and, if it was set,
  call `mark_legacy_stations` (after the old-node merge and the loops it lays, so those stations are marked too).
- **Save:**
  - save.rs: `LEGACY_LEVEL` (the literal number the level file below makes, like `BALLOON_LEVEL`) with
    `const _: () = assert!(LEVEL >= LEGACY_LEVEL)` beside the `FAN_TRACK_LEVEL` one; `LLG1` appended to `BLOCKS`
    after `LLT1`; doc paragraph for `LLG1`.
  - save/encode.rs `encode_placer`: after `LLT1`, `LLG1` when any station `is_legacy_station`: count, then each
    station's first stop node as a dense node id.
  - save/decode.rs `decode_read_at`: `net.legacy_old = level < LEGACY_LEVEL`; read `LLG1` and mark those stations.
  - `sim/save-levels/T-6363.level`: "T-6363: stations from older saves marked legacy (LLG1); a save below it marks
    them once on load from their faces", and `blocks: LLG1`.
- **wasm/stations.rs `free_station`:** the T-5295 comment loses "so free stations are not flagged legacy"; the faced
  pick stays, for the clean spread.
- **Docs:** docs/track-and-service.md, the paragraph on faces and spreads ("Platforms from before faces..."): one
  sentence that the redraw is offered only to stations a load of an older save marked (`LLG1`). DECISIONS.md, one
  line: legacy is stored once; saves below `LEGACY_LEVEL` keep the face rule's answer once, including stations
  wrongly marked before this fix.
- **App: no change.** Every app reader goes through `station_legacy`.

## Placement paths that lay face 0 (found by search; none needs a change now)
- wasm/across.rs `pick_plan`: the no-pointer path (`anchor_at`, :216-225); Side on two-way single `[p, p]` (:235-237),
  which `with_loops` (wasm/stations.rs:904) doubles; one lane without room or not Single (:239-245); `!pick.room`
  (:250-251).
- wasm/across.rs `part_to_planned` with `room` false (wedge and drawn picks, :189).
- net/stations.rs:488 `anchor_at` (:595); passing.rs:304 (`!faced`); world/remap.rs:126; wasm/wedge.rs one-way Side
  (wedge_tests.rs:428); wasm/stations.rs `join_op` (:1253, gives a side).
- Old saves: save.rs:636 and save/decode.rs:1821 (face 0 on read), loops.rs `lay_old_loops`.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `is_legacy_station` (becomes mark-gated) | spread.rs:1879 `legacy_station_count`; wasm/stations.rs:242 `station_legacy`, :253 `upgrade_legacy_station`, :272 and :282 `upgrade_all_legacy_stations` | net/spread.rs |
| same, switched to `is_unfaced_station` | spread.rs:1930 `legacy_cluster_around_spans`, :1961 `legacy_cluster_of`; wasm/across.rs:59 `pick_spread_inputs`; wasm/stations.rs:1234 `join_op` | net/spread.rs |
| `station_legacy` (wasm) | app/src/workers/stateRowsParts.ts:519 -> `legacy` on clockSnapshot.ts:429, protocolState.ts:279, game/types.ts:89 -> ui/inspector/StationInspector.tsx:286, :292; ui/SettingsTab.tsx:439; ui/ToolNotes.tsx:200, :247; workers/clockClient.ts:1029; tools/convert_legacy_saves.mjs:77 | wasm/stations.rs |
| `is_looped_single` (unchanged) | spread.rs:1871, :1895; wasm/platpic.rs:64, :222 | net/spread.rs |
| tests | wasm/spread_tests.rs:2951-3068 (via `strip_faces` :826); wasm/across_tests.rs:151-156 | |

## Deletes
- The face rule as the source of "legacy": its body stays as `is_unfaced_station` for placement; nothing else goes.
- The "not flagged legacy" reason in `free_station`'s comment.

## What the player will see
A station you place now never shows "Redraw legacy station layout", whatever the track: a passing loop on single
track, a station with no room to spread, or one added from the platform picture. Stations in saves from before platforms
took up space still offer it in the station panel, in Settings and in the question on load, as today. In a save made
before this fix, a station placed recently that already shows the button keeps it until redrawn once (the Niigata
save's new station: Redraw clears it for good). No new text.

## Edit time and derived state
- **Edit time ok.** `is_legacy_station` gains an O(1) check that ends it early for every new station;
  `is_unfaced_station` costs what today's rule costs. Marking runs once per load of an older save; writing `LLG1` is
  one pass over stations per save, which `stateRowsParts` already makes per snapshot. No scan inside a loop.
- **Derived state: none.** The mark is stored, and the faces are read live. A station record made afresh (undoing a
  delete, Make a separate station) loses the mark: such an old station stops offering the free redraw. Never the
  reverse.

## Tests (what each must show)
- **New, wasm/spread_tests.rs, fixture `single_loop()`** (wasm/tests/scenes.rs:138; docs/test-scenes.md):
  - The Loop station (two platforms on the passing loop the tool lays) is not legacy, and `legacy_station_count()` is
    0. This fails on master.
  - On the same scene, a no-pointer `add_station` and a no-room pick add no legacy station.
  - A legacy station (`strip_faces`) with a new unfaced station beside it in its cluster: `upgrade_all_legacy_stations`
    faces both and returns `[1, 0]`, not `[2, 0]`.
- **New, save/tests.rs, same scene:**
  - Encoded and loaded at `LEGACY_LEVEL - 1`, the Loop station is legacy (older saves keep the face rule's answer).
  - Marked, encoded at the current level and loaded, it stays legacy (`LLG1`). Redrawn, then saved and loaded, it is not.
  - A fresh `single_loop()` saved and loaded has no `LLG1` and no legacy station.
- **Existing:** `strip_faces` (spread_tests.rs:826) ends with `mark_legacy_stations()`, as a load of an older save
  would, so the T-5226 tests keep their assertions. `t4827_joins_the_station_on_a_covered_piece` is unchanged
  (auto-facing still reads the face rule). `every_written_block_is_listed_and_counted_in_the_level` covers `LLG1`.
- Stop rule: a new test failing in a way the above doesn't predict stops the run (CLAUDE.md).

## Done command and budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/t1826-saves.mjs` (the
  save check allowed near a change to how saves are written)
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim" without `--full` and without the NYC figure diff (no route, capacity or trip change).
- Changelog: one `--fix` item, area stations: new stations no longer offer the legacy redraw.

## Production files
- `trainworld/sim/src/track/net.rs#Station#Network`
- `trainworld/sim/src/track/net/store.rs#new`
- `trainworld/sim/src/track/net/stations.rs#set_station`
- `trainworld/sim/src/track/net/spread.rs#is_legacy_station#is_unfaced_station#mark_legacy_stations#legacy_cluster_around_spans#legacy_cluster_of`
- `trainworld/sim/src/track/wasm/across.rs#pick_spread_inputs`
- `trainworld/sim/src/track/wasm/stations.rs#join_op#free_station#upgrade_all_legacy_stations`
- `trainworld/sim/src/track/world/load.rs#reload_with`
- `trainworld/sim/src/track/save.rs#LEGACY_LEVEL#BLOCKS`
- `trainworld/sim/src/track/save/encode.rs#encode_placer`
- `trainworld/sim/src/track/save/decode.rs#decode_read_at`
- `trainworld/sim/save-levels/T-6363.level`
- `trainworld/sim/src/track/wasm/spread_tests.rs#strip_faces#t6363_new_stations_never_legacy`
- `trainworld/sim/src/track/save/tests.rs#t6363_legacy_marks_load_once_and_round_trip`
- `trainworld/docs/track-and-service.md`, `trainworld/DECISIONS.md`
- Read only: save/frame.rs (decodes at the current level, so `legacy_old` stays false there), loops.rs, passing.rs.

## Estimate and builder
- Similar: T-6029 (an older-save level migration with tests, +126 lines) took 59 min from launch to landing
  (launches.jsonl:630, landings.jsonl:439); T-5729 (save block and once-on-load fill, +200 lines) about 110.
- This is about 130 lines: **about 60 min**, Gemini Neon (track work).

VERDICT: simplest
