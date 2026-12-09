I couldn't save this as a file because this session is read-only and has no write tool. The plan is below for the orchestrator to save as `trainworld/notes/T-5678-plan.md`. The only commands I ran were read-only git (`log`, `diff`, `status`) in `.tw-trees/t5677` and the other trees, as the brief asked.

# T-5678 plan: saves stop writing the copies (84-4b)

Written against master 27721a84a, plus T-5677's tree as it will land: the work-in-progress commit 0da9c883f on c8fe87b03, and its uncommitted test edits. Paths are under `trainworld/sim/src/track/` unless they say otherwise. Files T-5677 changes are cited at their line numbers in the t5677 tree; all others at master.

## Simplest model and invariant
- **Model:** a save holds each line's stops once, in the runs block (`LRS1`). Each run stop there carries its node, side, pinned flag, platform slot and the stop it stands in for.
  - The three older blocks are the per-stop picks in the line record, `LOS1` and `LPF2`.
  - They are written only from `Network::load_table`, which holds only what `decode` read from an older save that hasn't been loaded yet.
  - So the only time they are written is when `convert_frame` writes such a save back.
- **Invariant:** `encode` reads a line's stops only from `line_runs`, the line record's stops and return, and `load_table`. It never reads `line_ones`, `line_picks` or `line_plats`. A load empties the table (`migrate_runs`), so a loaded or new game's save holds no copies.
- **Why nothing simpler works:**
  - **Drop the table writer too:** `convert_frame` runs before the load, and converting there is impossible (it needs the derive and T-5654's axis turn). An older save in another frame would lose its one-way stops, stand-ins and platform picks, which undoes T-5677.
  - **A test-only writer of the old blocks:** that is two writers for one block. Tests put an older save's data where a real one puts it, in the table (the `older_save` helper below).
  - **Fold this into T-5680:** T-5680 must make this encoder change anyway, because the views go. Keeping it separate leaves T-5680 a pure in-memory delete with "no save change". It also gives the format change its own round-trip proof and its own revert. T-5680 is already 70 minutes.
- **Corrections to the task and the split row:**
  - **"-40 lines":** `picks_due` and the realsave lines went in T-5677. This landing is about 0 to -5 lines of non-test source.
  - **"The stored return's stop list is always run 1's stops":** dropped. It came from the T-5484 design's migrate rule (rebuild run 1 from an index-aligned return, then set `line_back.stops` to run 1's nodes), and T-5677 replaced that: `derive_legacy_runs` reads the stored return as it is, and nothing at load rewrites a passing stored return of an `LRS1` save. The round-trip test below is the proof. If it fails in the line record's return, that is its own task.
  - **net.rs, net/store.rs, runs.rs, bin/realsave.rs, save/frame.rs:** nothing is left for this landing.
    - T-5677 already took `picks_due` and the realsave lines.
    - `refresh_line_views`' `line_picks` line (runs.rs:868) stays, because in-memory readers still need it until T-5680.

## Rules this enforces
- **R18:** the save holds one stop list per run.
- **R22:** a pinned one-way stop survives a save through `LRS1`'s pinned flag.
- No row is added or reworded. R18's "(target: T-5484)" stays until T-5680.

## Steps
1. **save/encode.rs: the stop source.** Replace T-5677's `stop_copies` (:15-21) with:
   ```rust
   /// Line `l`'s stop blocks as an older save not yet loaded held them (`load_table`), written back as read (inside
   /// `convert_frame`); a loaded or new network has none, its stops being in `LRS1` alone.
   fn saved_stops(net: &Network, l: u32) -> &SavedStops {
       static NONE: SavedStops = SavedStops { ones: Vec::new(), picks: Vec::new(), plats: Vec::new() };
       net.load_table.lines.get(l as usize).unwrap_or(&NONE)
   }
   ```
   Add `SavedStops` to the `net` import (:7). It has three users:
   - **Per-stop picks (:113-124):** `let picks = &saved_stops(net, l).picks;`. It still writes `1 + count`, and never 0.
     - Why never 0: a build at the same save level from before T-5677 reads 0 as "none stored". It then runs `keep_old_picks` on every line with more than 2 stops.
     - Update the comment at :113-114.
   - **`LOS1` (:459-466):** `saved_stops(net, l).ones`. The comment at :459 says the block is written only for an older save not yet loaded.
   - **`LPF2` (:1126-1144):** `picks` and the plats from `saved_stops`.
     - Keep the on-line, `is_station` and `plat_slot` filters. They stop the writer writing anything `decode` would count as unread, and a count over 0 makes the game refuse the save as a newer one.
     - Update the comment at :1122-1125.
2. **save.rs, module docs only.**
   - `LOS1` (:89-91) and `LPF1`/`LPF2` (:169-173): "read from saves made before stored runs (level 72) into the load table; written only when such a save is written back before a load (frame conversion). A line's one-way stops, stand-ins and platform picks are in `LRS1`."
3. **wasm/tests/util.rs, the shared test helpers.**
   - Move `strip_lrs1` here from save/tests.rs:10-15 as `pub(crate)`. save/tests.rs then imports it.
   - New `older_save(a: &mut TrackApi) -> Vec<u8>`:
     - It fills `a.w.net.load_table.lines` with one `SavedStops { ones: ones_at, picks: stand_in_of, plats: plat_of }` per line (util.rs:90, :102, :107).
     - It takes `a.save()`, which is the player's save path with its auto turnbacks, then resets `load_table` to its default.
     - It returns `strip_lrs1(&bytes)`.
     - Doc comment: "`a`'s game as a save from before stored runs held it." The name passes `deletes.mjs`' rename-dodge pattern, `^(old|legacy|compat)_`.
4. **Tests that made an "older save" from a fresh encode** now use `older_save`, or put the hand-set picks in a table row. Line numbers are in the t5677 tree unless marked master. The pattern:
   - save/tests.rs:219-244 `stored_picks_read_back_and_a_later_code_is_unread`: :229 puts `(2, 7)` in a `load_table` row resized to `l + 1`, not in `line_picks`.
   - save/tests.rs `t4910_standin_platform_pick_survives_save_load_and_round_trips`:
     - :1043-1049 become "a save writes neither `LPF2` nor `LOS1`, and decodes to an all-empty table".
     - The doc comment says the pick is saved in `LRS1`.
     - :1050-1067 are unchanged.
   - save/tests.rs `t4910_legacy_lpf1_decodes_and_upgrades_to_lpf2`: `new_bytes = older_save(&mut a)` (:1091). The rest holds, since the decoded table writes `LPF2` back.
   - save/tests.rs `t5005_ltw1_with_lpf2_twin_picks_loads_with_zero_unread`: `raw = older_save(&mut a)` (:1232).
   - save/tests.rs `t5677_older_save_keeps_its_stops_through_load`: :2226 and :2244 use `older_save`. The bindings become `mut`.
   - save/tests.rs `t5677_frame_conversion_keeps_an_older_saves_stops`: :2264 uses `older_save`, plus step 5's round trip.
   - wasm/plats_tests.rs `t4771_picks_save_by_slot_and_load_on_the_same_tracks`:
     - The hand-set picks (:106) go in a table row of `a.w.net.clone()`, and that clone is encoded (:107).
     - :114 compares them with that list.
     - The doc says "an older save's picks are read by slot".
   - wasm/plats_tests.rs `t4771_a_pick_on_no_track_or_platform_is_unread`:
     - The same for :162-163 and :176-177.
     - :173 and :178 read `back.load_table.lines[l as usize].plats.len()`. Since T-5677 they read views that a decode leaves empty, so that half passes whatever happens.
   - wasm/exact_tests.rs (master) `t5244_stage2_lxs2_roundtrip_legacy_derivation_and_malformed`:
     - :1265 and :1267 become "no `LPF2` written".
     - `legacy` (:1276) becomes `older_save(&mut t)`. :1277's `LXS1` assert stays.
     - :1282 (`from_legacy.save() == bytes`) holds, because a load leaves no copies.
5. **The new test and the round trip.**
   - **save/tests.rs, new `t5678_a_save_holds_each_lines_stops_once`.** Two scenes: `standin_plat_scene()` (stand-in and platform pick), and `scenes::double_line()` plus `one_way_stop(line, mid)`. For each:
     - `s1 = a.save()`.
     - Every row of `decode(&s1)`'s `load_table` is `SavedStops::default()`.
     - Loaded into `b`, `stand_in_of`, `plat_of` and `ones_at` equal `a`'s, and `b.save() == s1`.
     - Then the older save: `older_save(&mut a)` is loaded into `c`, `s1 = c.save()`, the table is empty again, and it is loaded into `d` with `d.save() == s1`.
   - **The T-5677 frame test** (:2257-2282) gets the same check for `conv_api`: save, load, save gives the same bytes.
   - **wasm/mend_tests.rs (master) `t5531_real_saves_hold_invariants`** (:363-366):
     - `let s1 = a.save();`, `b.load(&s1)`, `s2 = b.save()`.
     - Copies written: any non-default row in `save::decode(&save::encode(&a.w.net))`'s table. A tag search on a multi-MB save can match by chance.
     - Print the length, whether the two saves are the same, the first offset where they differ, and whether copies were written.
     - Push to `bad` if they differ or copies were written.
     - Update its doc to "and again after a round trip, byte for byte".
6. **Docs.**
   - docs/architecture.md:752-753: "from body level 3 each stop has its stored picks [T-3960]: 1 plus their count. A save since T-5678 writes 1 (none), its stand-ins being in the runs (`LRS1`); older saves' picks are read into the load table (0 also reads as none)." This replaces T-5677's pending edit of the same line.
   - docs/track-and-service.md:1612: "Saved in `LOS1`" becomes "Saved in the runs (`LRS1`, a pinned stop); `LOS1` is read from older saves."
   - docs/track-and-service.md:1636-1637: "saved by dense node id in `LPF2` after `LSS1`; legacy `LPF1` stays decoded" becomes "saved as the run stop's platform in `LRS1`; `LPF2` and `LPF1` are read from older saves".
   - DECISIONS.md, one line under "Saves and performance" (:451): "2026-12-xx (T-5678): New saves keep a line's one-way stops, stand-ins and platform picks in `LRS1` only. `LOS1`, `LPF2` and the per-stop picks are written back only for an older save not yet loaded (frame conversion). There is no level bump: each per-stop count stays 1, so builds since level 72 read the save the same way."
   - notes/T-5678.md with the Deletes block below.

## Readers, from a search (owner of each)
- **The old blocks' source in `encode`, after this landing.**
  - Owner: `load_table`. `decode` fills it, `migrate_runs` takes it (migrate_runs.rs:177), and the load's axis turn flips it.
  - In the t5677 tree:
    - decode.rs:115-116 (picks), :471 (`LOS1`), :792 (`LPF1`), :1123 and :1127 (`LPF2` filter and push)
    - encode.rs:17-19 (`stop_copies`, which becomes `saved_stops`), with callers :116, :462 and :1132
    - world/ops.rs:139 (`Turned::stored_line`)
    - net.rs:1286 (the field), net/store.rs:118 (its default)
  - Tests:
    - save/tests.rs:232, :240, :1116, :1177, :1193, :1195, :1261, :1361-1362, :1423, :1486-1487, :1511, :2234, :2251, :2272, :2281
    - runs_tests.rs:318-319, :348-349, :357
    - plats_tests.rs:114
- **The views lose their last save reader**, encode.rs:19.
  - Owner, until T-5680: the runs, through `sync_views` (net/edit.rs:414-420) and `refresh_line_views` (runs.rs:857-870).
  - Readers, unchanged:
    - `line_picks`: net/paths.rs:478, :483, :620; perdir.rs:913; wasm/links.rs:1261; wasm/onetrack.rs:216
    - `line_ones` and `line_plats`: legacy.rs:289; platgoal.rs:264, :286; world/ops.rs:63, :80; migrate_runs.rs:188
    - the two ways in that most callers use: `line_rules` (net/store.rs:984) and `line_data` (net/store.rs:632-634)
- **The blocks in a save's bytes.**
  - Reader: `decode`, kept for older saves: per-stop picks (decode.rs:98-116), `LOS1` (:462), `LPF1` (:783), `LPF2` (:1100). `LRS1` is read at :1216.
  - Users of save bytes:
    - wasm/saves.rs:101 (`load`), :221 (`convert_save_frame`), :228 (`save_unread`)
    - wasm/saves.rs:238, :258, :271 (points and stations; they read no stops)
    - save/frame.rs:14-25 and :164
    - wasm/copy.rs:141 and :153 (`clip_check` and `paste`). A paste reads `d.runs`, that is `LRS1` (copy.rs:355-364). Its decoded views are already empty since T-5677, so a paste is unchanged.
    - bin/realsave.rs:524, :553; bench.rs:387
  - None of these read them:
    - the app: a search for `LOS1`/`LPF2` finds no app file
    - shonei-server: no block tags at all
    - checks/t1826-saves.mjs: hashes slots, doesn't parse blocks
- **The writer of the save itself.**
  - Owner: `encode_as`, through `encode` (encode.rs:38), `encode_with_auto` (wasm/saves.rs:324, the player's save, and copy.rs:118 for a clip), and `convert_frame`.

## Deletes
symbols: stop_copies
net lines: <= 0   (non-test source)

(`stop_copies` exists only once T-5677 lands. If it lands under another name, list that name instead.)

## What the player will see
Nothing. A save made from now on is a few bytes smaller for each line with a stand-in, a platform pick or a one-way stop, and loads exactly as before, because the runs block already held all of it. Older saves still load with their one-way stops, stand-ins and platform picks, including ones that go through the map-frame conversion first (T-5677). There is no new text and no changelog item.

## Edit time
- `encode` runs only on a save, a clip and a frame conversion. It does a little less work: a table lookup per line instead of reading the views.
- Nothing runs per edit or preview.
- No whole-world scan is added inside a loop over stops, pairs or lines, and no cache is skipped.
- `older_save` is test-only.

## Derived state
- None new.
- This removes the save's dependence on derived state. A new save's stop facts are now only stored data: the runs, the line record's stops and its stored return.
- The views stay derived in memory until T-5680. Their owner is `sync_views`/`refresh_line_views`.

## Production files
- **Code:** save/encode.rs; save.rs (docs only).
- **Tests:** wasm/tests/util.rs; save/tests.rs; wasm/plats_tests.rs; wasm/exact_tests.rs; wasm/mend_tests.rs.
- **Docs:** docs/architecture.md; docs/track-and-service.md; DECISIONS.md; notes/T-5678.md.
- **Read only:** save/decode.rs, save/migrate_runs.rs, save/frame.rs, world/load.rs, wasm/saves.rs, wasm/copy.rs.
- **Overlap with open trees:** t5900 and t5901 edit the same two docs, but not near these lines (their hunks are architecture.md :487-560 and track-and-service.md :1228-1391 and :2506). No tree touches save/, the test files or util.rs. The landing comes after T-5677.

## Done command, tests, fixtures
- **Worker (Neon):**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`. This is the byte round trip on NYC and Tallinn.
  - `node trainworld/checks/deletes.mjs trainworld/notes/T-5678.md`
  - `node trainworld/checks/line-limit.mjs`
  - `node trainworld/checks/gates.mjs --change refactor`
- **At landing (orchestrator):** `node trainworld/checks/t1826-saves.mjs`, which needs a WASM build.
  - No NYC figure diff. No load step or route changes, so trip figures can't move.
- **Expected to pass unchanged:**
  - save/tests.rs: :495-521, :817, :867, :1147-1157 (its "no `LPF2`" is still true), t5395 :1280-1430 and :1476-1516 (both set the table by hand), :1600, :1619, :1633, :1771
  - exact_tests.rs:176-194 and :1112-1129
  - mend_tests.rs:96-117 `t5533`: `LOS1` is no longer written, and that migrate path ignores the table's one-way stops anyway
  - runs_tests.rs:313-363
  - frame_tests.rs, spacing.rs and stations.rs tests, and realsave's test: their runs travel in `LRS1`
- **Fixtures:**
  - `standin_plat_scene()` (save/tests.rs, T-5677)
  - `scenes::double_line()` (wasm/tests/scenes.rs:115) with `one_way_stop` (wasm/lines.rs:455)
  - `stand_in_of`, `plat_of`, `ones_at` (wasm/tests/util.rs:90, :102, :107)
  - `load_real` (mend_tests.rs:331)
- **Stop rules:**
  - If the real-save round trip differs outside the line record, `LOS1`, `LPF2` and `LRS1`, report the offset and the block, and hand back. Don't chase it.
  - If a shape doesn't reproduce in 2 runs, stop and report the shape needed.
- **Budget:** "Trip figures, sim", without `--full`.

## Estimate and builder
- **Similar finished work, launch to landing:**
  - T-5676 load pass: 53 min (launches.jsonl:514, landings.jsonl:334)
  - T-5668 load fill: 53 min (:436, :272)
  - T-5679 test-only move across 15 files: 70 min (:319, :183)
- **Fixture time:** T-5677 logged four reruns, all on fixtures. `older_save` takes that guesswork away.
- **T-5678:** about 10 source lines, a 15-line helper, 10 test edits, one new test, 4 doc lines. **50-60 min, Gemini Neon** (her 12-08 default for track rework). One run. Every command above is in Neon's allowlist.

## On the edge
- **The per-stop picks field stays as one constant byte per stop.** Dropping it needs a body-level bump and another decode branch, for nothing a player would see. Leave it until a bump happens for another reason.
- **No save-level bump.** A save from this build opened in a dev build from before T-5677 loads with an empty stand-in copy (`line_picks`) until the line is edited. Such builds exist only on dev trees and 8800; published builds are below level 72 and refuse the save. Not worth a bump.
- **`line_back.stops` is a second stored copy of run 1's stop nodes.** Folding it into the runs is a format change for after T-5680, not part of "the copies".
- **For T-5677's reviewer:** in its tree, plats_tests.rs:173 and :178 read `back.line_plats(l)` straight after a decode. Since a decode no longer fills the views, the length half of those asserts passes whatever happens. This plan moves them to the table.

No question for Anita.

edit time ok
derived state: none new
visible: nothing (saves a few bytes smaller)
VERDICT: simplest
