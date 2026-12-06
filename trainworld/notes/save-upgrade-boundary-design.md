I couldn't write this to a file: this session has no write tool, and the brief says read-only. So the design is below.

# Design: one upgrade boundary for old saves (`sim/src/track/save/upgrade/`)

**The rule.** A save counts as current if the encoder (`encode_as(.., old=false, BODY_LEVEL)`) can still write it. Any part of the decoder that the encoder can no longer produce is upgrade code and moves to `save/upgrade/`. Applying this rule by checking the encoder, instead of keeping a fixed list, means the boundary stays right as T-5476 and T-5484 retire more blocks.

### 1. Current format vs old-save-only code, checked against master

**Old-save-only byte readers** (the encoder never writes these):
- **TWT4-6 body:** `decode.rs:61-68` decides between the old and current body. The old body is read by `read_old_body` (`decode.rs:1320-1379`), plus the non-span branch of `path_in` (`decode.rs:1405-1406`). The matching writers are test-only: `encode.rs:50-53` and `old_body` at `encode.rs:1286-1323`.
- **TWT7 body levels 1-11 inside `read_body`:**
  - fifths `:1422`, records `:1438`/`:1483-1497`, purpose `:1509`
  - joins `:1538`/`:1613-1617`, links `:1552-1563`, planned/held/set `:1575-1579`, offset `:1595`
  - In the line record: spans (body level 2 or more, `:69`/`:120`) and picks (body level 3 or more, `:70`/`:100-117`).
- **Blocks that are only read:**
  - LBS1 `:173`, LFR1/LFR2 `:264-287`, LMN1 `:341-347`, LTW1 `:392-421`
  - LBO1 `:614-630`, LPF1 `:786-800`, LXS2 `:1138-1174`, LTE1 (`windowed=false` at `:1176`)
  - After T-5484 these join them: LOS1 `:466-482`, LPF2 `:1104-1137`, and the per-stop picks.
  - After T-5476: LTW2 `:1020-1077`.
- **Fix-ups that run at the end of decode:** `fold_manual` `:1267-1269`, `bump_tram_dwell` `:1270` (runs on every decode, with no version check), `fold_links` `:1272-1280`, `pin_old_bundle_ways` `:1281-1285`.

**Old-save state that decode leaves on `Network` for the load to use:** `bundles_known` (`:72`), `spreads_known` (`:74`), `ends_known` (`:75`), `picks_due` (`:116`) and `loaded_crossovers` (`:1375`, `:1649`). After T-5484 the load-only stops table also goes here.

**Passes that run in the world after loading:**
- `world/load.rs:36-42`: `find_bundles`, then the crossovers are cleared, then `keep_old_picks`.
- `world/load.rs:49-58`: `migrate_runs`, `merge_old_stations`, `lay_old_loops`, `lay_old_passing`.
- `world/load.rs:62-67`: `init_legacy_spreads`, `store_all_ends`.
- `wasm/saves.rs:96-134`: `tidy_network`, then the passes gated on old save levels (building names, node stations, bound names, station ways, turnbacks).

**Rest of the files:**
- `legacy.rs`: all old-save-only, except `lay_bundles`, which `bin/realsave.rs:540` also calls.
- `migrate_runs.rs`: all old-save-only.
- `frame.rs`: a general tool (realsave, demand_mem, about 15 tests). In the game it only runs on non-Mercator saves (`clockSaveOpen.ts:318-322`; the new-game frame is `merc`, `registry.json:5`), and only its `find_bundles` step (`:16-23`) is upgrade code.

**Current format:** everything else. That is body level 12, the line record, and the blocks the encoder writes, ending with LBN1, LSS1, LTE2 and LRS1.

### 2. The boundary

```
save/decode.rs           body level 12 + current line record + current blocks only
save/upgrade/mod.rs      `Pending` record, `read_head()`, `take_blocks()`, `finish_decode()`, `after_derive()`, `after_backs()`
save/upgrade/body.rs     read_old_body + frozen copies of read_body (levels 1-11) and the line record (body < 3)
save/upgrade/blocks.rs   frozen readers for the read-only blocks (each about 10-40 lines)
save/upgrade/runs.rs     migrate_runs.rs, moved (after T-5484 it reads Pending's stops table)
save/upgrade/bundles.rs  find_bundles/twins/Parity (legacy.rs:24-213); lay_bundles stays pub(crate)
save/upgrade/merge.rs    station_merge_within/merge_ops/line_pins (legacy.rs:215-511)
```

1. **Head.** `decode_read_at` reads the body level. If it is below 12, or the save is TWT4-6, it calls `upgrade::read_head(bytes, &mut r) -> (Network, Ctx, Pending)`, which reads the body and the line record. Otherwise it calls the current readers. Either way the reading position then continues into the one current block reader.
2. **Blocks.** Before each current block check, the decoder calls `pending.take_blocks(&mut r, &mut net)`. That call reads any old-only tags sitting at the read position. Each old block is therefore read at the same place in the stream as today, so effects happen in the same order, and `decode.rs` names no old tag.
3. **Frozen copies on purpose.** LBS1, LFR1/2 and LTE1 currently share a parser with LBS2, LFR3 and LTE2. Sharing ties old formats to how the current parsers change; LTE2 will change with T-5489. Frozen copies cost about 120 lines but cut that tie.
4. **Hooks that have to stay in decode.rs**, because moving them changes results:
   - `pending.after_rows(&mut net)` inside LPD1, before `refresh_slots` (`:1781` then `:1791`). Pinning bus rows changes which slots `slot_worked`, and that decides which saved phases are kept. The same hook goes in LHR1 (`:499`).
   - `pending.finish_decode(&mut net)` at the end, for the four fix-ups. These must stay in decode because `copy.rs:141,153` (pasting a clip) decodes without loading.
5. **One state field.** `Network` gets `pending: Option<Box<Pending>>`. It replaces `bundles_known`, `spreads_known`, `ends_known`, `picks_due`, `loaded_crossovers` and the T-5484 table, and it is `None` for every current save. The state can't leave `Network`: `encode` has to keep the "unknown" markers through a decode and encode with no load in between. `convert_frame`, which is the in-game path for old frames, relies on this. Today `encode.rs:737` and `:1122` read the flags; after the change they read `net.pending`. If the state lived outside `Network`, an old-frame save would lose its spread recompute.
6. **Load.** Today `reload_with` runs passes for old saves in between current steps. It gets two calls instead: `upgrade::after_derive` at `:36-42` and `upgrade::after_backs` at `:49-67`. These come before and after `keep_backs`, because `migrate_runs` reads `back_run`. `TrackApi::load`'s level-gated block (`saves.rs:115-134`) becomes `upgrade::after_load(api, level)`. `TrackWorld::loaded(net, merge)` drops `merge`, since `Pending` carries the level.
7. **What doesn't move** (moving it would be sideways churn):
   - The bodies of `lay_old_loops`, `lay_old_passing`, `lay_old_turnbacks`, `init_legacy_spreads`, `store_all_ends`, `pin_station_runs` and `merge_old_stations` stay where their private helpers are. Only the triggers move. Moving the bodies would widen dozens of private items to `pub(crate)` for no gain in readability.
   - `frame.rs` stays where it is.
   - `spread.rs:724` and `:1372` keep reading a one-line `net.spreads_due()`. Removing that read would mean passing a mode through `derive`.

### 3. Proving there is no behaviour change

There is one behaviour risk. `migrate_runs` runs on every reload today (`load.rs:49`), not only on load, and it has no flag guarding it. While the move is made, put a debug assertion there that it derives nothing on a reload that isn't a load, and run the full suite. If it ever does derive something, it is repairing current saves: it stays in `reload_with` under a name for what it does. The same goes for `bump_tram_dwell`.

**Existing tests that must still pass unchanged:**
- `save/tests.rs`, by line:
  - `:75` manual fold, `:121` fifths, `:166` TWT4-6 to TWT7 round trip, `:193` old crossovers through a frame conversion
  - `:222` picks, `:251` unread fields, `:357/365/377` unknown blocks, `:387/405/415` flag bits, `:448` block list and level
  - `:562` level 42, `:732` LBO1, `:770/886` LTW2, `:931` LSS1 old load, `:1094` LPF1 to LPF2, `:1223` LTW1 with LPF2
  - `:1305` convert_frame keeps blocks, `:1543` LXS2, `:1703` LTE1/LTE2, `:1867` saves from before stored ends
- Elsewhere:
  - `frame_tests.rs:94-147`, `wasm/conns_tests.rs:119,154` (level 7), `wasm/bundle_ways_tests.rs:201,235` (level 9)
  - `wasm/bundle_tests.rs:172-182` (twins scan equals grid), `runs_tests.rs:330-341,452`, `wasm/exact_tests.rs:1256-1266`
  - `legacy_merge_tests.rs:230` (four real saves, `T-007-real-nyc` among them), and `merc_tests.rs:336` (`T308_SAVE`, run on request)

**One new test is needed: a byte-for-byte golden check of the whole load.**
- Inputs:
  - real saves: `trainworld/T-007-real-nyc.save`, `artifacts/trainworld/tallinn-repro-day77.save`, and the three in `notes/T-3444-design/saves/`
  - synthetic: `encode_old` in 3 frames x 2 running sides, `encode_level7`, `encode_level9`, and `strip_lrs1(sample())`
- For each input, extract the network bytes (`checks/save_net.py`), run `TrackApi::load` at the save's header level, and record:
  - a hash of `encode(net)`
  - the result of every line's `check_line`
  - `save_unread`
- Capture the record on the commit before the move and compare it after. Parity means identical bytes, not "within 1%".
- The app side is covered by `checks/t1826-saves.mjs`, one run.

### Honest accounting

- **Lines:** `decode.rs` drops from 1,856 to about 1,250. That is free of old-format code, but not short: 65 blocks is a big format. The audit's split into per-block functions is a separate job. `upgrade/` comes to about 1,050. Net change is **+150 to +250 lines** (the frozen body and parser copies). This buys readability, not deletion. The audit's −2.3k is only possible by converting old saves with a separate tool.
- **Where the value is:** the head split, the old-only blocks, `Pending` and the two triggers. Moving `legacy.rs` and `migrate_runs.rs` is a plain relocation: cheap, and it gives old-save code one home.
- **Timing:** do this after T-5476 and T-5484. Both retire more blocks (LTW2, LOS1, LPF2, picks), and doing it earlier would mean moving the same code twice.

VERDICT (byte readers and Pending into save/upgrade/): PASS
VERDICT (moving the bodies of the world passes): FAIL — sideways churn; move only the triggers
VERDICT (decode.rs "short"): FAIL — about 1,250 lines remain; free of old-format code, not short
VERDICT: PASS — the boundary is worth building as scoped, after T-5476 and T-5484, proved by a byte-for-byte golden check of the whole load

Read-only design: no files edited, no commands run, 0 benchmark runs, 0 minutes of game checks.
