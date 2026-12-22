**Fields (`lc`, `ls`, `lsl`)**
- `lc` (`inLoadChanges`, [survey-1222.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7363/survey-1222.mjs#L454), [L687](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7363/survey-1222.mjs#L687)): `TrackApi::load_changes` kind `0` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L448-L453)), set in `record_stopped` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L110-L118)) for lines that passed `running_before_repairs()` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L101-L108)) right after `TrackWorld::opened` and ended not running.
- `ls` (`inLoadStopped`, [survey-1222.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7363/survey-1222.mjs#L466), [L688](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7363/survey-1222.mjs#L688)): `TrackApi::load_stopped` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L470-L472)), subset of `lc` whose final `check_line` error is `NoWayBack` or `NoLapBack`.
- `lsl` (`inLoadStoppedLinks`, [survey-1222.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7363/survey-1222.mjs#L467), [L689](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7363/survey-1222.mjs#L689)): `TrackApi::load_stopped_links` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L474-L476)), set in `record_stopped` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L114-L116)), subset of `lc` also in `link_broken` (`drop_cross_pairs`, `has_auto_off_track_step`, or `settle_old_joins`, [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L316-L330), [L370-L378](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L370-L378)).

**What a 0.4 save (`level < 48`, `TWT6`) stores**
- No `running` flag ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L1)) and no per-line riders. `TWT6` ([decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L76-L130)) stores `tph`, `trains` (kept even on broken lines, [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L21-L22), so not proof of running), `stops`, and `path` (empty or `path_gone` proves broken; non-empty built `path`+`stops` shows runnable).
- The JSON header stores `lineDays` (`[day, fares, running cost]` per line, [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L133-L135)), which directly proves recent running when present and non-zero, but [survey-1222.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7363/survey-1222.mjs#L634-L647) did not extract `lineDays` or raw `TWT6` fields.

**1. Counts for the 93 pre-existing stopped lines (`ran in 0.4 / already stopped in 0.4 / can't tell`)**
- **All 93 (20 saves)**: **45 / 0 / 48** (Local 8 saves: **11 / 0 / 11**; Community 12 saves: **34 / 0 / 37**).
  - All 45 `lc=true` lines passed `running_before_repairs()` (built stops & track, valid 0.4 path), so they ran in 0.4.
  - All 48 `lc=false` lines (30 `StopsOffPath`, 14 `NoWayBack`, 4 `LinePath`; none `<2` stops) are **can't tell** from the survey JSONs: `running_before_repairs()` runs *after* `TrackWorld::opened()` and misses lines broken by `derive`/`migrate_runs` or `StopsOffPath` (`old_move=false`, [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L77)); e.g. 12 of `C15`'s 24 even ran on 12-21 ([T-7363.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7363.md#L55)).
- **By save** (`ran/stopped/can't tell`):
  - Local: `S10` 2/0/0, `S19` 1/0/3, `S20` 0/0/1, `S21` 1/0/1, `S23` 2/0/0, `S29` 2/0/0, `S35` 2/0/6, `S36` 1/0/0.
  - Community: `C02` 1/0/0, `C03` 3/0/0, `C06` 2/0/0, `C09` 0/0/1, `C10` 1/0/0, `C13` 0/0/1, `C14` 7/0/4, `C15` 10/0/14, `C19` 7/0/1, `C20` 1/0/0, `C21` 0/0/2, `C22` 2/0/14.

**2. Three commonest reasons among the 45 that ran (first→last stop `[lat, lon]`)**
1. **No return cycle (`NoWayBack` 23 + `NoLapBack` 2 = 25, `lc=true ls=true`)**:
   - `S21` L33 (`[52.30201, 4.53824]` loop); `C14` L53 (`[40.76416, 29.87665]` → `[40.78369, 29.96254]`).
2. **Dropped off-track links (`LinePath`, 12, `lc=true lsl=true`)**:
   - `S19` L10 (`[48.20569, 16.385]` → `[48.11634, 16.61561]`); `C06` L250 (`[34.98553, 135.75828]` → `[34.43587, 135.24366]`).
3. **Other `LinePath` after repairs (7, `lc=true lsl=false`)**:
   - `S10` L11 (`[44.7937, 20.45317]` → `[44.40065, 19.12235]`); `C22` L118 (`[22.48096, 113.99604]` → `[22.44352, 114.03762]`).
   - *(4th: `StopsOffPath` `lc=true`, 1 line: `C15` L97.)*

**3. Rule already in code vs player's hand**
- **Need a player's hand (37 of 45)**: the 25 `NoWayBack`/`NoLapBack` (0.4 in-place platform turns or unclosed one-way loops like `C15` L23/L24 where `mend_old_cycles` already tried and failed to lay turnbacks) and the 12 `lsl=true` `LinePath` (0.4 hidden cross-track jumps where `mend_old_cycles` could not fit real crossovers without breaking neighbours).
- **Could load running by existing rules (up to 8 of 45, plus whichever of the 48 `lc=false` ran in 0.4)**: `C15` L97 (`StopsOffPath`, `lc=true` — `settle_lines` skips `stops_off_path` reroute while `cycle_lenient`, [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L430)) and part of the 7 `lc=true lsl=false` `LinePath` (e.g. `S10` L11/L12 lvl 18 `pin_station_runs`/`reroute_against_ways`; `C15` L128, `C22` L118 on split singles), plus `lc=false` `StopsOffPath`/`NoWayBack` lines broken by split-single ways or `autofill_in` (not unbuilt/empty-path lines).

**4. Unsettled & the one probe**
- **Unsettled**: which of the **48 `lc=false` lines** actually ran in 0.4 vs were already broken/unbuilt, and which of the 7 `lc=true lsl=false` `LinePath` hit a hard 0.5 limit (`shunt_short`, etc.).
- **One probe**: read the 20 raw `.save` files to dump each stopped line's header `lineDays` (non-zero fares/running cost = ran in 0.4) and pre-`opened()` `TWT6` `decode_at` state (`path.len()`, `path_gone`, `built` on all stops/path edges, and `check_line` before vs after `opened()`).
