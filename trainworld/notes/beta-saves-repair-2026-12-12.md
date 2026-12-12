# Beta saves and lines kept running (read only, 2026-12-12, master after T-6332)

## (1) Lines running, before and now (rail lines only)

| Set | Rail lines | Running before today | Running now | Source |
|---|---:|---:|---:|---|
| Real network starts (41) | 1,838 | 9 (0.5%) | 1,714 (93.3%) | T-6330, T-6335; measured before T-6299/T-6332 landed, not re-counted since |
| Korea day-1737 | 159 | 80 (50%, 79 stopped) | about 153 (96%) | T-6243 79 -> T-6253 64 -> T-6276 30 -> T-6299 13 -> T-6332 about 6 |
| Asahikawa day-324 | 163 | 64 (39%, 99 stopped) | 66 (40%, 97 stopped) | T-6299 step 6; 163 = digest count in scratch/t6282/master-test.log |
| day-212 | 44 | 22 (50%) | 22 (50%) | T-6299 step 6; total from T-6179 |
| Melbourne (noyaxae) | not recorded | | | T-6337 |

- Korea "about 6" is inferred, not a measured list: T-6299's 13 = groups A, C, D and lines 6, 14 (korea-lines note);
  T-6332 mended 76, 78, 79, 117 and rings 125, 151, 152 (ARCHIVE). Likely left: 6, 9, 14, 23, 87, 141. t6337 will say.
- Asahikawa: T-6282-diagnosis says 102 lines are saved broken in the file, so many of its 97 may have been stopped in
  the player's own 0.4 game. Whether they ran in 0.4 is not recorded. day-212: T-6179 (12-11) counted 15 stopped, now
  22; probably a different count (mend failures only), worth a look in T-6337.
- Real starts: the beta target (>99%) needs 1,820; 124 off (99 no way back, 25 broken path, T-6336). T-6299 may have
  added some of the 99; no re-count. All sets together: about 1,955 of 2,204 (89%), mostly the real starts.

## (2) What a 0.5 beta save gets on load

- The published beta (96ab62b68) writes save level 90 and no LLT1 block. Header level reaches `set_load_level` via
  clockSaveOpen.ts:339 -> clockGround.ts:720.
- Level-keyed repairs (OLD_CYCLES 73, LOOPS_LEVEL 80, FAN_TRACK_LEVEL 90, old stations/passing bits) all skip level 90.
- Runs on every load: the run-1 fill in `TrackWorld::reload_with` (world/load.rs, T-6332), route repairs
  (`reroute_against_ways`, `stop_every_pass`).
- Beta-only, once (wasm/saves.rs:203): level > 73 and no saved placer -> every line saved stopped with NoWayBack goes
  through `mend_old_cycles`: return filled, crossover searched and laid free, else T-6299's legacy turnback
  (`legacy_trials` has no level key). Not reported in `load_stopped` (filtered out as `beta`).
- Not covered for beta saves: rings stopped NoLapBack (T-6332's One way step only sees lines in the mend list, and the
  beta list takes NoWayBack only); LinePath lines; station shapes (beta's 20 m passing spreads load as laid; T-6323 helps
  only through the mend). `retry_legacy` is not called by the app yet (T-6300) and covers only lines already running.
- Once re-saved in 0.5.0.1, LLT1 is stamped and the beta list is empty on every later load. A placer bump re-tries only
  lines with legacy ends. So stopped lines in a 0.5.0.1 save are never re-tried, even after T-6323/T-6333 land.

## Smallest change

- saves.rs:203: `saved_placer.is_none()` -> `saved_placer.map_or(true, |v| v < PLACER_VERSION)`, and bump PLACER_VERSION
  when T-6323/T-6333 land. Each improvement re-tries every stopped NoWayBack line once; repeat loads cost nothing.
  Optionally add NoLapBack to the filter so beta rings get R76 (a rules call: E26 keeps them broken in play).
- Literal "every load" (drop the condition): about 1-2.5 s native per stopped line on every load (T-6252/T-6335; day-324
  mend 19.7 s), lays free track on lines the player may have left stopped on purpose, and works against T-6324.
