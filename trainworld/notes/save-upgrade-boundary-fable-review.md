# Review: `trainworld/notes/save-upgrade-boundary-design.md` against `sim/src/track/save/`

The inventory in the note is accurate, but the design as written would break loading for a common kind of old save. It also raises no questions for Anita, though two of her calls decide its scope. Read-only review: nothing edited, nothing run.

## What holds up

- **Line references.** I spot-checked about 40 of the note's `decode.rs`, `encode.rs`, `load.rs` and `saves.rs` references against master and found none wrong. Read-only blocks, the four end-of-decode fix-ups, the shared parsers (LBS1/LBS2 at `decode.rs:172-176`, LFR1-3 at `:264`, LTE1/LTE2 at `:1176`) and the test-only old writers are all as described.
- **State stays on `Network`.** `convert_frame` decodes and encodes with no load in between (`save/frame.rs:15-25,164`), and the encoder reads the markers.
- **The two decode hooks.** `pin_old_buses` must run before `refresh_slots` (`decode.rs:1781` then `:1791`), and the fix-ups must stay in decode because paste decodes without loading (`wasm/copy.rs:141,153`).
- **Leaving the world pass bodies in place.** `lay_old_loops`, `lay_old_passing`, `merge_old_stations` and `init_legacy_spreads` lean on private helpers of their own modules (`apply_rerouted`, `loop_splits`, `passing_ops`). Moving only the triggers is the right call.

## Problems

**1. The head rule misses the saves that most need upgrading (load regression if built as written).**
- The note creates `Pending` only when the body level is below 12 or the save is TWT4-6, and says it is `None` otherwise.
- Every level gate is on the game header level, not the body level: `OLD_STATION_WAYS` 18, `OLD_BUILDING_NAMES` 23, `OLD_BOUND_NAMES` 26, `OLD_BUS_ROWS` 28, `OLD_NODE_STATIONS` 47, `OLD_TURNBACKS` 63, `ENDS_LEVEL` 73 (`save.rs:319-341`). Body level 12 arrived at header level 58 (`save.rs:305`).
- Case A: a body-12 save at header level 58-71. These need turnbacks, stored ends, `migrate_runs`, and possibly spreads. The T-5484 design says every published build is older than level 72, so this may be every player's save when 0.5 ships.
- Case B: an old save in a non-Mercator frame. The app converts it first (`clockSaveOpen.ts:318-321`), which rewrites it as TWT7 body 12, then loads it at its original header level (`:337`). It takes the "current" head path yet needs `merge_old_stations`, `pin_station_runs` and `pin_old_buses`.
- Dropping `merge` from `TrackWorld::loaded` "since `Pending` carries the level" would then skip the station merge for case B.
- `Pending` has to be created from the header level and from missing blocks (LBN1, LSS1, LRS1), which are only known at the end of decode. The note does not say this.

**2. The stated rule contradicts item 5.**
- The rule says a save is current if `encode_as` can write it.
- The encoder can write the "unknown" markers: picks count 0 for a due line (`encode.rs:119-123`), no LBN1 (`:737`), no LSS1 (`:1122`).
- Item 5 lists only `:737` and `:1122` and misses `:119`.
- The rule needs to be "what encode writes for a loaded world".

**3. "None for every current save" changes behaviour for more passes than the note names.**
- Section 3 flags only `migrate_runs` and `bump_tram_dwell` as ungated. Also ungated:
  - `lay_old_loops` and `lay_old_passing` run on every load (`load.rs:54-58`). They are gated on network state (`wants_loop` at `loops.rs:32`, the `PASSING` bit at `passing.rs:474`), not save age. A loop refused on one load is retried on the next.
  - `loaded_crossovers.clear()` (`load.rs:40`) and `tidy_network` (`saves.rs:96`) run every time.
- `saves.rs:127-128` runs a second `reload_with(false, true)` after `pin_station_runs`, and the comment says that reload lays the loop. If `Pending` is consumed on the first reload, that stops happening. The note never says when `Pending` is cleared.

**4. "Existing tests must still pass unchanged" cannot be true.**
- Tests write and assert the fields being replaced: `save/tests.rs:114, 202-204, 233, 949, 959, 1316-1317, 1386, 1447, 1680, 1898`; `wasm/bundle_tests.rs:35-37, 169`; `wasm/spread_tests.rs:2234-2279`; `wasm/crossover_tests.rs:23`.
- `legacy_merge_tests.rs:58` calls `TrackWorld::loaded(net, true)`, the signature the note changes, and the note lists that test as unchanged.
- `bin/realsave.rs:116, 521, 825` set `bundles_known` and `picks_due` directly and are not mentioned.

**5. `migrate_runs.rs` is not all old-save-only.**
- `derive_run_exact_stops` (`migrate_runs.rs:10`) is called from live code at `perdir.rs:1118` and `:1182` (`back_to_keep`, `back_run`).
- It would need to stay `pub(crate)` outside `upgrade/`, or move back to where it came from.

**6. `take_blocks` loosens block order.**
- Today blocks are read in one fixed order. An old tag in the wrong place stops the decoder, and the leftover bytes make the game refuse the save as newer (`decode.rs:1286`, `save_unread`).
- A call that reads "any old-only tag at the read position" before every current block would accept those bytes.
- To keep today's behaviour each call must accept only the tags valid at that position, so the old positions stay written down in `decode.rs` after all.
- The cross-block locals also need a named home: `ltw1_twins` (`:392` to `:1112`), `manual` (`:340` to `:1267`), and `dead_node`, which old LXS2 (`:1154`) shares with current LRS1 (`:1241`).

**7. The line estimate looks low.**
- `read_body` is about 280 lines (`decode.rs:1415-1694`) with around 15 level checks spread through it. A frozen copy of it plus the line record and `path_in` is roughly 350 lines before the block copies.
- I'd expect about +350 to +450 net, not +150 to +250.
- It is also a second hand-kept copy of a format, which the project's "one copy per rule" works against.
- New names must avoid `old_`, `legacy_` and `compat_` prefixes, which `checks/deletes.mjs` flags.

## Timing

- "After T-5476 and T-5484" is the right direction, but TASKS.md has T-5472 between them (`TASKS.md:631-645`: T-5476, then T-5472, then T-5484).
- T-5472 stage 2 deletes the derived return. Item 6 places its two hooks around `keep_backs` because `migrate_runs` reads `back_run`, so that anchor may be gone by then.
- T-5484 deletes `keep_old_picks`, `picks_due` and `keep_plats`, which the note still puts in `Pending` and `after_derive`.
- T-5476 adds decode-time changes to the LTW readers (rescaling counts, deleting twin slots; `notes/T-5476.md:81`). Deleting line slots mid-stream would shift later blocks that index by line, so that part has to wait for `finish_decode`.
- Sections 1 and 2 of the note will need re-deriving at build time. They are a sketch, not a spec.

## For Anita (the note raises none of these)

1. **T-5484 question 2 is unanswered and decides the size of this work.** Under option B, `migrate_runs.rs` becomes a stub and decode only skips old blocks, so much of the boundary has nothing to hold. I'd wait for her answer before designing further.
2. **Should there be a floor for old saves?** Her principle is that old saves loading is a nicety with no real migration effort, and there is precedent (`isRetiredTrackFormat`, `clockSaveOpen.ts:312`). Stopping TWT4-6 and level 47 or lower from opening would delete `read_old_body`, the station merge and several passes outright, instead of relocating them. The note mentions a "separate tool" in one clause and never asks.
3. **Is a refactor that adds lines and deletes nothing wanted before 0.5?** A big task's design waits for her word, and this note has no task id.

## Verdicts

VERDICT (inventory of old-save code and line references): PASS
VERDICT (scope: byte readers into `save/upgrade/`): FAIL — the head rule keys on body level, so body-12 saves below the current header level and frame-converted old saves get no `Pending`
VERDICT (triggers move, world pass bodies stay): PASS — with the condition that `lay_old_loops`, `lay_old_passing` and the second reload at `saves.rs:128` keep running as today
VERDICT (no-behaviour-change proof): FAIL — the "tests unchanged" claim is false, three ungated passes are missed, and `take_blocks` loosens block order
VERDICT (timing after T-5476/T-5484): PASS — direction is right, but it must name T-5472 and be re-derived after T-5484
VERDICT (open questions for Anita): FAIL — none raised; T-5484 option A or B and an old-save floor both decide the scope
VERDICT: FAIL — not ready to build or to send to Anita as is; fix how `Pending` is created, correct the test and line claims, and put the three questions to her first

Benchmark runs: 0. Game checks: 0 minutes.
