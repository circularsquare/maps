**Test review, 2026-12-16 (read-only: nothing edited or run, no plan file written; counts are from grep and hand tallies, good to about 10%)**

**Short answer**
1. The sim has 2,586 Rust tests (69 ignored): 2,241 under track, 315 demand, 30 other. The app has 33 Node test files, and `checks/` has about 205 scripts.
2. The 106 rule rows name about 260 tests by name, a median of 2 per row. So the suite of 2-5 tests per rule already exists inside the current one.
3. About 1,980 track tests are named by no row. Counting every test in a file that a row cites whole, about 1,460 still are.
4. Of 69 tests I read in the 8 biggest track files, 32% check a rule the player would notice, 46% pin an internal detail, 17% repeat another test, 4% guard something that can't happen any more.
5. Her premise holds. A suite keyed to the rows is about 550-600 track tests, not 2,241, and the earlier "keep nearly all" answers do not hold up.

**Counts by area**
| Area | Tests |
|---|---|
| Track, stations, lines, edits (what the rule table covers) | about 1,705 |
| Service, capacity, boarding, buses, bridges, cost, timing (under track/, no rule table) | about 410 |
| Saves (`save/tests.rs` 63, `wasm/mend_tests.rs` 47, `legacy_merge_tests.rs` 8, `merc_tests.rs` 8) | 126 |
| Demand | 315 |
| Other (bins, diagram, frame) | 30 |

- 1,174 of the 2,241 track tests are named after a task (`t6554_...`). On 12-03 that was 590.
- Biggest files: `wasm/spread_tests.rs` 138, `tests.rs` 71, `save/tests.rs` 63, `wasm/offset_tests.rs` 59, `wasm/exact_tests.rs` 51.

**Rule rows against tests**
- 67 rows name 1-5 tests, and 15 rows name 6 or more (R13 names 16 plus a 39-test file, R90 12, E32 10, R36 10).
- 20 rows name only whole files. R16 points at `spread_tests.rs` (138 tests), and R27 at four files (78 tests).
- 4 rows name no Rust test (R4, R38, R39, R40: invariants or app tests).

**The sample (69 tests, hand-picked across 8 files, not random; shares good to about 10 points)**
| Kind | Sample | Share | Across 2,241 |
|---|---|---|---|
| (a) rule the player would notice | 22 | 32% | about 715 |
| (b) internal detail | 32 | 46% | about 1,040 |
| (c) repeat on another layout | 12 | 17% | about 390 |
| (d) can no longer happen | 3 | 4% | about 95 |

- **(b)**
  - `a_320_section_takes_16_trains_an_hour` (`tests.rs:2489`) divides two constants and calls no game code.
  - `t5171_draw_params_and_golden_vectors` (`offset_tests.rs:697`) pins 17 outputs of an internal easing function to 12 decimals.
  - `t6554_panel_short_piece_keeps_ten_m_spacing` (`spread_tests.rs:6602`) asserts a stored field equals 1200, and it is R90's named check.
  - `spread_tests.rs` reads network internals 816 times in 138 tests.
- **(c)**
  - Four `t5578_..._meets_at_every_end` tests (`offset_tests.rs:2532-2550`) are one helper called with four argument pairs.
  - `t6554_short_piece_...` and `t6554_panel_short_piece_...` build the same scene 127 lines apart.
- **(d)**
  - `t4826_a_level_7_link_folds_into_a_pair` (`conns_tests.rs:110`) and `t4910_legacy_lpf1_...` (`save/tests.rs:1172`) make "old saves" by editing today's network or bytes by hand.
  - Her 12-14 rule (old saves test only conversion) already rules this out. 23 test files still do it.
- Many (b) tests wrap a real claim in internal asserts, so the fix is often "keep the claim in the row's test", not a pure delete.

**What a row-keyed suite looks like**
- Rule tests: 106 rows at about 3 each, about 320 (260 exist).
- Invariants I1-I6 after every edit, plus the random-edit tests (`incremental_equals_global`, `invariants_tests.rs`): about 30.
- Saves: `held-saves.mjs`, about 10 real-save tests that caught bugs, and about 15 format tests (round trip, unknown block, newer save refused): about 25.
- Service, capacity, boarding, buses, bridges, cost: about 150 of today's 410, until those areas get rule rows of their own.
- End to end: `walk.mjs`, smoke, `edit_scans_real_nyc`, a few game checks: about 10.
- Total about 550-600 for track. Demand (315) was not sampled, so I make no claim there.

**What would be lost**
- Pins for single playtest layouts (Niigata, Paulstrasse, the day-107 saves). Her saves in the held set cover the ones that matter.
- Some early warning. The 12-15 survey found 30% of existing-test failures were real bugs, though 108 of those 166 came from five design-sized changes.
- Cover of old block decoders (LPF1, LXS2, level-7 links) wherever no held save contains that block. Check that per block before deleting; where none does, the decoder can go too.

**How to get there (delete by file, plant one fault per row to prove the kept test fails)**
- **L0, the gate:** `checks/track-rules.mjs` requires each row to name 1-5 tests by name, and a new track test must be named by a row or sit on a short non-row list. Without this the suite regrows.
- **L1, station curves:** move the roughly 60 row-named tests out of `spread_tests.rs` and `offset_tests.rs`, delete both files (about -135).
- **L2, joins and crossovers:** conns, lanes, crossover, trackflip, double, bundle_ways, stubturn, turns (about -170).
- **L3, lines and stops:** exact, plats, platpic, oneleg, stop_edit, stop_pass, vias, runs, balloon, route, answer, reach (about -250).
- **L4, saves:** cut `save/tests.rs` to format tests, move real-save tests to the held set, delete hand-made old saves and then `encode_old`, which only tests call.
- **L5:** the 410 service and capacity tests, after the decision below.

**Do the earlier answers hold up?**
- **12-03 audit (`notes/rust-test-trim-2026-12-03.md`):** it said the suite of about 1,570 could halve to 700-800 without losing an invariant. What landed was 16 ignored probes deleted and one fold that left the count at 1,561. The suite then grew 45% in 13 days.
- **12-14:** I found no written test-pruning answer of that date in `notes/` or `ARCHIVE.md`. The nearest is the 12-13 code-health note, which calls it "a strong test suite" and proposes no deletions.
- **12-15 survey (`notes/test-survey-2026-12-15.md`):**
  - Its rerun numbers look sound.
  - Its conclusion (delete 2, later 1, keep the rest) follows from its method: it looked only at the 140 tests that failed in a rerun, so it could not see tests that never fail and check no rule.
  - It kept tests as "the only check of a row" for three rows without counting that most tests are named by no row.
  - It did not mention the 12-03 finding.

12-15 survey, rerun counts: PASS
12-15 survey, conclusion to keep nearly all tests: FAIL
VERDICT: FAIL - redo simpler: tests keyed to rule rows (1-5 named per row, enforced by `checks/track-rules.mjs`), plus the invariants after every edit, plus the held saves; not one test per task case.

**For Anita**

Questions
- Go ahead with the row-keyed suite (about 550-600 track tests, landings L0-L5)? I would.
- L0 gate: cap each rule row at 5 named tests and refuse a new track test no row names? I would; it is what stops regrowth.
- The 410 service, capacity, boarding and bus tests have no rule table. Write about 20-30 rows for them first, or leave them as they are for now? I'd leave them until L1-L4 are in.
- Old block decoders that no held save uses: delete the decoder with its test, or keep one test each? I'd delete, per "no real migration effort".
- Demand's 315 tests were not sampled. Want the same review there?
