1.
VERDICT: simplest
- [addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L324-L399) collapses `station_segment` / `station_stretch` to one walk per side at `want.max(pitch)`, reusing `add_tracks_on` and refusing any obstruction, while moving `best_windows` to [passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L46-L62) solely for `legacy_windows`.
- Nothing simpler exists without dropping old-save `PASSING`-bit conversion or changing station-placement rules (both out of scope and Anita's call).

2. edit time ok
- Replaces `best_windows`'s `log2(want - base)` trials (each running `crowded` + `split_plan`) with a single `station_stretch` walk per side ([addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L235-L256), [addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L324-L349)). No whole-world scan or extra per-edit work.

3. derived state: none
- No new stored or cached state; windows and quotes remain computed directly from `station_segment` ([addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L401-L406), [passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L72-L75)).

4. visible: as asked
- Matches Anita's 12-16 words in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L771) accepting additional refusals for passing tracks. Note: one consequence not called out in "What the player will see" is that a terminus with an existing auto-turnback or Terminal scissors crossover 5 m past the platform is also refused passing tracks (see gap 1 below).

4b. limits: ok
- No fixed speed/memory stop rules. Deletes rule R98 and replaces the 7 deleted / 1 trimmed shortening tests with refusal assertions in `t6724_passing_tracks_are_add_a_track_or_refused`, all listed for her OK.

5. gaps: two existing tests will fail and are missing from the plan's test/watch lists; one minor readers-table slip
- **Missing failing test 1:** `a_tram_stop_takes_a_terminal_and_passing_tracks_priced_as_tram_track` ([tram_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tram_tests.rs#L569-L595)). `tram_line()` leaves `auto_turnbacks = true` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L149-L155)), so `set_line_with_trains` (`:581`) + `upgrades::TERMINAL` (`:590`) lays a scissors crossover 5 m west of `T1`. At `:594`, `set_station_upgrade(&[t], PASSING, true)` currently succeeds only via `direct > 0.0` ([addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L382-L383)); deleting `direct` will refuse it with `PassingHere` (previously hit in [T-6579.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6579.md#L104-L106)). Decide before launch whether the test adds passing tracks before the terminal/line or expects refusal.
- **Missing failing test 2:** `t6551_old_save_0502_passing_tracks_stay_joined` ([conns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/conns_tests.rs#L1867-L1888)). `set_line_with_trains` (`:1887`) lays `W`'s turnback crossover leaving ~127 m to plain joint `ja` (500). For `template = 0` (`TEMPLATE_SIDE`, `want = 134 m`), crossing `ja` resets `left = left.max(134.0)` ([addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L392)) and hits `W`'s crossover; with `best_windows` and `last_plain` removed, `:1888` will fail with `PassingHere` (previously hit in [T-6579.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6579.md#L99-L102)), yet the plan cites it as an unchanged R97 test ([T-6724-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6724-plan.md#L52)).
- **Minor readers-table slip:** `Network::platform_clear(0)` at [addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L237) is inside `best_windows`, so it moves to [passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs) rather than being deleted (only `:337` goes).
- All other readers (`best_windows`, `station_segment`, `station_stretch`, `station_reach`, `crowded`, `passing_ops`, `passing_quote`), pricing (`station_add_quote` and `passing_ops` both share `station_segment`), fixture, and done commands check out.

6. goals: none further away
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L770) has no `{goal:...}` tag on T-6724's head line. Checking all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md): none is moved further away, and T8 moves closer (92 -> 91 rules, R98 deleted).

CHECK: PASS WITH FIXES
