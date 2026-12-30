I read this from the diff, the notes, the plan and the main tree's landing 5 code. I didn't run `git show`, since my reviewer instructions bar commands, and I ran no tests. Line numbers for new code are counted from the diff.

## Findings

**1. A line can stay on a slow wrong-way route after the game lays the crossover that fixes it.** `wasm/turns.rs:1128-1134`, `lay_line`
- **Cause:** `before` is marked after the first `lit_turns`, so crossovers laid there don't count as `laid`. `lay_input` then finds a good trip over them and lays nothing. `write_cycle_runs` isn't forced, because the old runs still join.
- **Player's path:** a built double between two Terminals about 4 km apart, one crossover drawn at East, then a new line. Trains leave West against the track's way for about 3 km, at 40 km/h past 450 m. The crossovers laid at West go unused.
- **Fix:** take a mark before the first `lit_turns` and force the rewrite if anything was laid since. Keep `before` for the unlay.
- **Certainty:** the missing rewrite is certain, and landing 5 has the same order. That it causes the red test is my reading, not run.

**2. Opening an old save can lay built crossovers for every platform of a Terminal.** `net/turn_end.rs:193-199` (`end_tracks`), reached from `try_turns`
- **Cause:** below `LIT_LEVEL`, an "any platform" end loads with every bit set (`save/blocks/late.rs:294`). Load repairs run before `light_old_ends` (`wasm/saves.rs:346-415`), so `lit_turns` sees all platforms as picked. The list is then cut to two and the extra crossovers stay.
- **Player's path:** open an old save with such an end on four or more tracks, where a load repair re-lays that line.
- **Fix:** `lit_turns` returns at once when `out.load_repair` is set. A repair needs only the line's own round trip.
- **Certainty:** certain in code. It has been there since landing 3, and it ships with this one. A save whose lines need no repair gets nothing laid.

**3. "The others can come off in any order" may not survive leaving Edit stops.** `wasm/crossovers.rs:408-413`
- **Cause:** crossovers offered for running on one platform alone are stored as the game's own. `finalize_line_crossovers` (landing 5 file, 1048-1064) removes any that no line's route or platform way uses, and it runs on every exit from Edit stops.
- **Player's path:** automatic crossovers off, add a platform, accept the price, leave Edit stops, come back and take the others off. The game asks again for a crossover already accepted.
- **Test gap:** `four_platforms_come_off_down_to_any_one` never calls finalize.
- **Fix:** add finalize to that test. If it fails, count these crossovers as used while the platform is lit.
- **Certainty:** the removal is certain. Which layouts hit it is not, because the finder often picks the new direct crossover.

**4. A hover can cost far more than one route search.** `wasm/crossovers.rs:408-409, 435`
- **Cause:** `added_alone` searches with no time limit. If it finds nothing, the full crossover planner runs, with up to 32 search rounds. Hovers take the same path through `dry_platform_stop`.
- **Player's path:** automatic crossovers off, big network, hover a platform that can't run alone.
- **Fix:** on a hover, stop once `added_alone` says a crossover is needed. Plan only on the click.
- **Certainty:** certain. The notes' "one route search" holds only when a route exists.

**5. `lay_used` can accept a second laying that serves fewer platforms.** `wasm/turns.rs:1200-1206`
- **Cause:** it checks the crossover count, spares and trip time, but not that each lit platform still has its ways.
- **Player's path:** a click whose first laying worked is refused with "no room" by `lit_without_way`. After any other edit, the platform stays lit but unused.
- **Fix:** also require that no platform that worked after the first laying has lost its way.
- **Certainty:** the missing check is certain. A layout that hits it is plausible, not shown.

**6. Rule rows and changelog don't match the code.** All certain.
- **D1:** the wording is the approved one, but no test in its row covers the new clause. `t6215_any_two_platforms_of_four_get_their_crossovers`, `t5462` and `t6973_her_leeds` sit under E7, which is about turning time. Swap at least `t6215` into D1 for one of its five.
- **Changelog:** "one crossover ... now serves every platform" is wrong. One serves one direction, and the docs in this same diff say a second goes across it. Suggested: "at a terminal, crossovers now go where the platform tracks meet and are shared, so fewer are added".
- **Id:** `c185` is already taken on master.

## Your questions

1. **`turn_tries`:** the order matches the plan, and each try is kept only if it opens a way. I found no line that loses its turnback. Trains are left running against a track's way in finding 1.
2. **`lay_used`:** only crossovers from the same edit can come off, so built track, other lines' crossovers and the player's drawings are safe. Undo is one batch, and I found no fault in it. Finding 5 is the gap.
3. **`lay_way_out`** is sound: one try per end, undone on failure. `offer_way_to_platform` has findings 3 and 4. Its refusals are true, but if a platform can't run alone and no crossover fits, the click goes through without saying so.
4. **Old saves:** finding 2.
5. **Changed tests:**
   - `terminal_bought_over_a_drawn_leg...` and `t7227_undo_auto_x...` gained a drawn West crossover, which hides finding 1. Take both out after the fix.
   - `light_all_ends` now forces the list through on any refusal, so it can hide a real one. Limit that to the no-room refusal.
   - The other changed setups still test the same rule. `t6973_scissors...` still runs, from inside `t7006`.
6. **The red test:** keep expecting 2. The notes leave out D1's last clause, "or one saves over 20 s". About 3 km at 40 km/h costs well over that, so the line should use a West crossover and have a track each way. East's second platform then needs the other half of the X. Don't take the proposed setup change. Fix finding 1 and rerun; if it still gives 1, find out why no West crossover is used.
7. **Rows and wiki:** R80, R93, E30 and the wiki agree with the code. D2 is properly gone. D1 and E7 are in finding 6.
8. **Simpler forms:** no new stored state, and no mode is guessed. `TurnTry.need` repeats what `start` holds (piece and tracks), so `start` and `facing` would do. The overall model is the right size, so no redo.

VERDICT: FIX 6
