# T-8252 plan: a stop only one direction makes is marked as such

**Call made mid-build, 12-29 09:20 (orchestrator, to t8252):** The plan was finished after you started (commit 8cd46fef5): read trainworld/notes/T-8252-plan.md in the main folder again before you go on. New: change 7, 'lost a stop' compares the stations either way calls at, not the line's list (no new text), and a line on Exact in the tests (Helsinki 49, Sao Paulo R3) whose Exact goes off keeps its one-way stops when a station both ways use is added. If change 7 needs a file you don't hold, take it and name it in the report.

**Call made mid-build, 12-29 09:26 (orchestrator, to t8252):** Orchestrator's answer: the fixture is what is off, not the rule. can_one_stop is true there because tool_station put the station inside its piece (anchor_of) or with track on both sides, so it isn't the dead-end case the plan means. Build it so that the station stands at the track's end, port_count 1 and no anchor, by the player's own path; then the assert holds and the test says whether the line keeps running after Exact goes off without the third case. If the game can't make such a station at all, drop that part and say so in the notes: then the case needs no code. If the line does stop, keep the case for exactly those stops, as the plan says. A station that can take the mark belongs in the ordinary rows: marked, and the line runs on. Then run the filtered tests of runs_tests, impact and saves, one after another, and mend your own code where they fail; an expected result of an older test stays, stop and report if one would have to change. No rebase yet: I'll tell you when T-8198 is on master. An Opus review of the code runs beside you.

**Call made mid-build, 12-29 09:31 (orchestrator, to t8252):** Opus's review: artifacts/trainworld/review/t8252-opus.md, read it whole, VERDICT FIX 3. Do: (1) mark at load before any settling: a flag from decode.rs like conns_old, mark in reload_with after migrate_runs and the stand-in step, before keep_backs and the first settle, then clear it; a test row with a one-way stop that the other way's track runs past, saved on the old level and opened. (2) The level is 129 after T-8198 (which becomes 128); set it at the rebase and make a test or a compile check fail if ONE_WAY_MARKS_LEVEL isn't this file's level, if that is a line or two. (3) The comment on set_line_exact and track-and-service.md: switching Exact off can move that line's riders, say so. Also replace the expect on set_line in the load step by skipping a refused line, as the other steps do. Findings 4, 5 and 6 stay as they are: one line each in notes/T-8252.md. Recount the changed lines from the decoded runs, before any settling, over the held saves: which lines get a mark, with the stop.

**Call made mid-build, 12-29 09:31 (orchestrator, to t8252):** T-8198 is on master (9130f54d1). When your three fixes are written, rebase with 'node trainworld/checks/agent-tree.mjs rebase t8252', set the level to what the level files then give (129, check it), and run the filtered tests on that.

**Call made mid-build, 12-29 11:30 (orchestrator, to t8252):** The second review passed. The full Rust run has one failure (1787 passed): t6022_unreachable_waypoint_breaks_line, its part a_stop_after_a_row_past_the_line_is_refused, wasm/vias_tests.rs:1999, premise 'a row past the line's two stops': via_gap gives Some(0), expected Some(2). The test puts two extra stops by hand into the way back's list only, unmarked, and wants the line's own list to stay at two. The tree is rebased (2ad175b88). Find out which it is: (a) no player and no old save can have a line with an unmarked stop on the way back only once your load step has run; then the setup builds an impossible state: change the setup to reach the same refusal by a state that can exist, keep the expected result, and show where the state is ruled out; or (b) such a line can exist (Exact lines, forced one-way stops, an edit half way); then the code reads its waypoint rows wrongly now: mend the code. Don't change an expected result. Say which it is with file and line. Then run all waypoint, runs, impact and saves tests (agent_cargo.py test with filters), and report.

By the track lead, 12-29, after `T-8065-line50-review.md` (Opus) and `T-8252-lines.md`. Master as of 86cd9dc41 (T-8065 landed). My runs are on copies in memory, on the WASM built 12-29 07:23, before that landing. Checked (`T-8252-check.md`, pass with fixes, all worked in; change 7 and the tests of the notice came later and passed a second check, `T-8252-check-2.md`). Scripts: `artifacts/trainworld/scratch/track-lead/e183.mjs` to `e192.mjs`.

## What was found

- **The fault, on a running line** (`e190.mjs`, Helsinki day 121): a new station is built on Line 36's own track, where both ways run, and added to the line. The way back then no longer calls at Southwest Väike-Õismäe and Kadaka. The line runs on. The only notice is "stop moved" for another station (Väike-Õismäe). The same after a rename and after Exact on and off. A new stop on track only the way out uses changes nothing else.
- **Line 50** (Rohu to Tallinn Baltic station, way back also at Toompuiestee): the same edit makes the way out call at Toompuiestee too, 1 of 1 where both ways took the new stop. On that build a rename, or Exact on and off, took it off the list; the rename is mended by T-8065, Exact on and off is not (read from `listed`, not run).
- **The mark cures it** (`e185.mjs`): Line 50's stop marked by the game's own click for one-way stops, then a rename and Exact on and off: list and runs unchanged. An added stop elsewhere (that line then had no route, so only its lists count) left Toompuiestee on the way back alone.
- **How many:** 59 saves, about 2,750 two-way lines not on Exact. Only these two, both in one player's game. The 16 entries are 5 lines, 4 of them on Exact (Helsinki 49, two in São Paulo, one in Seoul). Those four don't lose the stop: Exact off keeps the runs on all four, and taking a stop off and putting it back lost nothing on the three tried.
- **How a line gets there today** (run, `e195.mjs`): any Exact line whose way back alone makes a stop, switched off Exact. Helsinki Line 49, then a new station both ways use: the way back drops Toompuiestee and the line runs on. São Paulo R3, the same: the way out starts calling at Rua Paulo Afonso, 4 of 4. While they stay on Exact neither happens. `set_line_exact` marks nothing.
- **The notice reads the list, not the ways.** Line 36 loses two stops without a word, because the list didn't have them. Line 49 on Exact is told that it lost Rohu when a new end is added past it, though the way back still calls there.
- **No stop fails `can_one_stop`** among the third-case stops in those saves.

## The rule underneath

**On a line not on Exact, a stop that only one way makes is marked (`RunStop::one`), unless its track forces it.** The list then follows from the runs alone. `docs/track-rules.md` already says shift-clicked one-way stops are set and stay, so no rule row is added, changed or dropped.

Nothing simpler works: without the mark, a stop the player gave one way and one the track once forced look the same, and `autofill_in` has to work the second out again.

## Changes

1. **`runs.rs`, new `mark_ones(net, runs) -> bool`.** For a line with two runs: every stop, not an end of its run, that serves a station the other run doesn't, gets `one` where `can_one_stop(station)` and its track doesn't force it: not `way_limited(station)`, asked only of a built station (`station_built`). `way_limited` counts constructed platforms only, so it calls every planned station limited, and a planned line would lose its marks. The second half matters: a station with a platform on one track only passes `can_one_stop` in some layouts, and marking it would keep a split its track no longer forces after the player adds the second platform. Says whether anything changed.
2. **`wasm/lines.rs#set_line_exact`:** going off, call it right after the stops' pins are set, before the return for a line with no route, so a line without a route gets its marks too.
3. **On load, once:** a save below a new level (`save-levels/T-8252.level`, `ONE_WAY_MARKS_LEVEL` in `save.rs`) has it called on every rail line not on Exact with two runs, in `wasm/saves.rs` beside the `CUT_JOINED_LEVEL` step and before `rebuild_service`, and each changed line is written by `set_line`, then `settle_net` once if any changed. A pasted clip loads through the same step with its own level. Not on every load: a split the track forced and no longer does must not turn into the player's by saving and opening.
4. **`runs.rs#simple_asymmetric`:** the third case goes. What is left is `shared_order_differs`; call that directly and drop the `net` and `path` parameters from `asymmetric`. That function also says yes for two laps that start at different stations: today the third case covers those, and without it `check_route_with` refuses them with `NoLapBack`, which would stop a loop on opening.
5. **`runs.rs#listed`:** T-8065's `retain` goes; lines whose ways share no order clear `back_only`, as before T-8065.
6. **`runs.rs#resplit`:** the guard's second half (a stop of run 1 missing from `stops`) goes, since the list has them all now. The first half (`shared_order_differs`) stays.

**A stop that can't be marked** (`can_one_stop` false and the track doesn't force it, such as a dead-end station only the way back runs into; none in the saves): the builder writes this one as a test first: an Exact line with such a way back, Exact off. If it stops running once the third case is gone, the case stays for exactly those stops (`!can_one_stop`), with a comment, and the report says so. No other kept branch.

7. **`world/impact.rs`, `Frozen::capture` and `diff_impact`:** "lost a stop" compares the stations either way calls at (`RunStop::serves` in both runs, once each; the list only for a line with no runs), before and after, where today it compares the lists. `Frozen::stops` holds those stations. A stop that one way drops and the other keeps isn't lost and gets no notice. "Stop moved" and its own `runs` stay as they are. Any other reader of `Frozen::stops` is listed in the report with what it gets now.

## What the player is told when a stop does go

After this change no edit elsewhere takes such a stop off. When one really goes (its station deleted, or its track gone), the existing notice names that station, on Exact lines too. No new text.

**A line that has already lost its stops this way gets nothing back.** The save holds no trace of them. The player adds them again with Shift click.

## Every reader (grep, master)

- `simple_asymmetric`: runs.rs 1278, 1285, 1359.
- `asymmetric`: net/paths.rs 442, net/validate.rs 755, perdir.rs 735, runs.rs 1271, 1456.
- `exact_asymmetric`: net/paths.rs 437, net/validate.rs 790, service/build.rs 535, wasm/lines.rs 173, 218, 1303, wasm/route_search.rs 230, wasm/snapshot.rs 575. All ask "do the ways run in orders one list can't hold"; for the two lines the answer becomes no, and they read the way back's rows from the one list, as for every shift-clicked one-way stop today.
- `one`: written in runs.rs (`autofill_in` clears it at an end, `ones_from_old_pins`), ring.rs 88, wasm/lines.rs (`one_way_stop_in`), wasm/platforms.rs, wasm/stopchip.rs; read in `autofill_in`, `ones_of`, `listed`, wasm/order_table.rs.
- `one_way_by_track`: after change 4 only wasm/order_table.rs reads it.

`ones_of` stays as it is: it also counts stops the track forces, which the matching needs.

## Deletes

The third case of `simple_asymmetric` and the function's name with it, T-8065's `retain` in `listed`, the second half of `resplit`'s guard, two parameters of `asymmetric`.

## What the player will see

On the two Helsinki lines: Kadaka and Southwest Väike-Õismäe are back in Line 36's stop list, marked one way, and stay when a stop is added. Toompuiestee stays on Line 50's way back only. On any line: after switching Exact off, a stop only one way makes keeps being one way, and Shift click changes it as on any other line. No new text.

## Not asked for

None.

## Trip figures

Demand packs the two lines as one line with a passed stop, where today it packs two one-way lines. Trains, ways and times are the same: the runs don't change. The orchestrator's figure comparison for this landing is on Helsinki day 121 (the typical save has no such line). If riders on Line 36 or 50 move by more than 1%, or any other line by more than that, it comes back to me with the figures.

## Edit time and derived state

One pass over a line's own stops when Exact goes off. On load one pass over the lines, once per old save. `listed` gets cheaper. No derived state: the mark is stored already (`LRS1`, flag 16), so the level changes no bytes.

## Left as it is

A line whose two ways make their shared stops in different orders (after Exact off) lists only the way out's. Adding a stop there may still rebuild the way back from that list. None in the 59 saves; a player who meets it makes it a task.

## Tests (the first three fail on master, say so in the report)

All inside `t7500_staggered_one_sided_stops_keep_street_order` in `runs_tests.rs` (rows R18, R49 and D3 have their five tests, so no new `#[test]`), on the double ring its T-8065 half uses, whose save is then read as one from below the new level:
- loaded from the old level with the stop in the list, and with it missing: the stop is listed and marked;
- a rename, then Exact on and off: list, runs and mark unchanged;
- a new station both ways pass is added: the way back still calls at its own stop, the way out doesn't, the line runs;
- a loop run both ways whose laps start at different stations, neither on the other lap: loads and runs as before;
- a planned line on planned stations, Exact off: the mark is set;
- the notice: a stop only the way back made, its station deleted, on an Exact line whose list lacks it: "lost a stop" names it; an Exact line given a new end past its old one: no "lost a stop" for the old end;
- a station whose track forces one way isn't marked, and becomes a stop both ways when its track allows both (an existing test may show this already; then name it).

Plus the test of the stop that can't be marked. Expected results on existing tests that change: the premise `line_exact_asymmetric` in the T-8065 half (true, now false). `t6537_open_oval_runs_one_lap` and `t5416_*` are on Exact and must not change. Any other changed expectation is a stop.

Done: Rust tests (`agent_cargo.py test --full`), typecheck, `held-saves.mjs` (its result beside master's), `node trainworld/checks/edit-work.mjs <tree> --saves typical` after the tree's WASM is built, and one game run on Helsinki day 121: add a new station to Line 36 and show its stop list before and after. If building the station by play is slow, the orchestrator can do it on 8800 after landing.

`held-saves.mjs` counts a line's listed stops, so Line 36 (L39) may fail there with a changed stop count in the held saves of Helsinki days 113 to 121. Its trains don't change. Only that line, only its stop count, may be approved at landing (`--stop-count`, reason: T-8252, its two way-back stops are listed again); any changed route is a stop.

## Production files

- `trainworld/sim/src/track/runs.rs#mark_ones#simple_asymmetric#shared_order_differs#asymmetric#listed#resplit` (`mark_ones` new)
- `trainworld/sim/src/track/net/paths.rs#exact_asymmetric`
- `trainworld/sim/src/track/net/validate.rs#*` (the two calls of `asymmetric`)
- `trainworld/sim/src/track/perdir.rs#keep_backs`
- `trainworld/sim/src/track/wasm/lines.rs#set_line_exact`
- `trainworld/sim/src/track/wasm/saves.rs#load`
- `trainworld/sim/src/track/world/impact.rs#diff_impact#capture`
- `trainworld/sim/src/track/save.rs#ONE_WAY_MARKS_LEVEL` (new)
- `trainworld/sim/save-levels/T-8252.level` (new)
- `trainworld/sim/src/track/runs_tests.rs`
- `trainworld/docs/track-rules.md` (row D3's code column names `simple_asymmetric`; its wording stays)
- `trainworld/docs/track-and-service.md` (the sentence naming `simple_asymmetric`, and the one on switching Exact off)

Changelog: one item, "Adding a stop could make trains skip stops that only one direction makes" (the orchestrator words it). Estimate: 70 to 90 minutes. Astra can build it, with an Opus review.

VERDICT: simplest
