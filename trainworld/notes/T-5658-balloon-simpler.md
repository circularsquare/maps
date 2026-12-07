# T-5658: a simpler model for balloon loops (design round)

## Summary for Anita

1. A line that goes out along a stem, around a loop and back (a balloon) is a third kind of line beside ordinary lines and rings. Today the game works out which kind a loop line is from its route each time it needs to know, and several planned rules exist only to keep that answer steady.
2. The simplest model that holds up: save "this loop line turns back at its first station" once on the line, when the player makes it. Its stops, timetable and saves stay as they are, and a balloon runs one way around its loop, as you decided today.
3. Two other models were checked and dropped. "An ordinary line whose far end runs around the loop" makes riders disembark at the last loop station and adds 150 seconds to every round trip. "A ring that starts at its loop station", which this note first recommended, moves the line's first stop, and saved departure times, moved trains, waypoints and pinned platforms are all measured from the first stop.
4. What you would see: nothing new. Balloon lines look and run as on live, and older saves get the mark once as they load.
5. Work: 6 or 7 landings, about 350 to 400 minutes. The finished balloon task (T-5695) lands as it is, then one small landing for the saved mark, then the 5 planned loop landings.
6. Rules: the one that reads the kind from the route stops being a rule, the fallback that guessed the kind from platform sides goes, and the both-ways rules apply to rings only.

## About this note

Read-only, 2026-12-07, against master `f717bf99f`. Only this note was written; nothing was built or run; T-5695's tree was not read. Rule numbers (L1 to L11, F1 to F21) are `notes/T-5658-design.md`'s. The advisor was called twice on the first version. Revised the same day after Carbon's review (`artifacts/trainworld/review/balloon-design-carbon-2026-12-07.md`) and her one-way call: the "Revised" section at the end is the answer, and Models A and B below are the record of what was checked.

**The invariant both models share.** A loop line's lap closes by a through move onto the entry it left on. A train never turns back at a loop line's first stop, so no loop line has a run end, and "which kind of loop" is never asked.

## Model A, the review's: an ordinary line whose far end runs around the loop

- **Router: works as it is.** At run 0's last stop the search offers every through move beside the turn (`net/cycle.rs:621` `next`, `:712`, `:776`), run 1 may pass back through the end station, and a waypoint in run 1's first hop is a layer of its own (`:383`). `docs/track-and-service.md:1786` already tells players to do this with a waypoint.
- **Checks and writer: work as they are.** `steps_on` takes a through move where the runs join (`net/validate.rs:327`, `runs_join` `:431`). It is an open line, so T-5659 to T-5661 write it with no loop branch, and its stem end gets end crossovers and Terminal scissors as any end does. The cause of T-5619's 19 tests is gone.
- **Cost alone does not go around.** Turning at the end stop is free once the turnaround is stood, and T-5233 (`DECISIONS.md:175`) prefers a crossover to a far loop. The right click would have to save a waypoint on the loop: dropped silently when unreachable (E5), and met on the partner track too (`vias.rs:89`).
- **The far end stands the turnaround though the train carries on** (`cycle.rs:712`, `service.rs:323`): 150 s more a round trip at defaults (180 minus 30), 90 s on trams. The right click's "no slower than now" test (`wasm/route_search.rs:356`) would never pass and needs a new rule.
- **Riders do not ride past the far end.** Only a ring carries riders through the end of its list (`boarding.rs:1767`, `demand/network.rs:583`). With two or more loop stations run 1 skips the earlier ones (one-way stops, by my read of `runs.rs:559` and `network.rs:566`), so riders from them toward the stem change at the far-end stop. Today they stay aboard.
- **Also:** the far end is a terminus for capacity (15 an hour, 30 with a Terminal, `capacity.rs:797`), and both ways around is two lines.

## Model B, first recommended, not taken: a loop line starts on its loop

- **What is stored.** [First, Mid, K, Mid, First] becomes [K, Mid, First, Mid, K]: stops, run stops and lap rotated, the inverse of `branch_end` (`net/edit.rs:308`). With no station on the loop it starts at the stem stop nearest the loop ([M, B, A, B, M] for `wasm/turn_tests.rs:116`): a lap that closes straight through M can only leave toward the loop, because the closing step must be a through move onto the start entry (`cycle.rs:764`).
- **Why existing code covers it.** Circle mode already reverses at a stop, with crossover candidates there (`cycle.rs:729-742`). The service stands the turnaround at any reversal (`service/build.rs:133`), capacity turns there as at an end and pools a Terminal (`capacity.rs:744`, `:475`). A both-ways ring with one branch runs this way today (`wasm/stop_pass_tests.rs:288`). The timetable code already treats balloons as loops (`is_loop()`, `timing.rs:383`, `:550`, `:664`). Lap 1's mirror keeps both exceptions, landed in T-5666a.
- **The right click is kept by the list itself.** A ring stored from K cannot close without going around the loop, and circle mode may not reverse off a stop on the stretches touching K. No kind to keep, no "no partway reversal" switch, no waypoint.
- **One writer rule in place of L2 and L5's kind half.** The list as given; if no lap closes straight through its first stop, the list restarted at each later stop in order; none: the line is broken (R33). It sits under E10: no lap, restarted or not, may reverse partway more often than the stored one, so a ring cut by a deletion is broken, not turned into a shuttle. `turn_end` and the load step hand over lists already restarted, so the rule is a backstop for stop edits.
- **What differs from today.** The list order. The stem end counts as a reversal (`line_reversals` 1), which undoes T-3141 for one-way lines. Riders may stay aboard through the first stop. The router prices the stem-end reversal dwell + 60 s, not the turnaround (route choice only; the service still stands the turnaround), and a turn on track behind the stem-end stop 60 s, as any ring's track-end reversal: the design's question 1 wanted that priced as an open line's end, and B gives that up. A ring holds one waiting train where a balloon's Terminal end held two (`service.rs:331`), and `move_train.rs:90` and `gap_pass.rs:727` read "circle". A hand-set closed list no longer picks "turn at the first stop" by cost (F11): it takes the ring from its given start if one closes.

## Rules and tasks under A and B (record)

| Rule or task | A, ordinary line | B, starts on its loop |
|---|---|---|
| L1, L6, L7, L8, L10, L11, D3, E9 | stay, for rings | stay (L6 whole: a branch on double track needs both exceptions) |
| L2 kind read from the lap | gone | gone |
| L3 first stop priced and counted as a run end | gone | gone: a reversal at a stop is priced and counted already |
| L4 two search modes | circle mode only | circle mode only |
| L5 keeps kind and reversal count | kind half gone; a waypoint keeps the right click | kind half gone; adds the restart rule |
| L9 first stop is a line end for crossovers | gone | becomes "`line_turns` reads the stops where a lap turns back", so D2 holds as written |
| E10 | "a ring routed again reverses partway no more often" | same |
| T-5695 (65 min, finished) | not landed | not landed |
| T-5667 (65) | rings only, about 55 | ring writer, restart rule, rotation helper, `line_turns`; `branch_end` off and its test flipped (it would restart every such line at its branch again, `edit.rs:373`, `saves.rs:51`); `turns_of` and `unturn_branch` rotate the list in and out so the second right click and the un-turn marker keep working: about 80, or two landings |
| T-5619 (50) | 19 tests rewritten as ordinary lines, round trips move by 150 s: about 70 | switched on, lists and kinds asserted again, times unchanged: about 55 |
| T-5662 (70) | unchanged | unchanged, but its load pass leaves a saved balloon as saved until T-5668 |
| T-5668 (70) | its mend, plus a landing of its own (about 75) turning saved balloons into open lines | plus restarting saved balloons, in the same landing as the mend |
| T-5682 (75) | right click writes a waypoint; new offer rule | the offers keyed on "a ring with one reversal at a stop", not on the balloon kind (`route_search.rs:401`, `:424`, app `turnedLine.ts:15`); the offer test itself unchanged |
| New: delete landing (about 60) | yes | yes |

**Landings.** Current plan: 6 (T-5695's audit and landing, then 5 of 50 to 75 minutes, 330 in all). B: 6, about 410 minutes (7 if T-5667 splits). A: 7, about 475. B ends with rules L2, L3 and L9 gone, L4, L5 and E10 shorter, and no balloon kind in the readers.

## Revised: the kind is stored

**The model.** `balloon: bool` on `LineData`, in a small save block beside `LOW1`; older saves fill it once from `lap_kind`. Invariant: a loop line's kind is what was stored when a player's act made it (`turn_end` true, a close offer false, a stop edit that closes a new list by today's rule F11, `branch_end` true). No reroute, load or check works it out from the path or from stop sides.

**Why B does not hold (Carbon's findings, each checked in the code).** B's invariant needs the list to start at another stop, and other saved things are measured from the first stop:
- each line's phase and offset (`service/lattice.rs:283-284`), its moved and in-flight trains, and a waypoint's `hop_idx` (`vias.rs:27`);
- the first stop stores the side the lap leaves by, every other stop the side it arrives on (`runs.rs:445`), so a restarted Pinned stop breaks rule check I2;
- `open_prefix` on a restarted list with two loop stations gives [K2, Mid, First, Mid, K1], not the open line;
- a balloon that turns on track behind its first stop closes by a through move (`net/cycle_tests.rs:285`), so B's load step ("turns back into its first entry") and its offers ("one reversal at a stop") both miss it.

The cause: the first version counted the readers of the kind and not the readers of the list's first stop. The flag moves nothing that is stored. Model A stays dropped for its riders and its 150 s.

**Rules.** L2 is no longer a rule: its function stays as the fill for older saves and as the label when a stop edit closes a new list. L5 becomes "search in the stored kind, reversing partway no more often", and its fallback from stop sides goes. L3, L4, L7, L9 and L11 as designed; E10 shorter. Under her one-way call lap 1, L6, L8, L10 and E9 are for rings only. One difference from the review: keep `mirror_of`'s crossover exception, since a both-ways ring with a branch on double track (`wasm/stop_pass_tests.rs:288`) crosses its turnback on both laps.

**T-5695 lands as it is**, after its audit (judged from the design; its tree was not read). Every reader it adds is needed; only where they get the kind from changes afterwards.

**Landings.** T-5695 (landing only). Then the flag: the field, the save block, the fill, and the 30 or so `loop_kind` call sites in 11 files taking the stored kind: about 45 minutes as its own landing before T-5667, or T-5667 grows to about 80. Then T-5667 (65, no lap 1 for balloons), T-5619 (50, lists and kinds as its tests have them), T-5662 (70), T-5668 (70), T-5682 (75). 6 or 7 landings, 350 to 400 minutes, no delete landing. T-5667 keeps its `{after:T-5695}` tag, T-5726 (the ring proof) can stop, and both questions the first version had for Anita are withdrawn (no list order change; T-3141 stays). Nothing was run for this revision.
