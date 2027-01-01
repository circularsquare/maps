# T-8699 plan, part 1: a slower train waits only when it is worth it

**Now landing 2 of `T-8704-plan.md`**, after T-8652 and T-8704 together. Judged by trips that really run a weekday against master, as there; my test below no longer decides.
**Corrected 01-01 afternoon:** the first version had the two kinds of line swapped. 640 of the lines are set by number of trains, 176 keep a headway.

Track lead, 2027-01-01. Part 1 of `notes/T-8699-design.md`; no new control. Lands after T-8651 and T-8652 (tree `t8651`, whose code this describes). Nothing built: counted with a script copy of that tree's rules.

**My own test for going on was: total minutes lost fall, and no express loses over 1 min more one way. The first holds (21% less). The second fails on 4 of 1,445 express runs (62 to 93 s).**
I would build it all the same, for the reasons under "The four".

## Rule
**A slower train lets a faster one past only if its wait is at most 5 times what the faster one would otherwise lose.** Otherwise it goes ahead and the faster one follows it.
- The wait is counted from when the train could leave now: after one express has passed, waiting on for the next is judged on its own.
- What the faster one would lose: how far inside the spacing it would come by the next passing place.
- Unchanged: a train already ahead is always followed; the longest wait (own headway minus platform time, or one express headway plus the gap).

One condition in `overtake.rs` `goes_first`, which the figures (`sweep`), the trains (`train_waits`) and the check for a badly merged timetable (`conflicts`) already share:

`x > d && x + lead - d > WAIT_WORTH * (d + run_s + spacing - x - run_f)`

It also covers today's condition: where the faster train loses nothing, the right side is 0 or less. Nothing simpler works: a fixed longest wait can't tell a wait that saves an express 6 minutes from one that saves it 10 s.

## The count (step 1, done)
66 saves, 816 lines that wait, each in its busiest hours. "Now" is with T-8651 and T-8652 in. Checked on Korea's Line 9: 34.2 min of waits a round trip, as T-8652's own count has it.

| | Now | 5 times | 3 times |
|---|---|---|---|
| Minutes lost an hour: slower trains' waits (figures) | 13,279 | 9,937 | 8,588 |
| Expresses held up | 1,677 | 1,832 | 2,035 |
| **Total** | **14,956** | **11,769 (-21%)** | 10,623 (-29%) |
| Slower trains' waits, by their own timetables | 14,087 | 10,523 | 8,735 |
| Express runs losing over 30 s more, over 60 s more | | 22, 4 | 64, 20 |
| Lines set by number of trains (640): trains an hour, all together | 2,400.8 | 2,418.1 | 2,425.6 |
| The same: trips too late for the next departure, of 42,004 | 3,297 | 2,235 | 1,671 |
| The same: lines standing a gap within T-8683's 1 in 10 | 62 | 60 | 54 |
| The same: lines needing more than 1 in 10, so none | 412 | 341 | 284 |
| Headway lines (176): trains needed, before whole gaps | 2,374 | 2,348 | 2,340 |
| Headway lines: trips too late for the next departure, of 22,750 | 5,211 | 3,923 | 3,363 |
| Headway lines: whole headways stood at the ends for it | 244 | 196 | 173 |

- "Too late" is a trip waiting over 2 min more than the figure, the mean of 8 shifts of the departures, before any gap at the ends is added. It compares the columns; it is not the number of trips a game misses.
- **The gain is smaller than the design said.** T-8652 already took most of the long waits. 290 of 816 lines move by over 30 s, 289 of them down; only 12 round trips move by over 5%. Line 9 in Korea: 34.2 to 24.9 min. Trains an hour on lines set by number of trains: big save 181.2 to 183.6, Korea 147.6 to 148.6, typical 26.5 to 26.8, 8ng66bk6 143.3 to 143.9.
- **T-8683:** fewer lines need a gap at the ends, and fewer are past its cap.
- **Worse on 11 lines:** over 10% more of their trips are too late (54 lines have over 10% fewer). Their figures fall further than their trains' own waits. Worst: kg7ixe2w's Tohoku Shinkansen, 14 to 67 of 83, and msfexau5's Namboku Line, 25 to 115 of 209. Both keep a headway, as 8 of the 11 do: such a line stands a whole headway more and needs a train more.
- Let go for the rule's sake: 1 express in 64,754 slower trips would be drawn held behind the local. The others lose less than the spacing, which only the figures show.

### The four
| Save | Express | Loses one way, now -> 5 times | Its round trip |
|---|---|---|---|
| kg7ixe2w | Joetsu Shinkansen Toki | 3 -> 96 s | 184 min |
| kg7ixe2w | Tohoku Shinkansen Hayabusa | 1,394 -> 1,469 s | 663 min |
| game-day-324 | limited express Okhotsk | 4 -> 67 s | 421 min |
| msfexau5 | Hibiya Line express | 0 -> 62 s | 119 min |

- None loses as much as 1% of its round trip. The slower trains beside two of them gain far more, by their own timetables: Tohoku Shinkansen 10 min a round trip (59 in the figures), Hibiya Line 19 (19).
- I tried the obvious cure on 8 saves, these included: also wait whenever the express would lose over 60 s, or over 30 s. 2 and 3 runs still lose over a minute, and the gain drops from 23% to 21% and 16%. So not worth a second number.
- The reason: the express leaves where waits and losses together are least, and with the rule that place moves. That is T-8692's subject.
- Why 5 and not 3: 3 saves more in all, but 20 runs lose over a minute.

## The change
1. `overtake.rs`: `goes_first` takes `lead`; new constant `WAIT_WORTH` (5.0) with its reason in a line. Its three callers pass the lead they have.
2. `save.rs`: raise `END_GAPS_LEVEL` to the next free level, with its `save-levels/T-8699.level`, so a save from before searches its end gaps once on load. T-8652 and T-8683 do the same.
3. Docs: `docs/track-and-service.md` "Waiting for faster trains" (the sentence "At each passing point a slower train waits for every faster train that...") and `wiki/slower-trains.md` "Passing tracks", with the number read from the code.
4. One changelog item, area as T-8652's. Draft: "Slower trains no longer wait long at passing tracks to save a faster train a few seconds."

Readers of `goes_first`: `overtake.rs` `sweep`, `train_waits`, `conflicts`; none elsewhere. `timing.rs` reaches it through the last two.

## Deletes
None. The old condition goes into the new one; no second rule is kept.

## What the player will see
Slower trains stop waiting several minutes at passing tracks for an express that would hardly be held up. Those lines' round trips get shorter; some need a train fewer, or run a little more often. A few expresses take up to a minute and a half longer.

**Not asked for:** nothing. No strings apart from the changelog.

- Track rule rows: 0 added, 0 removed. Goals: none less true.
- Edit time: one multiplication more per train and passing place; no new scan, search or key. The load search in step 2 runs once per old save.
- Derived state: none.

## Tests
- Extend `a_slower_train_stays_behind_up_to_the_next_passing_station` (`overtake/tests.rs`), which already compares figure, trains and `conflicts` on made-up times: one wait just under 5 times and one just over. Three answers agree both times.
- Its present cases, `passing_tracks_let_the_express_by`, `passing_tracks_on_headway_lines` and `every_local_waits_for_its_express` may change. Where a test is about passing and a pass is no longer worth it, move its express later or make it faster, and keep its asserts. List each changed number, old and new. An assert that can't be kept comes back to me.
- `t7192_end_k_survives_a_reload` covers the level; no new test for it.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`. No game run: nothing new is drawn.
- The landing's figure diff will show riders moving on lines that wait; how many is not counted here. Over 1% on some lines is likely, and the orchestrator's to accept.

## Order
After T-8651 and T-8652. T-8692 is planned with this in, since it chooses by the same costs. Part 2 (the limit per line) comes after T-8692 and is a further minimum beside the longest wait, not in `goes_first`.

## Production files
trainworld/sim/src/track/overtake.rs#goes_first#sweep#train_waits#conflicts#WAIT_WORTH (WAIT_WORTH new)
trainworld/sim/src/track/save.rs#END_GAPS_LEVEL
trainworld/sim/save-levels/T-8699.level (new)
trainworld/sim/src/track/overtake/tests.rs
trainworld/sim/src/track/timing/tests.rs
trainworld/docs/track-and-service.md
trainworld/wiki/slower-trains.md
trainworld/changelog/next.json

## Estimate
About 90 minutes for a Gemini Neon builder, mostly changed test numbers. T-8683, about the same size (one rule, a level, changed timing tests), took 98 minutes from launch to landing.

Scripts: `artifacts/trainworld/scratch/track-lead/t8699/` (`count5.mjs`, `sweep5.mjs`, `ends.mjs`, `sum5.mjs`; the cap tried: `count5b.mjs`).

VERDICT: simplest
