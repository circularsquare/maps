**Track rework architecture review (read-only; nothing edited or run, so no plan file was written)**

**Short answer**
1. The part you set on 11-29 (each track its own unit, with shapes, joins and picks stored once) is converging. The 12-14 rework plan's five landings and the stored joins all landed by 12-16, and about 4 landings are left.
2. Around that core the work is growing. About 295 tasks closed on the two track lines since 12-09, and open tasks went from about 34 to 28, so about one new task is filed per landing.
3. The growth sits where the game acts for the player: automatic crossovers and turnbacks, how a station's curve closes, and old-save repair. Together they are about 45% of the rule rows, and only station curves were on your 11-29 list.
4. No big redesign. The single-rail rewrite (T-5489) is still the only model that removes the rest, and I would not reopen it. The cheapest large simplification left is old saves.
5. Queue: 12 go ahead, 5 reshape, 4 wait on the old-save answer, 5 are new features to hold. T-6726 as written is a check added after the fact, and I'd redo it simpler.

**1. Converging or growing?**
- **Stored instead of worked out again (converging):**
  - Joins (T-6551), the clicked track (T-6482), a joined single's end (T-6580), station curves changed only by their own station (T-6577, T-6578).
  - Deleted: the stop router, slot stations, the part-built line model, the page's edit guesses.
  - Goals T1, T2 and T5 are each held by one or two tasks now.
- **Rules (flat, not falling):** 118 rows on 12-15, 106 now, target 83.
  - Words went 5,412 to 5,447, so the rows got longer. T8 says a merged row still counts.
  - 13 of the 106 rows (R89 to R101) were first written on 12-14 or later, going by their ids and task numbers.
  - R77 holds four exceptions in one row, and R97 holds eight stop conditions.
- **Code:** track code in the sim went from about 97,500 to 107,300 lines since the 12-10 sizing (+10%), and its tests from 71,500 to 91,900 (+29%).
  - The test suite went from 1,884 to 2,190 tests in three days.
  - The station-curve test file alone is 7,143 lines, with 141 tests named after a task's case.
- **Load repairs (growing):** an old save passes through about 25 repair steps, and 8 "this save is old in way X" marks stay on the network.
  - At least 6 steps were added since 12-09: dropping old cross pairs, laying crossovers again for load-routed lines, the retry on each update, settling old joins, storing joined ends, restoring Polska passing tracks.
  - Three were removed (T-6518, T-6625, T-6628).
  - About 40 of the 295 landings were old-save work.

**2. Where the complexity sits**
- **Line stops and routing:** 26 rows, about 8,400 lines. Serves T6 and your 12-09 rule ("what the player set stays").
  - Two kinds of line (exact and normal) double many rows. You said on 11-29 that line routing was fine as it was.
- **Turnbacks and automatic crossovers:** 22 rows, about 5,900 lines. This is a planned difference from other rail sims (D1, D2, D6) that you chose again on 12-13 and 12-16.
  - The game lays crossovers from four places (a stop click, a Terminal, lengthening a platform, loading an old save), each with its own rows.
  - It also keeps a memory of removed spots (R63).
- **Station curves:** about 23 rows, about 5,300 lines and 12,500 test lines. Serves your 11-29 items 4 to 6 and T1.
  - The six rows on how a curve closes (R59, R85, R86, R91, R98, R101) each came from a playtest case: Niigata, Paulstrasse, the double off a quad.
  - Since T-6577 the solver runs only at the station's own edit, so it can no longer move track later. It is contained.
- **Old saves:** spread through all three areas above. Your principle says "no real migration effort", and the 12-12 must-goal says every old line keeps running. This area grew from the second.

**3. The simplest model, and how far master is**
- **Every track fact is stored once, by the edit that made it.** Master is close, at about 4 landings: T-6483, T-6485, T-6488, T-6492.
  - Deletes the leftover guesses at the clicked track. Three joining rows become one (R57, R66, R69).
- **A join and its ramp are made in one step, or the edit is refused.** One landing, replacing T-6726's plan.
  - Today four places can pair track ends without making the rails meet.
  - T-6726 adds a check afterwards. One way to make a join removes the need for it.
- **An old save becomes a current save once, then follows a new game's rules.** Master is far, at about 3 to 4 landings: T-6668 (about 60 minutes by its proposal), T-6338, then deleting the marks.
  - Deletes D6, the retry on each update, v0.4 turning as a third kind of turnback, most of the repair file, and the reason for T-6366, T-6626 and most of T-6705.
  - Cost: T-6706 counted 38 line ends on 15 of your saves that would show broken until the player adds a crossover.
- **On the edge: one centre line shared by several tracks.** Eight open tasks exist because of it (T-6492, T-6483, T-6485, T-6726, T-6618, T-6626, T-6660, T-6318).
  - T-5489 removes them but was sized at about 50 landings with all track work frozen, and you said no.
  - The storing work above gets most of the benefit, so I would not reopen it.
- **On the edge: the station-curve solver.** Proposal 13 would delete three rows, but tracks would close up and part again past a station. I'd leave it.

**4. The 26 open tasks**
- **Go ahead (12):**
  - T-6483, T-6485, T-6488, T-6492 (finish storing; T-6492 needs its plan).
  - T-6762 (running).
  - T-6517 (the alert names the place).
  - T-6574 (30 minutes, one rule for every track kind).
  - T-6621 (20-minute delete).
  - T-6603 (one measurement, then close).
  - T-6615, T-6609, T-6334 (wording and the rules page).
- **Reshape (5):**
  - **T-6726:** one way to make a join, in place of a check.
  - **T-6516:** keep the gap mark. Drop "joining the spot removes the automatic crossover", which is a new automatic act with its own rows.
  - **T-6705:** let plan 4's run finish, with no fifth design round. Its cases come from old saves being laid again line by line in id order at load, so one line's crossover changes the next line's result.
  - **T-6497:** its second half was reversed by your 12-16 call that platforms cross track types. Restate what is left.
  - **T-6668:** waits on your answer about old saves.
- **Wait on the old-save answer (4):** T-6618, T-6626, T-6366, T-6338.
- **Hold as new features until the track goals have no holders (5):** T-5456, T-6545, T-6632, T-6195, T-6318. This follows your 12-12 rule that the must goals come before new track features.

**Where in the code (reference only)**
- Rail position summed from stored layers: `sim/src/track/drawn.rs:1-2`, `:144-158`.
- Curve solver: `net/spread.rs:1193-1449`.
- Load steps: `world/load.rs:35-170`, `wasm/saves.rs:180-265`.
- Old-save marks: `net.rs:1177-1183`, `:1437-1456`.
- The "Auto" join kind still beside stored joins: `tracks.rs:22-25`, `net/conns.rs:4-6`.
- Places that pair ends without a ramp: `loops.rs:354`, `net/conns.rs:783`, `ends.rs:295`.

VERDICT: PASS (storing each track's shape, joins and picks once: finish the remaining 4 landings)
VERDICT: PASS (T-6762, T-6517, T-6574, T-6621, T-6603, T-6615, T-6609, T-6334 as planned)
VERDICT: FAIL - redo simpler: (T-6726 as planned) one function makes a join and lays its ramp in the same step or refuses, so rails apart at a join cannot be written and no after-check is needed
VERDICT: FAIL - redo simpler: (old-save repair, with T-6705, T-6366 and T-6626 patching it) convert an old save once into a current save that follows a new game's rules, in place of about 25 load steps, 8 marks and a retry on every update

**For Anita**

Questions
- Old saves: keep "every old line keeps running" (12-12), or "old saves load as they are" (T-6668, your 12-15 pick)? They disagree, and the answer decides T-6668, T-6705's remainder, T-6366, T-6618, T-6626 and T-6338. I'd pick load as they are, with the broken place named (T-6517), at a cost of 38 line ends on 15 of your saves.
- Reshape T-6726 into "one way to make a join, ramp included" in place of a check after every edit? I'd say yes.
- T-6516: keep only the gap mark and drop the automatic removal of the crossover? I'd say yes.
- Hold T-5456, T-6545, T-6632, T-6195 and T-6318 until the track goals have no holding tasks? I'd say yes.
- T-6705: if plan 4's run does not land, stop there and not start a fifth design round? I'd say yes.

Check
- 106 rule rows against 118 on 12-15, with words flat at 5,447. By T8's own counting (a merged row still counts), the real count has not fallen.
- The 295 closed tasks and the 34-to-28 open count come from ARCHIVE.md and the 12-10 sizing note (which counted three track lines). The line counts come from file lengths on master. The 12-09 row count could not be read without git.
