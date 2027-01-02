# T-8726 plan: one factor per pack in every step of a country's solve (closes T-5848 too)

**Call made mid-build, 01-02 00:23 (orchestrator, to newtonfit):** You were right to stop: workers change nothing through git, and the plan's step 1 was wrong to ask for it. Step 1 is corrected: write the patch's change into joint_balance.rs and joint_solve.rs with your editing tool, as your own edit, then compare your git diff of both files with the patch file line by line; they must say the same. Then the three docs, the filtered tests, gates and check, as planned. World data's solve waits for this from about 2:40, so aim for 'Code written' within 30 minutes; leave test --full to the landing. The cores are full: claim through the ledger as usual.

Planned 2027-01-01 on master 8b7e32c4d, whose two solver files are those of 526eef01d. The code is written and tried; the builder applies it:
`artifacts/trainworld/scratch/romania/plan/T-8726.patch` (two files, +238/-32). Figures: `artifacts/trainworld/scratch/romania/result3.md`.
Track rules, edit time, controls and saves: don't apply (an offline program; the game never runs it).

## Finding
At today's stop, a country's packs are all too high or too low together against the held packs around them, and that level is the last thing to settle: on Romania the commuters between packs are 4 to 6% off a tight solve, single pairs up to 44%.

## Model and invariant
**In every step, after the squares' own factors, each solved pack gets one factor more, chosen so that as many commuters come in as go out**, with its homes sending what they have and held packs unchanged. At the exact answer every one of these factors is 1, so the answer itself doesn't move.

| Romania, stop at 0.005 | steps | between packs, off | worst pair over 1,000 | in minus out |
|---|---|---|---|---|
| today | 50 and 52 | 6.49% and 3.77% | +44% and +24% | 3.62% and 2.17% |
| with the factor | 20 and 22 | 0.18% and 0.15% | +1.3% and +1.1% | 0.05% and 0.01% |

- **The start stays today's, the stop stays 0.005** (`intercity.SETTLED`), and the column change it is compared with now includes the packs' factors.
- **The factors come from Newton's method, not from the first patch's pack by pack scaling.** That one needed up to 2,645 rounds on Romania's 21 packs. On made-up units of 225 it was still up to 11% off at its silent limit of 20,000
  (`plan/rounds.py`), so "fail at the limit" alone could have failed a big Indian unit for nothing. Newton took 4 to 8 rounds in the toy cases and the 225-pack test, 17 in the one case of held packs that take commuters and send none, and both give the same levels where the scaling finishes.
- **No silent result.** Two cases end with a failing exit; both leave the live packs untouched, as `world_run.solve_staged` does for any failed solve:
  1. **No smaller column change in 20 steps:** the solve stops, and `intercity.py` refuses its result as not settled, as it does today at 300 steps. Romania's longest such stretch is 4 steps with the factor and 8 in all ten logged runs (`plan/best.py`), so it would never have fired there.
  2. **The packs' factors not found in 50 rounds:** the program panics with that text.
- **The end of a solve prints** `in minus out: 0.054% of 493500 commuters between packs, most at glt: 26515 in, 26560 out`, and the report json gets `in_minus_out`.

## Left out
- **T-5848's start** (from the factors the packs hold). With the factor it is no more accurate (0.11 to 0.19% off against 0.15 to 0.18%). It saves steps only when nearly every pack already holds factors: 10 against 20, but 17 against 22 with one pack new, and 21 against 22 with 2 of 21 holding. One start is simpler. T-5848 closes with this; its tree `warmsolve` is not landed.
- **A lower stop.** 0.002 takes 1 to 4 steps more for at most 0.13 points.
- **Neighbor units are still held at the factors they have** when a unit is solved, as today. This makes each unit's own solve right; it doesn't solve India's states together.

## Steps
1. Write the change of `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/romania/plan/T-8726.patch` into the two sim files with your editing tool (workers may not use `git apply`), then read `git diff` of both files against the patch line by line: they must say the same. No other code.
2. Docs, below.
3. `agent_cargo.py check`, then `agent_cargo.py test joint_` and `agent_cargo.py test --full` as a landing needs.

## Tests (all in the patch)
- **`many_capped_columns_settle_and_match_furness`: "under a third of the plain method's steps" becomes "at most 22 steps".** The limit is there so the mixing of the last steps can't get slower unseen (T-7110: many capped columns made it leap).
  The ratio no longer says that, because the factor speeds up the plain method far more: 434 to 58 steps, the mixed one 28 to 19. An absolute 22 is stricter than today's 28 and fails if the mixing gets slower, whatever the plain method does.
  **Its second half passes:** both methods give the same commuters for every pair of squares, within the test's 1e-5.
- **New, `pack_levels_settle_with_the_zones`:** six packs beside two held ones, one of those 50 times too high, and the same with none held. At 0.005 the commuters between packs are within 0.5% of a 1e-10 solve, and in minus out is under 0.5%. (Today's program is 0.6 to 6.6% off on the toy cases like these.)
- **New, `levels_of_a_big_unit_are_found`:** 225 packs with weak ties, one column of them tied to a held pack. The levels come out right.
- `balance`'s sums now come split by pack, so the four older tests that call it build theirs that way. Nothing else in them changes.

## Proof, done on the patch as it stands
- The five tests of `joint_balance.rs` pass, the changed limit, its second half and the two new ones among them (`rustc --test` on that file alone).
- **Romania with the real program, built from master with the patch:** 20 and 22 steps, 0.18% and 0.15% off, the same as in the table. 6.5 minutes each with 2 threads, trips included.
- **Georgia, on its live packs through `india.py tight`** (5 packs, nothing written): 25 steps, 0.11% off, worst pair +0.7%, in minus out 0.007%. Both solves together took under 2 minutes.
- 14 toy cases (`plan/toy.rs`): each is closer to the tight solve than today's program, but for one that both get exactly. They include an island country, a pack 1/100,000 the size, and ties to held packs cut to a millionth.
- **Not run:** `joint_solve.rs`'s own tests with this final patch. They passed with the first patch, and only the closing lines and the report field differ there since. Step 3 runs them.

## Production files
- `trainworld/sim/src/demand/joint_balance.rs`
- `trainworld/sim/src/demand/joint_solve.rs`
- `trainworld/docs/zones.md`
- `trainworld/docs/demand-runtime.md`
- `trainworld/docs/world-run.md`

## Docs text
- `zones.md`, "The balance" (T-297), from "Each group runs Furness steps" to "(notes/T-297.md).": "Each group runs Furness steps with Anderson mixing of the last 12 steps. Each step ends with one factor per pack (T-8726), so that as many commuters come into a pack as leave it; without it, commuters between packs were 4 to 6% off at the stop.
  It stops when no column changes by 0.5% (`intercity.SETTLED`; 20 to 22 steps for Romania). After 20 steps without a smaller change it gives up, and `intercity.py` refuses the result." (The 1e-8 written there is out of date.)
- `demand-runtime.md`, "Balance", after "Anderson mixing to column tolerance.": "Each step also sets one factor per pack so that its commuters in and out agree."
- `world-run.md`, "Joint gravity, freeze and clean up": "at its step cap or out of time" becomes "at its step cap, after 20 steps without gain, or out of time".

## Readers
`joint_balance::balance` and `Balanced`: only `joint_solve.rs` and the tests. The report's new field: no reader in the repo; `plan/india.py` reads it. `max_error` and `iterations` keep their meaning (`intercity.py`, `read_pack.py`). Derived state: none. Deletes: none.
Memory: each square's sums are kept split by pack during a step, 0.1 to 0.3 GB for a million squares (estimate). On Romania (147,000 squares with the held ones) the solve peaked at 0.33 GB and the whole program at 1.7 GB, in the trips written after the solve, which this doesn't touch.

## India tonight
India is solved state by state: 20 units of 5 to 132 packs and up to 82,000 squares of their own, so no unit is ten times Romania.

**While it runs** (`join.group-<unit>.log` in the run's log folder; a line every 10 steps):

| | expect | stop the run at |
|---|---|---|
| steps | 20 to 30 | the program stops itself after 20 without gain; by hand if a unit passes 60 |
| column change at step 20 | 0.004 to 0.03 | still over 0.1 at step 30 |
| seconds a step, 4 cores | Rajasthan, Madhya Pradesh, Maharashtra, Uttar Pradesh 22 to 24; Karnataka 14; Gujarat, Odisha 10; the rest 2 to 9 (last solve; a busy machine adds half) | three times that with the machine quiet |
| rounds for the packs' factors | not printed: 4 to 8 in the tests, 50 fails | |
| in minus out, at the end | under 0.1% | over 1% |

**The table before the freeze.** `world_run.py` has no option to solve without freezing, and none is needed. Each unit's report is live at its `passed` line, and the freeze comes only after the last unit, the market rows, drives, outlines and the fit board. In that time:
1. `venv/Scripts/python.exe artifacts/trainworld/scratch/romania/plan/india.py table` (2 s for all units; run it after each unit if you like): steps, column change, in minus out, the worst pack, and how far the commuters between packs moved since the last solve with the worst pair over 1,000.
   The last solve's 20 reports are kept in `plan/before/` (done 01-01 23:53). That movement mixes the new packs with the new program, so it is there to be looked at and has no limit.
2. **How far off the exact answer: the packs alone can't say**, only in minus out can (on Romania under 0.06% in minus out went with under 0.2% off). For the real figure, `india.py tight <unit>` solves one unit's packs twice without writing, at 0.005 and 1e-4, and prints Romania's row:
   about 2 minutes for `dea-in-himachal`, 3 for `hix-in-ncr`, 20 for `luc-in-uttar` (2 cores, claimed). Do the first two, and only after the last unit's `passed` line: while it loads, it holds the pack files open, which could block a unit going live.
3. Good: under 0.5% off and no pair over 5%. **If not, `world_run.py stop <batch>` before the freeze: `Run.freeze` returns at once when a stop was asked.** Publishing waits for its own yes in any case.

**Back to the old program**, without a revert: start the solve with the main build's frozen copy, as `scratch/batch5/after.py` does: `TW_SIM_DIR` = `C:/Users/anita/AppData/Local/Temp/tw-sim-cache/72c64e3c117f/45973d9d291ef360/sim` and `TW_CARGO_TARGET_DIR` = the same folder's `target`. Check first that both are there: the cache keeps only two older copies.
If it is gone, `git revert` the landing. A passed unit is skipped only if its neighbors' packs are unchanged too, so don't give the same command again: use `plan/redo.py <unit> --go` (that one unit, old program, no freeze), then `plan/redo.py rest --go` (what is left, new program, then market rows and freeze).

## What the player will see
Commuters between neighboring zones change a little once, where a country is solved again. Changelog: none.

## Order
Lands in the gap after `after.py` has ended and before the solve starts, because the solve freezes its copy of `sim/` at its start. A changed `sim/` also means the solve's program is compiled once more at its start, as with anything else from `sim/` in that gap.

## Done
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test joint_` passes (the joint solver's tests, the two new ones with them), and `agent_cargo.py check` is clean.
Estimate: 30 minutes to build and review (Sonnet; the code is written), plus the landing's full test run.

VERDICT: simplest
