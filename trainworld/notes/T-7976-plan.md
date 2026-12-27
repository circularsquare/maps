# T-7976: ready work starts landing sooner

Planner (Opus), 12-27. **Advice: don't build the script. Change one paragraph of `docs/orchestrator/landing.md` instead.** Anita said yes to a script, so the change of course goes to her first (last section).

## 1. The rule

**A tree without sim/ changes that is ready starts its `finish` as soon as no other `finish` is still before its commit. It doesn't wait for simulation work: neither for the tests of another tree, nor for master's full tests after a landing.**

Ready means all of these, each already decided somewhere:

| Fact | Decided by |
|---|---|
| The newest builder report ends "Fate: done", its questions are filed | `tasks.open_work`, `reports.unfiled_refusal` (`finish` asks both through `tasks.py done --dry-run`) |
| The code review passed on this code, or none is due | `close_check.py --review` |
| No track rule row changed, nothing running in the tree, no merge window | `finish` refuses by itself |
| **Nobody holds it**, and no order was set | the orchestrator's words only |
| **No new player text, changed expected result or moved figure beyond the plan** | whoever reads the report |

The last two rows are on disk only as prose. That is why a script can't decide "ready", and why the landing agent still does.

## 2. What the data says

Landings from 12-23 00:00 to 12-27 05:06 UTC, last builder report to the first `finish` after it, waits under 3 hours. Sources: `landings.jsonl`, the `finish-*.log` files, the reports, the review files, and the sessions' own command history for what was done meanwhile. The set with a finish log is 256 landings and 75 h (the task's 239 and 70 h are the same thing counted per tree). 35.4 h were behind another landing and 4.0 h were reviews. **The rest is 38 h (the two overlap a little):**

| Hours | What it was |
|---|---|
| 7 | the last report was "Code written", so the builder wasn't done |
| 8 | the report said "left" or had no Fate line |
| 3 | landed with `--left`, or with a track rule row |
| 13 | done, with sim/ changes. In eight of the longer ones, read one by one, the landing agent was running the full tests, held saves and edit-work that landing.md asks for, or sorting out an order or a conflict |
| 7 | done, without sim/ changes: 107 landings, median about 1 minute |

Only the last row can be work that just sat. 95 more landings, mostly of 12-23, have no log any more; with their starts taken from the command history it is 150 landings and 9.3 h over 4.2 days:

- 121 of the 150 waited under 5 minutes: 1.8 h together, 0.9 minutes each. That is reading the report and writing the landing sentence.
- 29 waited longer: 7.5 h. I read the 18 longest (6.4 h):
  - **About 3 h were held or measured on purpose:** t5907 57 min (a set order), t7561 51 (a speed compare), t7830 51 (Anita's look at the picture), t7787 17 (Anita's hold).
  - **About 1.3 h the landing agent was checking that tree** (t7580, t7918, t7896, t7922, t7246, t7433).
  - **About 2 h really sat**, while the landing agent was busy with another tree: t7890 47, t7809 20, t7856 12, t7543 11, t7867 11, t7743 10, t7888 8, t7945 8. Some of that was also an order it chose.

So the answer to "how much had everything and just sat": **about 2 h in long waits and at most 1.8 h in short ones, over 150 landings. About 1.5 minutes per landing, not 9.**

**A bigger piece is inside "behind another landing".** The same trees waited **5.2 h** for a `finish` that had already landed and was only running master's full Rust tests or removing its tree. Nothing requires that wait: the lock is free by then, `redRefusal` stops only sim/ changes, and the tests judge the sim/ hash, which these trees don't change. In 33 of 241 finishes another one did start during that part (I did not check how each went).

`read_at` says nothing about when a report was read: for most builder reports it is set by `finish` itself (step 4, through `tasks.py done` or `reports.py read --tree`).

## 3. Why no script

- **It would have landed something Anita had stopped.** T-7787's report said done and its review had passed at 03:05 UTC on 12-25. The orchestrators noted her hold on that work at 04:43. World data had just started the landing by hand and stopped it when they saw the hold. The hold existed only in messages, TASKS.md and a handoff. T-7830 (waiting for her look) and T-5907 (waiting for a set time) had "Fate: done" too.
- **It needs text almost no report has.** `finish` wants a sentence, an outcome and a kind of change. 3 of the 150 reports give a landing sentence and 34 mention the kind. Asking builders for them is a new demand on every builder.
- **It wins little over the rule.** The rule can win the 5.2 h and the 2 h, at most about 7 h over these 150 landings (3 minutes each). A script could add at most the 1.8 h of short waits.
- **It costs more:** a hold list that must be kept in step with what Anita says, a pause command, a record of what it did, a restart after dying midway, a refusal to handle at night, and its tests. My guess is 150 to 200 lines and 2 to 3 hours of building and review.

**A message from the watch isn't the answer either, because it exists.** `watch.py`'s `land_lines` already sends "land together: ..." when two or more trees are ready and the lock is free. Since 12-23 it sent 27, naming 83 trees, and 7 of those landed within 15 minutes. It counts a tree as ready without looking for a review or a hold, so it named t7692 and t7694 for one round four times in an hour, though both change the same struct and couldn't go together. Sending it for one tree as well would mostly repeat the report's own message, which arrives at once. Reports reach people quickly; what is missing is that the landing agent starts the small one while a big one is being tested.

## 4. The change

In `docs/orchestrator/landing.md`, "The landing agent":

1. First sentence: "to master, one at a time, so the orchestrator doesn't" becomes "to master, so the orchestrator doesn't".
2. A new point after "It then compares ...":

   > - **A tree without sim/ changes doesn't wait for simulation work.** Once it is ready and not held, start its `finish` in the background as soon as no other `finish` is still before its commit: also while you test a sim/ tree, and while master's full tests run after a landing. Don't add a check the builder or `finish` already runs. Simulation trees still go one landing (or one `--and` round) at a time.

3. The orchestrator's line to the landing agent about a report says "held: <why>" when it is. No new file or command: today's holds are already sent this way.

Nothing in the code changes. No gate for builders.

**What keeps it safe is all there today:**
- **One landing at a time:** `landing.lock`; a second `finish` waits for it, and tests again if master changed something its checks depend on.
- **Master failed its full tests:** `finish` refuses sim/ changes; app and tool changes may land, as now.
- **Cores:** the checks claim them through `cores.py` as now. A small landing beside a full test run can make both a little slower; the landing agent goes back to waiting when cores are short.
- **A `finish` that dies:** the lock of a dead process is free to take, and the next `finish` moves parked changelog items. Same as now.
- **Pausing:** one message to the landing agent. For a merge, `agent-tree.mjs hold`.
- **Seeing what it did:** its report, `landings.jsonl`, the finish log.

## Production files

- `trainworld/docs/orchestrator/landing.md`

## 5. Tests and done

- No new tests: no code changes.
- **Judge it after about 100 landings**, with the same count (`artifacts/trainworld/scratch/dev-speed-1226/lane.py`, plus a split at each landing's time in `landings.jsonl`). Compare for finished trees without sim/ changes: 5.2 h behind a `finish` that had already landed, over the 107 with logs. Under 1.5 h is done. If it is still over 3 h the rule isn't being followed, and then a script is worth another look.
- If a script is ever built, it starts from the watch's `land_lines` (which already knows the lock, busy trees, reports and questions) and first needs holds as a fact on disk.

## 6. Size and time

One paragraph, written and committed by the orchestrator: about 10 minutes, no builder and no tree.

## 7. What stays with the landing agent and the orchestrator

Everything as now: running the review, reading the report, the sentence and outcome, the figures and full tests of sim/ changes, grouping up to four sim/ trees, `--left`, `--rules-ok`, held save approvals, new player text, changed expected results, orders and holds.

## 8. Not part of this, for the orchestrator

- **The bigger wait is sim/ work:** 13 h over 60 landings with logs, spent on tests before the landing that partly run again after it. The trial of running the full tests after the landing (T-7780) ends today, and landing.md still asks for a run before each sim/ landing "until T-7780 is judged". Judging it is worth more than this task.
- **`land_lines`** may be worth deleting: see its count in section 3. I didn't check what became of each line.

## 9. For Anita before this goes in

She said yes to "Start landings with a script once the review has passed and the builder says it's ready". This drops the script and keeps the goal, so she should hear why and agree.
