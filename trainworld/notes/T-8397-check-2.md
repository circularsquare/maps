I read the code only and ran no tests. T-7193 still isn't on master, so I checked the plan against `.tw-trees/t7193`. Paths are under `trainworld/sim/src/track/` there unless noted.

**1. Simpler model and rule**

VERDICT: simplest

- One owner (`outer_plat_ops`), nothing new stored, and a tie split limited to stations a line left. Two corrections in section 6 (`restored_lines`, re-sort scope) fit inside this model.

rule: when a line leaves a passing station and the equal lines left there are all on one track, half of them move to the other.

Exceptions:
- Picked platforms, platform lists and waypoints stay: keep. Otherwise picks would be undone.
- Blueprint lines don't count: keep.
- Nothing moves if both tracks are used: keep. Otherwise lines shuffle on later edits.
- Stations where every line ends are skipped: keep.
- Equal lines that never had an express stay stacked: keep until she says otherwise.

**2. Edit time**

edit time risk: step 1 can't be carried out as written, and it has no fallback.
- **The check can't see the change.** `delete-line` in `edit-work.mjs` deletes a line it has just drawn on new plain double track with no passing tracks (`trainworld/checks/lib/edit-steps.mjs:334-368`). It passes whatever this costs.
- **The order is impossible.** Step 1 says to stop "before coding" if the edit gets slower, but there is nothing to time until it is coded. It also names no command for counting moves on the big save.
- **The fallback is missing.** "Stop and propose a cap" doesn't say what is built instead. The first check asked for that.
- **The cost by reading:** deletion does no ranking today. It would gain one pass over every stored return (`passing.rs:473-481`), plus up to two route searches per moved line.
- **To fix:** name the counting probe, count the returns scanned and lines moved for the worst delete on `big`, and write down the alternative.

**3. Derived state**

derived state: none. The platform stays in the stop's `place`.

**4. What the player sees**

visible: deleting or rerouting any line also re-sorts the lines that aren't tied, so deleting a local moves the express left alone from the inner track to the passing track.
- Step 3 adds the left stations to `stations`, so the whole ranking runs there, not only the tie split. A lone stop goes outward (`passing.rs:252-269`).
- The plan's Scope says "Split tied lines only", while step 7 says "re-sorts passing stations it left". These contradict each other.
- The plan knows it happens: it replaces the two test setups that assert the express stays inside (`wasm/passloop_tests.rs:205-206`, `:260-262`).
- T-7193 settled that "deleting a line does not start one" (`trainworld/notes/T-7193-plan.md:7`).
- Moving the next-fastest line inward when the express goes fits the task's goal. The lone-line move waits for her yes, or a station with one line left is skipped.

**5. Limits**

limits: no fixed speed or memory number, and no refusal is loosened. The new R117 is 28 words with one condition, so it passes the check. Two points on it:
- "> 20 lines" in step 1 is a fixed count with no reason given.
- The new wording drops "even if that moves a line drawn earlier", which she approved on 12-29. The plan doesn't say so. Show her old and new side by side.

**6. Gaps**

gaps:
- **Wrong "before" state (a real bug).** Step 3 handles every `RestoreLine` in the undo data. One edit can set a line several times, and only the last restoration holds the route from before the edit (`world/impact.rs:71-78`, tested in `world/impact_tests.rs:50-55`).
  - An in-between route through B would count as "left B" and split lines there, although no line ever ran through B.
  - Use the existing `restored_lines`, made visible to `passing.rs`, instead of a new arm in the loop.
- **A done command is refused.** `npm --prefix trainworld/app run test:ts` doesn't match the allowed form, `npm run test:ts --prefix trainworld/app src/<path>.test.ts` (`trainworld/tools/worker_allowlist.py:207-210`, `:850-851`). No app code changes, so drop it. By reading, the other done commands and `changelog.py add` are allowed. I didn't run the tool.
- **Two callers are missed.** `outer_plat_ops` is also called at `wasm/passloop_tests.rs:314` and `:360`. Both need the new argument.
- **An existing test runs through the new path.** `overtake/tests.rs:1096-1102` deletes an express and then a local at a passing station, and reads platforms afterwards. By reading it should still pass, but only because of the lone-line move in section 4. Name it, with its result on master, especially if that move is dropped.
- **Small:** the `old.bus` and `old.ferry` tests in step 3 are redundant, since `frozen.built` is true only for rail lines (`world/impact.rs:85-89`).

These points from the first check are settled correctly:
- the t7403 test and loading stay unchanged
- the waypoint filter runs before movers are picked
- `misplaced` clears its touch with `derive_pending`
- the new cases go in as a subcase, so R117 stays at five tests
- the fixture fallback, the two doc sentences and the changelog item are in

**Goals**

The task has no goal tag. Its own Goal line, "When the express goes, the lines left use both tracks again", is true after this plan for deleting, shortening and rerouting. The exceptions are picks, platform lists, waypoints, and moves that would need another route.

goal Track 8 further away: R117 gains a second rule after the semicolon, and her goal says "A rule merged into another ... still counts".
- T-6334 gives 123 rules now and 118 after T-7911, T-8174, T-8176 and T-8177. This makes it 124 now and 119 then, still under 120.
- The plan has no goals section, names no task that closes the gap, and I found no ask about it in `trainworld/notes/asks.json`.

No other goal is further away. Track 6 holds because picks and waypoints stay, and there is no new refusal.

**To pass**
1. Ask Anita, naming goal Track 8 and its sentence, with the old and new R117 side by side. Name T-6334 as the task that closes the gap.
2. In the same ask: when only one line is left at a passing station, should it move to the passing track? Or leave that out and skip those stations.
3. Take the route before the edit from `restored_lines`.
4. Rewrite step 1 with a command that can run, a delete that really leaves a passing station, and what is built instead if the count is bad.
5. Make Scope and step 7 agree, drop the `test:ts` command, and list the two test callers and `overtake/tests.rs:1096-1102`.

CHECK: FAIL
