# T-7455 plan: every line that stopped while loading is listed

**After the review (orchestrator, 12-22):** passed. Two stale wordings in loop_way_tests.rs and mend_tests.rs fixed as the review named them, nothing else changed.

**The orchestrator's calls, 12-22 (after the check, notes/T-7455-check.md; these win).**
- In the fallback list every line whose `broken` is 1; no stop count (`lines_info` has none, and a broken bus line would be missed). Change that test case to match.
- After the Rust exports go: `agent_cargo.py wasm`, then the app's typecheck and the game run.
- The expected results listed below are approved as written: they only asserted the sim's own list, which goes.
- A line the player broke in the last week of play is listed too: accepted, the save can't tell.
- The five lines and where they are: notes/T-7455.md. Survey results and the saves: artifacts/trainworld/scratch/t7363/.

Read only; nothing was run. T-7429 and T-6668 have no DECISIONS.md entries, so I read their ARCHIVE.md lines.

**Invariant:** after a v0.4 save opens, a line is on the card if it isn't running and the save's money record shows it running in the record's last 7 days. If the record can't be trusted, every broken line is listed.

## Simplest model
One small function in the clock worker, run once in `restart`, compares `lines_info` with `lineDays`. The sim stops guessing from routes.
- **Ran:** the line has an entry within 7 days of the newest entry of any line. An entry exists only if fares or running cost were non-zero (`clockMoney.ts:403-404`), so a free line counts too.
- **Stopped:** `running` is 0.
- **Record unusable:** it is empty, or it holds a line id at or above the number of lines. Then list lines whose `broken` is 1 and that have 2 or more stops.

**Why the fallback is needed:** T-4713. Before 11-29, saves wrote `lineDays` under live ids, while the track is renumbered on load. One line deleted in that session shifts the money of every later line by one. The fix shipped in v0.5, so any v0.4 save can be shifted. T-7455-already-stopped.md says `lineDays` "directly proves" running; that holds only for unshifted saves.
**Remaining gap:** a shift goes unseen if the highest-numbered lines earned and cost nothing all month. A line could then be missed. Nothing in the save settles this.

**Deletes (about 70 lines of Rust):** `ran_under_saved_rules`, `running_before_repairs`, `record_stopped`, `MendOut.stopped` and `stopped_links`, `load_stopped`, `load_stopped_links`, the `ran` block in `load`, and the second `link_broken` merge (`saves.rs:374-376`). `load_changes` keeps kinds 4 and 5. Adds about 25 lines of TypeScript.

## What `lineDays` holds
| Case | Answer |
|---|---|
| Save versions | Since v0.4.0 (11-16). v0.3.5 and older (level 18 and below) have none: fallback. Early saves keep 8 days, later ones 31; 7 fits both |
| Bought on the last day | Has an entry once the clock has run with it. Bought while paused and saved: none, it never ran |
| Set to no trains | Still `running` after loading, so not listed. If its route also breaks, listed only if it ran in the last 7 days |
| Blueprint line | Never ran, no entry, not listed. In the fallback, listed only if its route is also broken |
| Buses and ferries | Recorded like trains, so now covered (the sim's old-route check skipped them) |
| Weekend-only | Covered by the 7 days; "last day only" would miss them |
| Broken by the player in the last 7 days | Listed, though loading didn't stop it. The save can't tell these apart |

## What the player sees
- The same card and heading, with more lines under "# lines stopped running". The most stopped lines in one surveyed save is about 25 (C15). The list already scrolls and the buttons stay visible.
- How many of the 48 unknown lines join is not known; the count below settles it.
- The card shows a chip and name, with no reason and no click, as today. Each broken line is also in the Issues list, with its reason and a click that goes to it.
- **Strings:** none added or changed. In the fallback, "stopped running" can include a line that was already broken.

**Production files**
- trainworld/app/src/workers/loadStopped.ts#stoppedOnLoad (new)
- trainworld/app/src/workers/loadStopped.test.ts#* (new)
- trainworld/app/src/workers/clockMain.ts#restart
- trainworld/sim/src/track/wasm/mend.rs#MendOut#ran_under_saved_rules#running_before_repairs#record_stopped
- trainworld/sim/src/track/wasm/saves.rs#load#load_changes#load_stopped#load_stopped_links
- trainworld/sim/src/bin/demand_mem.rs#save_net (print the mended count only)
- trainworld/sim/src/track/wasm/mend_tests.rs, loop_way_tests.rs, balloon_tests.rs (below)
- trainworld/docs/ui-panels.md (Save update card), trainworld/docs/architecture.md:832 (says 8 days; it is 31)

## Steps
1. Write the test, then `stoppedOnLoad(info, days)`, returning `[0, id, 0]` triples.
2. In `restart`, put them before `load_changes()`, for v0.4 conversions only, as now. `loadLineDays` has already run and ids are still the save's.
3. Delete the Rust. Remove any helper the compiler then calls unused.
4. Add a raw changelog item: "Opening a v0.4 save now lists every line that stopped running."

**Test that fails first:** `loadStopped.test.ts`: a line with an entry yesterday, not running and broken, is listed. This is C13 L60's case, which the sim's check misses.

**Cases in the same test:**
- running with an entry: no
- never ran: no
- last entry 8 days before the newest: no
- weekend-only, saved on a Friday: yes
- running cost but no fares: yes
- not broken but waiting on blueprint track, with an entry: yes
- a key at or above the line count: every broken line
- empty record: every broken line with 2 or more stops

**Expected results that change (approve with this plan):**
- `balloon_tests.rs:522`: `load_changes()` goes from `[0, id, 0]` to empty; `:523` goes.
- `loop_way_tests.rs:53, 56, 57` go. Line 42 already asserts the line is broken.
- `mend_tests.rs:300, 317, 318` go. Lines 319 and 383 stay and still pass.

## Done when
- The new test, typecheck and full Rust suite pass.
- A scratch script joins the save headers to T-7363's stopped-line results, without loading any save. It prints per save: listed before, listed after, record usable or not. L27, L60, L101, L376 and L445 are all listed.
- One game run opens C13, and a screenshot shows L60 on the card.
- At landing the orchestrator runs `held-saves.mjs`: no line, route or figure differs from master.

## Stop if
- One of the 45 known lines leaves the list. Report its `lineDays` first.
- A save would list more than 40 lines.
- Any route or mended line changes. This task only changes reporting.

**Minutes:** about 45 for one agent: code and tests 15, Rust deletion and suite 15, count script 5, game run and docs 10. One landing.

## Her open question (a-2026-12-22-6)
Partly: v0.5 saves have correct ids and the same function would work, but a line she broke herself in the past week would be listed again on every load. The card's opening line ("Your save was updated for v0.5...") would also be wrong there, so it needs new text and ideally a saved list of running lines, which makes it a separate small task.

## Seen on the way
`clockMoney.ts:404` leaves out `c.rowOf`, which line 154 passes for the same cost. A line's daily running cost therefore ignores its country's holidays. It doesn't affect this plan.

VERDICT: simplest
