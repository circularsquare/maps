# T-7493 plan: the converting card names longer routes and big train losses

**Settled by Anita, 12-22:** lines that only got slower on the same route are left out of the card ("leave it out"). Only routes over 5% longer, and lines losing over half their trains and more than 2, are listed.

This is a plan only: nothing was run. It isn't saved to the plan file, because I have no write tool here, so the orchestrator needs to save it as `trainworld/notes/T-7493-plan.md`. Paths are under `trainworld/`.

## Context
The card names lines that stopped, got crossovers, or have stations that lost passing tracks. It says nothing when a line still runs but takes a detour or loses most of its trains. Anita wants both, with her limits: route over 5% longer; over half the trains and more than 2.

## 1. The model
**Invariant:** each line is read twice by the same function, once before any repair and once after the load. The sim makes every row of the card. The app only tells it which lines ran in 0.4.

- **Before:** `reload_with` already takes a one-time note per line before anything is routed (`load_built`, `sim/src/track/world/load.rs:80`). That note grows from "was it built" to four fields:
  - was it built
  - length of each direction
  - stored trains
  - trains per hour
- **After:** `load_changes` reads the same fields again and compares.
- **Which lines ran:** the 7-day money record, as today. It is passed in as `load_changes(ran)`.

**Track rules:** none added, removed or reworded.

## 2. Decisions

### a. The before value, and false entries
**Length** is the sum over the stored path, using the calculation already in `line_plan_info` (`wasm/lines.rs:621`), moved into one shared function. It counts only the part of a piece a train really covers when it reverses partway.

Can it differ from what 0.4 showed?

| Case | What happens | How a false entry is avoided |
|---|---|---|
| Ordinary line | Same number: unchanged lines in T-7491's files agree to about 1 mm | – |
| Return direction | A 0.4 save has no return path. 0.4 ran back on the partner tracks, which `migrate_runs` works out just before the note is taken | Compare the return only where that partner path was found |
| One-way pairs, where the return uses other streets | No partner path, so the 0.4 return is unknown | Compare the outward direction only |
| Loops | One lap against one lap, never the round trip | Each direction is compared on its own |
| Buses and ferries | No stored track path | Skipped in both rows |
| Broken in 0.4, runs now | The old path means nothing | Not in `ran` |

**Rule 1:** the line ran, runs now, and either direction is over 5% longer.

**Rule 2:** the line ran, runs now, and in some schedule row all of these hold:
- it lost more than 2 trains
- it has under half of what it had
- its trains per hour fell by over 5%

The last condition leaves out a line that needs fewer trains for the same service.

**Expected result from T-7491's files.** They have grown since the brief, so there are more than 4 and 3:

| Save (end of file name) | Line | Before → after | On the card |
|---|---|---|---|
| 689ec4726e4a | 26 | 24.4 → 37.9 km | longer |
| 8f04b7151bf5 | 3 | 1.06 → 1.43 km | longer |
| b5fc1b88e8fe | 2 | 3.0 → 5.3 km | longer |
| c1e284e50100 | 48 | 58.5 → 61.9 km (5.9%) | longer |
| 15a8f1d3c1c0 | 24 | 1.2 → 2.1 km | probably not: the file shows 0 trains, so it likely never ran |
| 0018485dcccc | 53 | 32 → 15 trains | loss |
| 0018485dcccc | 66 | 50 → 23 | loss |
| 7373ab524cd1 | 25 | 34 → 14 | loss |
| 689ec4726e4a | 38 | 40 → 4 | loss |
| 689ec4726e4a | 73 | 10 → 4 | loss |

- Line 43 in 0018485dcccc (49 → 27) stays off, since it lost under half.
- The files measure only the outward direction, so they can't confirm a return-only detour. The builder lists any extra line with both lengths. If one is false, compare the outward direction only.

### b. One owner: the sim
- Both readings live in the sim, and lines with four or five schedule rows can't be compared from the app's three-column table.
- `loadStopped.ts` shrinks to "which lines ran" (`ranInV04`). Its comparison is deleted.
- This is the split T-7469 needs. It would then pass the save's own list of running lines instead, and get these two rows for v0.5 saves too.

### c. Why the trains go
| Case | Cause | Evidence |
|---|---|---|
| 32 → 15 and 50 → 23 | The one-time cut to what the line's own track takes | Files say "stored trains lowered". Route and round trip are unchanged |
| 34 → 14 | Not the cut. It is a headway line whose track no longer allows its headway | No stored count was lowered. Trains went from every 318 s to every 739 s |
| 40 → 4 | The cut, after the round trip grew from 5 to 22 hours | One train about every 11 hours |
| 10 → 4 | A headway line, same save as 40 → 4 | Every 30 minutes became about every 9 hours |

All five are real losses of service, so all belong on the card.

**Is the cut wrong?** Its sum is right: each count equals what the track limit allows, plus one. Without it the lines would run no more often. **The limit itself looks suspicious:**
- Lines 53 and 66 ran every 154 s and 149 s in 0.4. The same length of route now allows only 347 s and 332 s.
- A plain turn at the end gives 240 s, so that isn't it.
- 332 s fits a short stretch of single track used both ways: 2 × (46 s + the 120 s margin). That is my inference, not traced.
- `line_held` names the limiting place, so the builder prints it for all five lines during the check in section 6. If trains were moved onto single track by the conversion, that is a bug for its own task.

### d. Many entries
- **Order:** stopped, lost trains, longer route, crossovers, passing tracks. Within a group, by line id.
- **No folding.** Each group's heading has its count, and the list already scrolls with the buttons fixed below. The "and 3 more lines" cut-off used elsewhere would hide names she asked to see.
- A line can be in two groups, as today.

### e. Strings
| Where | Old | New |
|---|---|---|
| Train loss heading | – | # line lost over half its trains / # lines lost over half their trains |
| Longer route heading | – | # line takes a longer route / # lines take a longer route |
| Opening line, other headings, buttons | unchanged | reused |

- Icons: the existing `train` and `route`.
- Other languages show the two new headings in English until the next translation batch.

**Changelog** (`track`, note "folds with c995"): "Opening a v0.4 save also lists lines whose route got over 5% longer and lines that lost over half their trains."

## 3. Production files
- `sim/src/track/world.rs`: the per-line note's type
- `sim/src/track/world/load.rs`: `reload_with`, `was_built`
- `sim/src/track/shunt.rs`: the shared length function, beside `line_windows`
- `sim/src/track/wasm/lines.rs`: `line_plan_info` uses it
- `sim/src/track/wasm/mend.rs`: `MendOut` keeps the note after the load
- `sim/src/track/wasm/saves.rs`: `load`, `load_changes(ran)`
- `app/src/workers/loadStopped.ts`: renamed to the next one
- `app/src/workers/ranInV04.ts`
- `app/src/workers/clockMain.ts`: `restart`
- `app/src/ui/ToolNotes.tsx`: two cases in `changeRows`
- `app/src/i18n/messages/en.json`, `app/src/i18n/context.json`
- `docs/ui-panels.md` "Save update card", `changelog/next.json`

## 4. Deleted
- `stoppedOnLoad` and its comparison, and the joining of two lists in `restart`.
- The second copy of the path length sum.
- The comment reserving kind 1 and giving kind 0 to the app.

## 5. Loading time
One extra pass over the rail lines' stored paths at each end of the load. No routing, no second decode, no extra settling.

## 6. Tests and checks
1. **One new Rust test** of the rule on plain values:
   - exactly 5% and just over
   - 4 → 1 listed; 3 → 1 not (only 2 lost)
   - half the trains exactly: not listed
   - fewer trains at the same trains per hour: not listed
   - unknown return: not compared
2. **`t6336`'s disconnected line:** add that `load_changes(&[0])` gives the stopped row. The existing `load_changes` asserts pass an empty list and keep their expected results.
3. **`loadStopped.test.ts`** moves with its file. Its helper drops running lines from `ranInV04`'s answer, so every expected list stays the same.
4. **Real saves**, from a scratch script with the tree's WASM: load every save that has a T-7491 comparison file, pass `ran` from its header, and print rows 1 and 2 with both values. Compare with the table in 2a.
5. **One game run:** open save 689ec4726e4a, which should show both new rows, and take one screenshot.

Commands: `agent_cargo.py test --full`, `agent_cargo.py wasm`, the TypeScript test, `npm run check`, `checks/held-saves.mjs` (this touches the load path), `checks/i18n.mjs`, `gates.mjs --change feature`. No benchmark.

**Stop and report if:**
- a line in the table is missing
- an extra train-loss row appears
- an existing expected result would change

**Estimate:** about 45-60 minutes for one agent. T-7455's similar build took 26 minutes, without a sim change or the real-save check.

## 7. For the orchestrator
- **T-7469:** build this first. Its plan then needs its `loadStopped.ts` parts updated.
- **T-7491's survey tool** (only in its tree) calls `load_changes()` with no argument and imports `stoppedOnLoad`. Whichever lands second must adapt it.
- Anita, 12-22: "yes those headings fine" (both headings as written in 2e).

## 8. Not checked
- What sets the 332 s and 347 s limits, and why 689ec4726e4a's two lines slow down so much.
- Whether the named lines have a usable money record. The compressed readings weren't readable here. If a record is unusable, every running or broken line counts as having run, so line 24 in 15a8f1d3c1c0 would be listed.
- 0.4's own source for the return direction. I relied on today's partner-track code and its comments.
- Whether a loop's stored direction can flip while loading.
- `GOALS.md`. The task has no goal tag.

VERDICT: PASS - simplest model found: one per-line note read before and after, one owner for every row, no repair step
