I couldn't save this as a plan file because writing is turned off in this session, so the whole plan is below. I made no edits; I only read code and ran read-only git commands.

# T-5912 plan: one owner writes a count line's trains (design round after the Opus "redo simpler")

Written against tree t5912 (base 21689231a). For the files below, that base matches master ea34d157c except load.rs:66, which is a different function. Line numbers are the base's; the tree's diff moves kept.rs down 28 lines after :292 and history.rs down 7 after :1325. Paths are under `trainworld/sim/src/track/`. Nothing here was run.

## Simplest model and invariant
- **Invariant:** a count line's service `trains` are written from its counts in exactly one function, `TrackWorld::trains_from_counts`, and that function notes every line it moves. A count line is one that passes `settled_line` (settle.rs:495-497: live line, counts set, not daily, service ok). No other line ever gets its trains from the counts.
- **Two callers:**
  - the end of `settle_counts`;
  - the restore branch of `services_settle`. That branch puts a settled state back instead of settling again (T-3646), so it ends the way a settle does.
- **`put_back_run` loses its copy instead of calling the owner.**
  - Its loop (history.rs:626-635) runs just before `services_begin` (:691, then :700).
  - `services_begin` adds every put-back line to `schedules` (:1221-1222). Its `update_scoped` (:1257) then rewrites `trains` for every ok rescheduled line (build.rs:748-758) before anything can read them.
  - The settle that follows writes the counts through the owner. The only error path (:1197) reloads the whole service.
  - So the loop does nothing for ok lines. For broken and daily lines it writes counts they should never get, which is the same drift as the restore branch.
- **Daily lines keep their own writer.** `sync_daily_rates` (load.rs:567) now notes every line whose rate *or* trains it moved. This answers review finding 3: the tree noted only the trains.
- **Why not store the trains once** (drop the service copy and read the counts directly):
  - daily lines take their trains from their departure lists;
  - lines with no counts take them from the build;
  - the weekend service's trains are the weekend counts, which are only in the network during `settle_weekend` (settle.rs:750, :797).
  - Readers would need one accessor per kind of service, and about ten readers would change. That is a structural `LineSvc` change for the same invariant. With one writer, the copy can't drift.
- **Expected cause:** line 0 is a line the check's random edits broke (`breakLine`). A broken line's service is `LineSvc::default()` (build.rs:316-317): not ok, with 0 trains. The settle skips it, and the restore branch then gave it its counts. Step 2 confirms this first.

## Steps
1. **wasm/kept.rs: keep the tree's clearer report, without a second copy of the key layout.**
   - `LineMoney` (:84-90) gets named fields instead of `key: [u64; MONEY_KEY]`:
     - `flags: u64`, `cars: u32`, `trains: [u32; SLOTS]`, `round_trip: [u64; SLOTS]`, `run_len: u64`, `run_factor: u64`;
     - `net: Option<(u64, Option<[u32; 5]>, [u32; SLOTS])>`;
     - `weight: f64`.
   - Floats stay as bits, so comparisons are unchanged bit for bit.
   - `line_money` (:261-293) fills the struct and loses its `put` closure.
   - The report becomes `format!("line {l}'s money ({was:?} -> {now:?})")`, so the tree's `money_diff` goes.
   - Keep the tree's `unnamed: Option<String>`, the line-count case and `take_unnamed`.
2. **Confirm the cause before changing any writer.**
   - Put world/history.rs back to the base version in the tree, run `agent_cargo.py wasm`, then run the check once.
   - The failure line now prints line 0's `flags`; bit 0 is the service's `ok`. Record it in notes/T-5912.md.
   - **If bit 0 is 1, stop and report.** That would mean a working count line was left at its build's interim count with no settle after it. That is a different fault, and the owner would only name it.
3. **world/settle.rs: add the owner** `pub(super) fn trains_from_counts(&mut self)` next to `settled_line`.
   - It lists the lines where `settled_line(l)` holds and `svc.lines[l].trains != net.slot_trains(l)`, writes `slot_trains` into them, and calls `self.svc.note_changed(&moved)`.
   - `settled_line` reads `self.svc.lines.get(l).is_some_and(|s| s.ok)`, so the owner is safe on any line count.
4. **world/settle.rs `settle_counts`:** lines :1002-1005 become `self.trains_from_counts();`.
   - It covers the same lines as before: `all` (:818) uses the same filter, and nothing in between changes a line's ok flag, whether it has counts, or whether it is daily (`update_scoped` at :981 rebuilds no line).
5. **world/history.rs restore branch:** the loop at :1324-1328 (including the tree's `trains_moved`) becomes `self.trains_from_counts();`. The `sync_daily_rates()` call and `note_changed(l)` stay as they are.
6. **world/history.rs `put_back_run`:** delete lines :626-635. `note_changed(&lines)` at :640 stays, because the rates it puts back are part of the money.
7. **world/load.rs `sync_daily_rates`:**
   - Collect the lines whose `line_tph` or `trains` moved, comparing before writing, and note them once at the end.
   - Keep returning the rate-moved list, which settle.rs:231 needs.
   - This replaces the tree's per-line note at :584.
8. **New test** in tests.rs next to :757, `undo_leaves_a_broken_lines_trains_alone`:
   - Setup: `y_junction([10.0, 6.0, 3.0], false)`, then `Op::DeleteEdge { id: 1 }` to break line b. Assert b is broken, its service is not ok, and its counts are set.
   - Then double line a's high count with `TrainCounts` and undo (as at :749-752).
   - Assert b's trains are unchanged, and every line that passes `settled_line` has `trains == slot_trains`.
   - It must fail on the base version of history.rs. If it passes there, the undo isn't reaching the restore branch; use the Construct-all quote on a `TrackApi` instead, with the helpers in kept_tests.rs.

## Readers, from a search
- **`LineSvc::trains` (service.rs:199).**
  - Writers: `trains_from_counts` for count lines; `sync_daily_rates` for daily lines; the build for every other line, and for every working line between a build and its settle (build.rs:665 and :757, noted at :783-785).
  - Readers:
    - kept.rs:271: the money key. It reads every line with no filter, which is where the drift showed.
    - edits.rs:1166 `line_car_value`: running lines only.
    - money.rs:440 `line_train_cost`: through `svc_line`, which keeps only ok lines (wasm/service.rs:924-937), and only lines not running.
    - money.rs:626 `cars_needed_with`: running lines only; daily lines from their departures.
    - schedule.rs:276 and :366: only lines with no counts.
    - schedule.rs:457 `line_rows` and wasm.rs:669 `line_summary`: through `svc_line` (ok only).
    - snapshot.rs:564 `line_trains_now`: ok only.
    - service.rs:432 `untimed`: ok and running only.
    - load.rs:557: ok lines with no counts.
    - bin/realsave.rs:726 is a tool; daily.rs:512 is a test.
  - Every reader a player sees skips lines whose service isn't ok, and `running` is only set on ok builds (build.rs:383).
- **`settled_line`** (owner settle.rs:495): read at settle.rs:532, :566 and :818, plus the new owner.
- **`sync_daily_rates`** (owner load.rs:567): called at settle.rs:231, :235 and :246, history.rs:1329, and load.rs:104 and :108.
- **`put_back_run`** (owner history.rs:619): called only at history.rs:691.
- **`LineMoney`** (owner kept.rs:84): read in kept.rs at :261-293, :862, :878-889, and for its weight at :883, :971, :1123 and :1183. Nothing outside kept.rs reads it.
- **`unnamed` / `take_unnamed`** (owner kept.rs:118 and :523): read at money.rs:260 and :262. kept_tests.rs:136 looks for "nothing naming it", which the new text still contains. No check, app or tool file matches the message text.

## Deletes
- history.rs:626-635: `put_back_run`'s trains loop.
- history.rs:1324-1328: the restore branch's loop, including the tree's `trains_moved`.
- settle.rs:1002-1005: the settle's copy.
- kept.rs:257-258 `MONEY_KEY`, the `put` closure (:263-268), and the tree's `money_diff`.
- load.rs: the tree's per-line note, folded into one note at the end.

## What the player will see
Nothing, and no player-visible money figure changes: cash, running costs, cars to buy, the Construct-all quote, a planned line's train cost, and the train counts in the line panel all stay the same.
- The only lines whose trains change are broken lines, and every one of those figures skips them. Their trains now stay at 0 after an undo or a quote instead of jumping to their counts.
- Working lines get the same trains as before.
- `put_back_run`'s write was always overwritten before anything read it.
- If step 2 finds a working line instead, the plan stops there.
- No player text and no changelog item.

## Edit time
- The owner makes the same single pass over the lines that the two copies make today, and `put_back_run` loses a loop.
- `sync_daily_rates` adds one push for each daily line that moved.
- Comparing `LineMoney` costs the same as comparing the array did, and the report's text is only built when the check fails.
- No whole-world scan inside a loop over stops, pairs or lines, no skipped cache, and no whole-save work per edit or preview.

## Derived state
A count line's service `trains` is a copy of `net.slot_trains`. It is kept in step in one place, `trains_from_counts`, at the two points where service work ends. Between a build and its settle, the build's interim value stands and the build notes it. The copy stays for the reasons under "Why not store the trains once".

## Production files
- wasm/kept.rs, world/settle.rs, world/history.rs, world/load.rs.
- tests.rs (test only).
- notes/T-5912.md (step 2's result and the invariant).
- No docs change: docs/architecture.md:225 means the counts, which `put_rates` still puts back.
- Overlap with other trees:
  - platform-seams-2 edits other functions in history.rs and load.rs, so the rebase is clean.
  - balloon-kind changes 3 lines of tests.rs.
  - No other tree touches these files.

## Done command, tests, fixture
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (the default suite; no routes or capacity move).
- `agent_cargo.py wasm`, then `node trainworld/checks/incremental-state-rows.mjs` (about 30 s). It must pass, with the tree's extra notes gone.
- `npm run check --prefix trainworld/app` and `node trainworld/checks/gates.mjs --change fix`.
- Fixtures: `y_junction` (tests.rs:627) plus `DeleteEdge { id: 1 }` (tests.rs:761-762), and the TrainCounts-then-undo pair from tests.rs:749-752. The real case is the check's seed 4.
- Budget: the "Trip figures, sim" row, without `--full`. The orchestrator's NYC figure diff at landing should show no line moving.
- Opus reviews at "Code written", since money is one of her must-haves.

## Estimate and builder
- Similar fixes, launch to landing: T-5857 took 70 min, T-5866 75 min, T-5678 59 min.
- This one is about +45/-70 lines plus one extra WASM build for step 2: **45-60 min**.
- Builder: resume the t5912 Gemini Neon agent, which already has this code and the check in context; Opus reviews.
- One landing. No `LineSvc` or `Network` fields change.

**For Anita:** no money figure she can see changes.

VERDICT: simplest
