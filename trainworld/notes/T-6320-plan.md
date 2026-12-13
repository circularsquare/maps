# T-6320 plan: quick stop clicks on one line are placed together

**Calls before launch (orchestrator 13, 12-13 15:10):** the plan check's five fixes are part of the plan (notes/T-6320-check.md "gaps"): zero `word.charge` on fanned-out `applied` messages too; an all-cancelled group returns a distinct NOOP code (no history step, no post-edit work); split a group when two survivors share a station (`stand_in` reads the stored line); clear `money_short` on split; on `restart` clear only the open waiting bucket, keeping queued fold entries so refused `edited` answers fan out. L1 (sim) is T-6320; L2 (app) is its own task, launched after L1 lands. The ack for one undo per group is a-2026-12-13-95 (the work doesn't wait).

Read-only planner, 12-13, master 91dd55188. Nothing was built or run. Figures are from T-6399's boblovespi run
(notes/T-6399-boblovespi-2026-12-13.md; per-click records in
artifacts/trainworld/editbench/splits/7c8aa718+changes@20261213193543-30344.json). The earlier T-6320 plan (the
edit_bench burst mode, landed) is in git at e4d49cb5c. Paths are under `trainworld/` unless they say otherwise.

**Retitle.** Title: Quick stop clicks on one line are placed together. Context: On boblovespi's save one stop click
shows up in 1.2-1.9 s, quick clicks in 4.5-8 s (p90 8-15 s): each waits for every earlier click's 1-2 s placing.
Plan: notes/T-6320-plan.md. Goal: Quick clicks on boblovespi's save show up in about two single clicks' time,
measured beside master in the same run.

## What the burst wait is (per-click records, not the summary)
- In every burst the queue is `behind:edit toggleStop`: click k waits for the apply of clicks 1..k-1 (line 5, 0.4 s:
  the 8th click queued 7.5-14.4 s, apply 1.1-2.5 s). `clickPath` hovers are 0-64 ms: not the cause.
- The network is already built once, after the last click (clicks 1-4 share one line-path frame), so its 25-60% is
  also time spent waiting for the later clicks' applies. The last click's own network wait is 0.25-0.9 s.
- Per click besides apply: a rows state (`sEdges` 105-450 ms) and an unlapped `its own ground and masks` wait
  (100-1,900 ms, near 0 for single clicks). Both are paid once per edit message, so fewer messages pay fewer.

## Simplest model and invariant
**Invariant: the worker never holds two unstarted plain stop clicks for one line. A click that arrives while
another click on that line waits (not yet started, and no other edit queued after it) joins it, and the joined clicks
are placed with one commit: one re-order, one route, one turnback plan, one rows state, one undo step.**
- Each joined click still flips its station against the stops the clicks before it left (today's T-4114 rule), so a
  station clicked twice in one group comes out as it was. The panel and markers still change at each press
  (stopRowGuess.ts, stopMarkers' guess): nothing on the page changes.
- **Why nothing simpler.** Joining the clicks into one undo step while placing each in turn (the `join_edit` route)
  keeps every apply: no time saved. Placing them on the page as one `setStops` can't work: where an added station goes
  is the worker's pick. A faster single apply alone would need to fall under the click gap (0.4 s) to stop the queue,
  about 4x the cut T-6399's single-click work is chasing; joining bounds the wait whatever an apply costs.
- **Where the join lives: the worker's queue, not the page.** Every click keeps its own post, seq and answer, so the
  page, `pending.ts`, the stop queue (world.ts) and edit_bench's per-press matching are untouched. Joining on the page
  (hold clicks until the one out is answered) would add a round trip and a network step per group and break the
  bench's press-to-post matching.
- **Undo.** The sim's history gets one step for a group (one commit); taking back one click alone would need that
  click's in-between line, which is the work the join skips. So Ctrl+Z takes back the whole group. Which clicks group
  depends on timing. That is a rule a player can notice: an ack for her (below).
- **Its lie.** Added stations of a group get their slots one after another on the line without re-ordering in
  between; the commit re-orders once. In rare shapes the final order can differ from placing them one by one (both
  are orders the game itself would pick); never a reshuffle on screen.

## What the player will see, step by step (eight clicks 0.4 s apart on line 5, as the bench does)
**Before.** (1) Each press: the marker changes, the row hides or a grey row appears where the line passes, the click
sound. (2) About 1.6-2 s after the first press its real rows arrive; the others follow one at a time, each 1-2 s after
the last, the eighth 8-15 s after its press. The list redraws once per click. (3) The line on the map moves once, after
the last click is placed. (4) Ctrl+Z takes back one click at a time.
**After.** (1) The same at each press. (2) The first click's real rows arrive as before. The clicks made while it was
being placed arrive together one placing later, the rest together after that: worked from the run's applies, each
click's real rows about 2-3.5 s after its press (today 4.5-8 s median), the list redrawn once per group. (3) The line
on the map moves once, sooner. (4) Ctrl+Z takes back a group, then the first click. (5) A group with a station that
has nowhere to go, or that needs new crossovers, is placed click by click as today (that rare group no faster).
A single click: unchanged.

## A single click's 1-1.6 s apply: separate, T-6399's rest
- `apply` is the sim's `toggle_stop`: the removal or slot pick, then `commit_runs` -> `commit_line_in`:
  `order_table.rs#quickest_runs` (hop table; `kept.rs#note_model_change` throws it away after any edit whose dirty set
  holds an edge or node), `commit_order`'s whole-line route, `run_line_turnbacks_kind` and `with_detour_offer`. On
  boblovespi's interlined lines each whole-line route searches shared track; her own NYC save (own track per line)
  applies in 40-250 ms. Leads, unmeasured: the hop table cold on every click (82 searches for line 5) if a stop click's
  dirty set holds nodes (station spreads), and several whole-line routes per commit.
- `sEdges` (93-449 ms) and `rows` are the rows state after apply (clockMain.ts#buildState(true)), timed with nEdges 0,
  so the time is in `stateRows.begin` (`lines_info`, the touched reads), not edges.
- The join doesn't touch a single click. That is T-6399's rest; I'd retarget it to boblovespi's save (her 12-13), first
  a native probe on that save splitting `toggle_stop`'s apply (as T-6342 L1's probe did), and `sEdges` with it.

## Two landings (about 110 min together, over the 90 min cap)
**L1, the sim's grouped click (Neon, sim only, about 55 min).**
1. `sim/src/track/wasm/lines.rs#toggle_stops` (new, in the `#[wasm_bindgen]` block beside `toggle_stop`): one station
   -> `toggle_stop`. More: drop stations clicked an even number of times (survivors in the order of their last click;
   none left -> 0, nothing changed). Refuse to group (a code the worker reads as "split", the model untouched) for a
   bus, ferry or exact line, or an added station `add_stop` would treat as a stand-in tap or a port clash (asked
   without committing: `stand_in_tap` itself commits). Walk the
   survivors on one `LineData`: a stop -> `removal_runs` without it; else `best_runs` -> None means split. After each,
   `sync_stops` so `stops` matches `runs`. Then one `commit_runs`, kind Add when any station was added (allow_dup off),
   else Removal. Anything but Ok(0) -> clear the crossover offer and issues, return split.
2. `lines.rs#best_runs`: the kept pick (`stop_pick`) is read and written only when `d.runs` is the stored line's runs.
   Today a modified `d` with an unchanged model would read a hover's pick priced on the old line (the 2nd+ added
   station of a group). One owner, keyed by what it was priced on.
3. Tests, `sim/src/track/wasm/stop_edit_tests.rs`, fixture `y_line()` (as `t6345_click_reuses_hover_pick`):
   `t6320_group_is_one_step`: remove one stop, add a branch station, remove another in one call: stops are the old
   set minus two plus one, one undo gives back the line exactly (stops, runs, path), one redo the grouped line;
   `t6320_twice_clicked_drops_out`: the same station twice: nothing changes, no history step;
   `t6320_split_changes_nothing`: a group with a station that has no slot returns split; line data, history depth,
   crossover offer and stop pick as before; `t6320_hover_pick_not_read_off_line`: hover station X, then a group whose
   first flip changes the line and whose second adds X: X's runs are priced on the changed line (equal to a fresh
   pick, no `Bound::Check` stale-pick assert).
4. Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (slot picks feed commits), then
   `node trainworld/checks/gates.mjs --change feature`. Stop rule: a test outside these four changes its expected
   result: stop and ask.

**L2, the worker joins queued clicks (Neon, app only, about 55 min, after L1).**
1. `app/src/workers/protocolEdits.ts#EditOp`: `toggleStops` (line, stations, autoFast), made only by the worker.
   `editTraits.ts#TRAITS` as `toggleStop`'s; `clockWord.ts#LINE_PATH_OPS` gains it; `clockEdits.ts#apply` calls
   `toggle_stops` (through `withAutoFast` as `toggleStop` does) and maps split to a new `FOLD_SPLIT` result.
2. `clock.worker.ts#onmessage`/`#enqueue`: the waiting click is a plain `toggleStop` with `rows`, queued and not started,
   with no edit queued after it. A new plain click on the same line, same game and same `autoFast` joins it (kept in a
   fold table by the waiting seq, with each click's seq and sent time) and is not queued. Any other edit queued clears
   the waiting click; so does its processing starting. `cs.editsQueued` counts the group once.
3. `clock.worker.ts#processMessage` (the queue's step): a waiting click with joined ones is processed as one
   `toggleStops` message under its own seq. `handleEdit`, right after apply, on `FOLD_SPLIT`: sends nothing and marks
   the fold split; the step then processes each original click message in order, as today.
4. `clockState.ts#send` (one owner for every answering path: noop, refused, rows-first `answer`, `failAnswer` after a
   panic): an `applied` or `edited` for a seq with joined clicks is also sent for each joined seq, with charge 0, no
   crossover offer and `ms.queued` from that click's own sent time plus `folded`; the fold entry goes with the
   group's `edited`.
5. Check (budget "Edit speed"): typecheck; one `play.mjs` run on the real NYC save: four quick clicks on one line,
   every press answered, the answers' `ms.folded` show a group, one Ctrl+Z gives back that group's stops.
   `node trainworld/checks/gates.mjs --change fix`.
6. Docs: docs/architecture.md, the stop-click rows paragraph (joined clicks, one commit, one undo step); DECISIONS
   (Map and UI, 12-13, T-6320: the group and its undo); a raw changelog item ("Quick stop clicks on a line show up much
   sooner"), the orchestrator's call.

## Readers, from a search (one owner each)
| What | file:line | Owner |
|---|---|---|
| `toggleStop` op (unchanged; `toggleStops` beside it) | protocolEdits.ts:235; lineTool.ts:353; clockEdits.ts:445; editTraits.ts:123; clockWord.ts:28; world.ts:56; buildSound.ts:33; editCap.ts:97; lineToolAhead.ts:79; edit_bench.mjs:127, :784; checks t3734-stops-out.mjs:45, t5419-tallinn-invariants.mjs:339, :443, :454, :493 | protocolEdits.ts |
| the worker queue | clock.worker.ts:207 `onmessage`, :209 `enqueue`, :230 `processMessage`, :623 `handleEdit`, :924 `MESSAGE_HANDLERS` | clock.worker.ts |
| `cs.editsQueued` | clock.worker.ts:210, :212; clockQueries.ts:94, :95 (loopTiers skipped while an edit waits) | clock.worker.ts |
| `send` (fan-out) | clockState.ts:308; per-seq answers read at clockClient.ts:1331 `applied`, :1342 `edited` | clockState.ts |
| rows a task later | clock.worker.ts:105 `rowsSoon`, :122 `rowsOwed`, :749-750 | clock.worker.ts |
| per-click `work` | edit_bench.mjs:252 (`ms`), :413 `splitOf` | worker's answer |
| `stop_pick` | lines.rs:1026, :1034 (`best_runs`); kept.rs:486; buildings.rs:244-254; perdir_tests.rs:83-92; stop_edit_tests.rs:61 | `best_runs` |
| `best_runs` | lines.rs:1055 `add_stop_with`; new `toggle_stops` | lines.rs |
| `removal_runs` (called, unchanged) | lines.rs:338 `take_stop`, links.rs:1233; new `toggle_stops` | lines.rs |
| `toggle_stop` (unchanged) | clockEdits.ts:446; lines.rs:304 `click_path`; runs_tests.rs:428; mend_tests.rs:423, :442; perdir_tests.rs:86; plats_tests.rs:779; scan_tests.rs:44, :47; stop_edit_tests.rs:55, :70 | lines.rs |

## Deletes
- Nothing in code. docs/architecture.md's "clicks already queued are applied first and share one rows state" is
  rewritten to the group rule.

## Edit time and derived state
- No whole-world scan in a loop over stops, pairs or lines. A group of k clicks: one commit (re-order, route,
  turnbacks), one bounded slot pick per added station, one `removal_runs` per removed one, one rows state; today k of
  each. A split group pays one wasted pass of slot picks, then today's path. Single clicks: unchanged code path.
- Derived state: the fold table (waiting seq -> joined seqs), alive from a click's arrival to its group's `edited`;
  cleared by the split path, and on a new game with the queue. The kept pick gets no new state, a tighter key.

## Measuring (orchestrator, a Sonnet bench builder, after L2)
`bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --save C:/Users/anita/Downloads/trainsworld-new-york-boblovespi-day-511.save --only stop,burst --steps --runs 3"`
on the tree and on master, same session. Stop rules, both against master in that session: (1) burst panel rows median
not below master's: stop, report each click's `folded` and queue split; (2) single stop rows (remove, add) more than 20%
above master's (her T-6311 rule; the path is unchanged): stop, report. Expected (worked, not measured): burst panel
rows median about 2-3.5 s against 4.5-8 s, about 55-65% off; p90 about 3-4 s against 8-15 s.

## Production files
- L1: `trainworld/sim/src/track/wasm/lines.rs#toggle_stops#best_runs`, `trainworld/sim/src/track/wasm/stop_edit_tests.rs#t6320_group_is_one_step#t6320_twice_clicked_drops_out#t6320_split_changes_nothing#t6320_hover_pick_not_read_off_line`
- L2: `trainworld/app/src/workers/protocolEdits.ts#EditOp`, `trainworld/app/src/workers/editTraits.ts#TRAITS`,
  `trainworld/app/src/workers/clockWord.ts#LINE_PATH_OPS`, `trainworld/app/src/workers/clockEdits.ts#apply#FOLD_SPLIT`,
  `trainworld/app/src/workers/clock.worker.ts#onmessage#enqueue#processMessage#handleEdit`,
  `trainworld/app/src/workers/clockState.ts#send`, `trainworld/docs/architecture.md`, `trainworld/DECISIONS.md`
- Read only: wasm/platforms.rs (`commit_runs`, `commit_line_in`), order_table.rs, stopRowGuess.ts, game/world.ts.

## Asks
- Ack for her (rule a player can notice): "Quick stop clicks made while the game is still placing an earlier one are
  placed together, and one Ctrl+Z takes the group back." Work needn't wait; per-click undo would cost the speedup.

## Estimate
From landings.jsonl and launches.jsonl: T-6123 (+169/-204, sim) 82 min; T-6273 (+73/-36) 27 min; T-6342 (+197/-44)
120 min; T-6283 L3 (+380/-18) 101 min. L1 about 70 lines with four tests and `--full`: about 55 min. L2 about 60 lines,
typecheck and one game run: about 55 min. Then the bench builder's two runs, about 40 min. Builder: Neon for both.

VERDICT: simplest
