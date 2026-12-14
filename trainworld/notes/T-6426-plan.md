# T-6426 plan: measure grouped stop clicks on boblovespi's save

Read-only planner, 12-13, master 9cc2e911c. Nothing was built or run. The code for T-6426 is already on master
(f4fc130f9, landed with `--left T-6426`; it is L2 of notes/T-6320-plan.md, whose L1 `toggle_stops` is 730426137).
What is left is the task's own Context: time quick stop clicks on boblovespi's save beside master in one session, and
judge the Goal. So this is a measuring landing with no production code. Paths are under `trainworld/` unless they say
otherwise.

## Simplest model and invariant (as landed; restated so the run can check it)
**Invariant: the worker holds at most one waiting (unstarted) group of plain stop clicks; a click on the same line,
game and automatic-speed setting joins it, any other edit or the group's start closes it, and the sim places a group
with one commit.** So a click waits for at most the rest of the message being processed plus its own group's
message: two placings, whatever one placing costs.
- Why nothing simpler: this is already the simplest form (notes/T-6320-plan.md "Why nothing simpler"). A worker-side
  change cannot do better than two placings for a click that lands while another is being placed; only a cheaper
  placing can, and that is T-6454.
- Her 12-13 on a-2026-12-13-95: "build it a future proof way so changing routing in the future is unlikely to break
  it". It holds: the worker only groups; `lines.rs#toggle_stops` flips with the same `without_station` and `best_runs`
  a single click uses and commits through `commit_runs`, and anything it can't group goes back click by click.

## What the burst wait should look like (worked from T-6399's per-click records, not measured)
Records: artifacts/trainworld/editbench/splits/7c8aa718+changes@20261213193543-30344.json (pre-group master, clock
running). Line 5, 0.4 s gaps: each burst's first click (always alone) shows its rows at 1.8-2.1 s; later clicks queue
1.3-14.4 s, apply 1.1-3.6 s each, and some wait 1-1.9 s more for ground and masks per message.
- After: click 1 alone (about 2 s); clicks 2-6 arrive while it is placed and go as one group (remove B and add B
  cancel; survivors remove C, remove D, add A); clicks 7-8 form a third group (two slot picks, one commit). Worked
  panel rows: about 2, 4.1, 3.7, 3.3, 2.9, 2.5, 4.6, 4.2 s, median about 3.5 s against 8.0 s. Two lone clicks under
  the same running clock are about 3.8 s, so the Goal is expected to be met, near its edge.
- 1.5 s gaps: groups of about two form (each message takes longer than 1.5 s on this save); expect a smaller gain.
- The risk to the Goal: a group with several added stations pays one slot pick per added station (`best_runs`)
  plus one commit, so a mostly-add group costs more than one click. That excess is the single placing's cost.

## Steps (a Sonnet bench builder, `tools/builder.py new`)
1. Two throwaway trees at master's tip: `node trainworld/checks/agent-tree.mjs new t6426m` (untouched) and
   `... new t6426ref`. In t6426ref only, turn the join off in `app/src/workers/clock.worker.ts#enqueue`: the
   `msg.rows && msg.op.op === "toggleStop"` test made false, so every click goes straight to the queue, exactly as
   before f4fc130f9. Not a tree at f4fc130f9^: dcddd411b (hover test-clicks one platform) and 9cc2e911c landed since
   and change what runs between presses, so only the join would not be the difference.
2. Same session, one after the other, each held:
   `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node .tw-trees/<tree>/trainworld/tools/edit_bench.mjs --save C:/Users/anita/Downloads/trainsworld-new-york-boblovespi-day-511.save --only stop,burst --steps --runs 3 --label t6426-<m|ref>"`
   (the same save and flags as T-6399's run, notes/T-6399-boblovespi-2026-12-13.md).
3. Write the table into notes/T-6426.md (new section "boblovespi, master vs joins off"): per build, single remove and
   add (shows, built), each burst row (gap, line: panel rows median and p90, line path median and p90), leave Edit
   stops; and per burst click on master: `folded`, `queued`, `apply`. Then remove both trees
   (`agent-tree.mjs remove t6426ref --force`, it holds the throwaway edit; `remove t6426m`).

## Stop rules (all against t6426ref in the same session)
1. Master's 0.4 s burst panel rows median, on either line, not below ref's: stop and report each click's `folded`,
   `queued` and `apply` (a join that never formed shows `folded` missing).
2. Master's single stop click rows (remove or add) more than 20% above ref's (her T-6311 rule; the only change on
   that path is one task yield per new group): stop and report.
3. A burst press with no answer (the bench throws "sent no edit"), or master's "toggleStop with line path" count below
   ref's, or "stops differ after burst" on master but not ref: stop and report the press and its record.

## Judging the Goal
Goal met when master's 0.4 s burst panel rows median, on each line, is no more than twice the median of master's own
lone first clicks of those bursts (same running clock, same run). Report the paused single-click shows beside it.
- Met: the orchestrator closes T-6426 and adds the raw changelog item (below).
- Not met but rule 1 passed: the excess is the group's placing (slot picks plus commit), the lever T-6454 already
  holds; the orchestrator closes T-6426 with `--rest T-6454` and the per-click figures go to T-6454's notes. No
  worker change: by the invariant the worker wait is already two messages.

## What the player will see
Nothing new from this task: the grouping shipped to master in f4fc130f9. On a big save, stop clicks made while the
game is still placing an earlier click on the same line show up together, one placing later, and one Ctrl+Z takes
that group back (her yes on a-2026-12-13-95). A single click is unchanged.

## Not asked for
- Hold the trips recalculation while stop clicks keep coming, and start it about 1 s after the last click (notes/
  T-6311-survey.md idea E)? On a running clock each click's message also waits for ground and masks and the trip
  snapshot; holding them would trim the later groups, but trips would update a moment later than today. Bench first,
  so only if the burst rows still miss.

## Readers, from a search (one owner each)
| What | file:line | Owner |
|---|---|---|
| the join (`queueStop`, `cs.waitingStop`) | clockState.ts:311, :312, :319, :420; clock.worker.ts:213, :215, :220, :221; clockMain.ts:769 | clockState.ts#queueStop |
| a group's message and split retry | clock.worker.ts:226 `processStops`, :229, :233, :690 (`FOLD_SPLIT` in `handleEdit`) | clock.worker.ts |
| per-press answers (`cs.stopFolds`) | clockState.ts:327, :329, :421 (`send` fan-out) | clockState.ts#send |
| the sim's group | lines.rs:297 `toggle_stops`; clockEdits.ts:444; stop_edit_tests.rs:64, :79, :96, :105, :117, :121 | lines.rs |
| plain clicks posted at once | lineTool.ts:280 (`sendStopEdit`), :353; world.ts:140 | world.ts#sendStopEdit |
| the bench's burst reads | edit_bench.mjs:764 `fireClicks`, :768 `editsOf`, :772 press match, :777 `splitOf`, :784 line-path count, :793 `restored` | edit_bench.mjs |

## Deletes
- Nothing. The reference tree's edit is never landed; the tree is removed in step 3.

## Edit time and derived state
- Edit time: nothing added; no production code changes.
- Derived state: none new. The landed fold table (`cs.stopFolds`, waiting seq -> joined clicks) lives from a group's
  start to its `edited` answer or its split; `cs.waitingStop` is cleared by another edit, the group's start and
  `clockMain.ts#restart`.

## Production files
- None. Notes only: `trainworld/notes/T-6426.md` (the run's table). Throwaway, not landed:
  `.tw-trees/t6426ref/trainworld/app/src/workers/clock.worker.ts#enqueue`.

## Done command and tests
- The two `edit_bench` runs in step 2; no new tests (the sim's group tests in stop_edit_tests.rs and T-6426's NYC
  probe in notes/T-6426.md already cover correctness). Fixture: boblovespi's day-511 save, listed in
  docs/test-scenes.md "Her saves".
- Changelog (orchestrator's call, only if the Goal is met): "Quick stop clicks on a line show up much sooner".

## Estimate and builder
- About 50 min: bench6399b's one boblovespi run took 20 min (agent-tokens.jsonl), two runs plus two trees and the
  note; t6320b's two-run measuring stage took 73 min with a hold wait. Builder: a Sonnet bench builder
  (`builder.py new`), as the task's Context says. No Astra or Neon run: nothing in app/ or sim/ lands.

VERDICT: simplest
