# T-6806 plan: building a station is as quick as on live

**Call made mid-build, 12-20 06:31 (orchestrator, answering t6806's question 1):** The brief's budget applies: the edit-speed row, one edit_bench run on NYC on your tree's new build (--only station --steps, with the step 1 fields). Build only your tree; no reference checkouts or other dists. Do step 1 and the 8 ms slice change, then that one run. Add 2b only if that run shows the name landing mid-build on any sample; otherwise skip it and say so. Report the run's figures beside the historical live and master figures from notes/T-6801-bench-live.md and -pass2.md, and ask in your report for the same-session tree/master/live comparison: I build the dists and a bench builder runs it under the core hold. Question: "Approved plan requires pre-change dev run for 2b and same-session tree, master and live dist runs. Brief caps at one new NYC run and permits only tree build, no reference checkouts. Which budget and commands apply? Recommend you supply reference dists and authorize plan runs or handle those via builder. If only one run, recommend skipping 2b absent evidence and comparing new dist to historical live."

**Call made mid-build, 12-20 06:33 (orchestrator, answering t6806's question 2):** Yes: your one run is a post-change Vite dev --steps run on your tree, for the step 1 fields and the 2b decision. The production comparisons are the bench builder's, which I arrange from your report. Question: "clockPost.ts sends stateTiming only under import.meta.env.DEV. A perf dist will omit tasks, settleWall and gaps needed for 2b. Recommend one post-change Vite dev --steps run here for 2b and your builder does production comparisons. Or should I run the production dist here with those fields absent?"

**Call made mid-build, 12-20 06:40 (orchestrator, answering t6806's question 3):** Keep waiting on the hold: it queues until 4 cores are free, and two Rust builds holding 6 cores (my landing's and t7106's) end within minutes. No fallback; the dev run stays yours. Wait with wait.mjs on its log if it helps, no sleep loops. Question: "The exact bench_hold.ps1 -Cores 4 invocation for node trainworld/tools/edit_bench.mjs --save nyc --runs 3 --only station --steps printed hold: -1 physical cores = logical (mask 0x0) and is waiting on another hold. If it cannot claim any cores I recommend handing the dev run to your builder too, with 2b pending. Is that the preferred fallback?"

**Call made mid-build, 12-20 07:05 (orchestrator, answering t6806's question 4):** The hold lock is free now (I just opened it; pid 24292 is gone and the name in the file was stale text from an old hold). Retry the identical bench_hold command once. If it again waits 30 minutes or the mask is 0x0 with no cores given, stop and report the hold's full output. Question: "The 30-minute hold wait expired with another bench hold is running pid 24292 since 19:27:39 b7187. No game or measurement started. Can you verify the holder is live and the zero mask issue and advise whether to retry the identical hold or hand off? I recommend retrying only once the lock is available."

**Call made mid-build, 12-20 08:42 (orchestrator, to t6806):** The bench is done (a Sonnet bench builder, results in your notes/T-6806.md under "## Production comparison (b6806b)"): NYC, one session, station built live 78 ms, tree 84 ms (+8%; first tree run 72 ms), master 115 ms; station shows live 16, tree 17. The goal (within 20% of live) is met. Step 2b is skipped, as the 06:31 call allows when there's no evidence the name lands mid-build: say so in your notes. Update notes/T-6806.md with that, make sure the DEV timing fields you added stay or go as the plan says, run the gates again, and report with Fate: done if nothing else is left. No new benchmark runs.

Rewritten 12-20 against master 6526d3297 and live 0.4.7.4 (tag v0.4.7.4, a hotfix branch off 0.4.7.1 of 11-26; bench
build bench/v0.4.7.4, 882d5358c). Read only: code, git, the edit ledger and the 12-17 split. Nothing was built or run.
Paths are under `trainworld/` unless they start with `app/` (= `trainworld/app/`).

**This replaces the 12-17 plan** (a station's name throwing away a begun state). Its step 1 (notes/T-6806-split.md)
neither confirmed nor refuted that restart, and its slow cluster (264-543 ms) did not show. This plan fixes a step
master added that live does not run; the restart fix stays only as a branch step 1 can turn on.

## What the number is, and where master's extra sits
- edit_bench.mjs:594-595 places a station on blueprint track just drawn on open ground: no line runs on it.
  `station: built` is the input to the first frame after the first `r.setNetwork` following the edit's word.
- The 12-17 split (NYC, perf dists, same session; ms per sample, master / live):
  - word: 23, 24, 20 / 31, 18, 17. Equal.
  - word to netIn: 131, 73, 87 / 81, 38, 38.
  - the state's own work, stateMs rows + net: 53, 30, 28 / 47, 17, 13 (master +6, +13, +15).
  - the rest of word to netIn (follow-up wait, owed train work, time between pieces): 78, 43, 59 / 34, 21, 25
    (master +44, +22, +34).
  - netIn to built and the page's take and setNetwork: equal.
- So about three quarters of master's extra is in the worker between pieces, not in the pieces' work.

## The step master added (found by reading)
- **Live** (clockFollowUp.ts `followSteps`, clockMain.ts `stateSteps`): the owed train work in one task
  (`settleOwed`), the rows whole (`buildState`), then 6 network tasks. About 8 tasks.
- **Master** runs the same work as about 15 tasks, each a `setTimeout(0)` from inside the last:
  - T-4442 (11-28): the owed train work in up to 5 (`settle_owed_step`: trains noted, services begun, weekend copy,
    settle, timing), then `settleOwed`'s own. A station is answered owed (`commit_local`), and its patch settles
    only when a line's path moved (clockPatch.ts `mapPatch`), so on fresh track all run.
  - T-6717 (12-16): the rows in 4 (`buildStateSteps`: read, tables, marks and track, rest), plus a stamps slice loop.
  - the same 6 network tasks.
- On NYC these pieces are 1-15 ms each, so most tasks end with little work done. A task boundary costs whatever
  else the worker runs there, and nested timers past the fifth wait at least 4 ms (HTML timer rules; step 1 shows how
  much it bites). Seven extra boundaries at 3-6 ms each matches +22 to +44 ms.
- On her Asia save the same pieces are 100-450 ms each (notes/T-6717.md), which is why they were split.

## Simplest model and invariant
- **Invariant: a follow-up task ends only after `STEP_SLICE_MS` (8 ms) of work, or when the work is done.** The pieces
  mark where a task *may* end; `pump` alone decides where one does.
  - This is the rule the boarding steps already follow (clockDemand.ts `editSteps`, "8 ms of them a task" in
    docs/architecture.md). No new number.
  - A small save's state takes a few tasks; a big save's pieces each still take their own, since each is over 8 ms.
  - The longest a waiting edit or preview waits grows by under 8 ms of work at most.
- **Why nothing simpler works:**
  - Taking the yields out again (one task for the settle, the rows whole) undoes T-4442 and T-6717 on big saves.
  - Pieces sent by a message (MessageChannel) instead of a timer skip the 4 ms floor but keep 15 boundaries for
    other tasks to slip into, and `schedulePiece`'s retry while edits are queued would spin without a timer.
  - The name restart, if real, costs on live too; it is not what master added.
- **Track rules:** none touched. Rows added 0, removed 0.

## Step 1: measure before changing (builder, about 10 min)
- Add four dev-only timing fields to the state (sent only in DEV builds, clockPost.ts:509):
  - `tasks`: the follow-up's tasks so far. `followSteps` resets `cs.timing` inside the first task and the state is
    posted inside the last, so `followSteps` starts it at 1 in that reset, and `pump` adds 1 before running each later
    task's pieces (counting after `job.next()`, or only in `pump`, would come out one short, or missing on a one-task
    follow-up; Neon's check, item 5);
  - `settleWall`: wall ms from the settle's start to the state's start, gaps included (`followSteps`);
  - `gapRows`, `gapNet`: the waits between rows pieces and between network pieces (`stateSteps`, which already
    measures both as `rowsBetween` and `between`).
- edit_bench.mjs `stepDetail` prints `namePost`: ms from the input to the `stationName` post with the same ticket as
  the station edit. `INSTALL` records every post with its kind (:136), but its ticket only as `msg.op?.ticket`, which a
  `stationName` message doesn't have (it carries `msg.ticket`), so `INSTALL` records `msg.ticket ?? msg.op?.ticket`.
  Matching by ticket keeps a later station's name off this edit.
- Run, through `bench_hold.ps1 -Cores 4`, on the tree's own Vite (dev):
  `node trainworld/tools/edit_bench.mjs --save nyc --runs 3 --only station --steps`.
- Read per sample: `tasks`, `gapRows + gapNet`, `settleWall`, `fromApply`, `stateMs`, `namePost`, `netIn`.
  - Report them in notes/T-6806.md as a table. Step 2 goes ahead either way (it is right on its own).
  - **Branch:** if on any sample `namePost` falls after the state began (`word` + `fromApply` + `settleWall`) and
    before `netIn`, the name restarted that state: also do step 2b.

## Step 2: the change
- **app/src/workers/clockFollowUp.ts `pump`:** runs `job.next()` in a loop inside its one `lapped` call until the job is
  done, another follow-up took over (`followUp` set), or `STEP_SLICE_MS` has passed since the task began. Then, as
  today, `stateWent` or `schedulePiece`. The lap keeps the last piece's name. Its comment and the header's "a piece a
  task" (:32, :52, :158) say "pieces until 8 ms a task".
- **app/src/workers/clockMain.ts `buildStateSteps`:** the stamps loop yields after every stamp step through `resume`,
  and drops its own `slice` check (pump owns the slice now). `stateSteps` puts `gapRows` and `gapNet` in `cs.timing`.
- **docs/architecture.md** :144-147: "built one piece per task" becomes: built in pieces outside the message queue, a
  task running pieces until 8 ms of work (as the boarding steps), so a piece over that is a task of its own.
- **Step 2b (only if step 1's branch fires):** the 12-17 plan's fix, which its check passed (notes/T-6806-check.md):
  - clockFollowUpOrder.ts: `GoesAheadEnv` gets `begun`; `goesAheadRule`'s stationName clause also needs `!env.begun`.
  - clockFollowUp.ts `goesAhead` passes `begun: !!f.job`.
  - checks/t5495-clock-msg-table.mjs: `baseEnv` gets `begun: false`; two asserts: stationName with `begun` true does
    not go ahead; a non-service edit with `begun` true still does.
  - docs/architecture.md :281-282: a name that comes after its state began is in a name state right after it.

## Readers, from a search (each thing's one owner in bold)
- `pump`: **clockFollowUp.ts:173**; callers :170 (`stepThenRun`), :189 (itself via `schedulePiece`).
- `schedulePiece`: **clockFollowUp.ts:57**; :61, :74, :163, :189, :224. Unchanged.
- `STEP_SLICE_MS`: **clockDemand.ts:44**; clockDemand.ts:72, :101; clockMain.ts:20 (import), :613 (the stamps check
  that goes). clockFollowUp.ts gains it.
- `rowsBetween`: **clockMain.ts:590** (`buildStateSteps`); :595, :615, :653, :713, :770, :927-928.
- network `between`: **clockMain.ts:983** (`stateSteps`); :988, :999.
- `cs.piece` (lap names): clockFollowUp.ts:109, :112, :115, :179; clockMain.ts:596, :603, :617, :989. Read by
  clockState.ts:202 `lapped` and :212-224 `waitedFor` (an edit's "behind:" names).
- State `timing` to the page: clockPost.ts:509 (DEV only); printed whole by edit_bench.mjs:301 (`stateTiming`).
- `stationName` post: app/src/map/stationTool.ts:288; worker clock.worker.ts:196, :428, :436, :983.
- 2b only: `goesAheadRule` clockFollowUpOrder.ts:146 (owner), clockFollowUp.ts:195, t5495-clock-msg-table.mjs:15, :29,
  :212-243; `goesAhead` clock.worker.ts:436.

## Deletes
- The stamps loop's own `slice` timer in `buildStateSteps`, and clockMain.ts's import of `STEP_SLICE_MS`.
- The "a piece a task" wording in clockFollowUp.ts comments and docs/architecture.md :145-146.

## What the player will see
Placing a station shows up sooner on a big save, about as soon as on 0.4.7.4. Other edits whose state is built in
small pieces (undo, stop clicks, deletes) may show up a little sooner too. No new text or control. One changelog item
if step 3 meets the goal: "Placing a station shows up faster." (area: track).

## Not asked for
- None to build. An idea: the station's name could be worked out during the hover (it already finds one,
  `hoverName`), so it goes in the click's own edit. That would drop the second, light state each station sends now,
  and any chance of a name restarting a state. Should it be filed?

## Edit time and derived state
- **Edit time:** better. No new scan; `pump` reads the clock once per piece. No cache skipped, no whole-save work.
  On a big save tasks are as today; a task can run at most one more short piece (under 8 ms) before it yields.
- **Derived state:** none. The timing fields are read from the clock as the pieces run, never kept.

## Production files
- `app/src/workers/clockFollowUp.ts#pump#followSteps`
- `app/src/workers/clockMain.ts#buildStateSteps#stateSteps` (and its clockDemand import)
- `tools/edit_bench.mjs#INSTALL#stepDetail`
- `docs/architecture.md`
- 2b only: `app/src/workers/clockFollowUpOrder.ts#GoesAheadEnv#goesAheadRule`, `app/src/workers/clockFollowUp.ts#goesAhead`,
  `checks/t5495-clock-msg-table.mjs#*` (asserts added; no expected result changes)

## Done command and tests
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/t5495-clock-msg-table.mjs` (runs anyway; asserts added only with 2b)
- `node trainworld/checks/gates.mjs --change fix`
- **Step 3, the stop rule** (one hold session, `bench_hold.ps1 -Cores 4`): perf dists of the tree, of its base master,
  and of live (bench/v0.4.7.4, 882d5358c, rebuilt: the old `v0474-bench` dist folder is gone), each
  `edit_bench --dist <dist> --save nyc --runs 3 --only station`, the second and third with `--compare <the tree's run id>`.
  - Done when the tree's `station: built` median is within 20% of live's from that session. Master's from the same
    session goes beside both, so a busy machine shows as all three moving.
  - Otherwise stop and report the three medians with step 1's table and the same command with `--steps` on the dev
    tree after the change. What is left (the 12-17 split showed the network build's own work +3 to +11 ms) is a new task.
- No new unit test: nothing here is likely to break quietly, and the bench is the reproduction.
- Fixture: the bench's NYC save; the station tool's real path (`act.placeStation`).
- Budget row: "Edit speed", plus step 1's dev run and step 3's two reference runs (4 runs, about 12 min with builds).

## Goals
No goal is made less true. No refusal, rollback or undo is added. Serves P2 ("Loading and editing are within 20% of
0.4.7").

## Same cause as the siblings?
- T-6804 (undo +48-54%) and T-6807 (group drop end stop) run the same follow-up, so they get the fewer tasks too. Their
  own steps (T-6807's crossover band geometry, T-6837's retiming) are not this. Their next bench will show how much.

## Estimate and builder
- Similar finished work: T-6804's landing (30+/18-, worker plumbing) 49 min launch to landing; T-6783 (64+/93-) 21 min;
  T-6764 (106+/42-) 35 min.
- About 35 lines plus 4 bench runs and 3 dist builds: **about 60 min.**
- Builder: Astra (app code goes to Astra by the current settings). It runs steps 1 and 3's benches under the core
  hold, as any builder does. Not track work, so not Neon. The brief settles every call and success is a number.

VERDICT: simplest
