# T-6261 plan: find the commit that added about 1 s to "removing a station shows up" (planner, 2026-12-12)

Read-only planning; nothing was built or run for this note. Sources: notes/perf-ledger.jsonl, notes/edit-ledger.jsonl,
artifacts/trainworld/perfbench/runs/*.json, notes/T-6192-bench-read.md, notes/T-4139.md, git history of master.

## The figure and where it stands

`perf_bench` `editShows`: from `tw.client.edit({op:'removeStation'})` (NYC: 96 St, the middle stop of line 1) until the
station is gone from the page's `tw.world.value.save.stations`. The page's world changes only when the clock worker's
state for the edit is taken (`ClockClient.takeState`, after up to 250 ms waiting for its trips), so the figure is: the
edit's queue wait, its apply, its follow-up (owed train work in pieces, boarding steps, the state built a piece a task:
`clockFollowUp.ts` `later` / `stepThenRun` / `followSteps`), and the page taking the state.

- Good: every NYC ledger line up to 11-29 reads 0.3-0.8 s; the last two on df210148c read 0.8 and 0.4 (9 markets).
- Bad: fd5468c4a (12-04) 1.4 s; every master line since 1.2-2.0 s (beta96ab 1.5). Old code today: v0472 0.4 s.
- Nothing in between: no perf_bench line or run record from 11-30 to 12-03 on NYC (one Tokyo run 12-01,
  `busmerge-subzones`, 0.8 s, no commit recorded: unusable). So the ledger brackets nothing inside the window.
- The window: 624 commits, of which 437 touch `trainworld/app` or `trainworld/sim` (no merges). Build settings
  outside those (sim/Cargo.toml, vite config) did not change; snap_wasm.py changed only its core split (a26a3de00).

## Narrowing from code and history (what the ledgers already say)

1. **edit_bench does not see it.** Its network edits stayed flat or got faster across the window: stop click removed,
   line path 640-710 ms (11-29/30) against 249-482 (12-06 on); delete a line gone 175-294 against 210-503; station built
   98-238 against 124-427. edit_bench has no remove-station action, runs on the tree's Vite (dev build), pauses the
   clock, and edits minutes after the load. perf_bench uses a production build, the clock running, and edits about 3-5 s
   after the load's playable mark. So the step lives in one of: the clock running, the moments right after a load, or
   the production build. edit_bench cannot bisect this (T-6192's "bisect edit_bench" would read flat on every build).
2. **It looks like a wait, not new work.** `cpu.edit` (tab CPU from the edit to 3 s after it shows) rose about in line
   with the longer window (10.4 -> 11.9 s); the edit window's 4th busiest thread stayed 0.6-0.9 s on 12-04 and 12-06 as
   on 11-29, while two or three demand threads ran flat out in both eras (the edit's solve). No thread gained a second.
3. **Candidates from the window's log** (not proof; for ordering the narrowed bisect in step 0):
   - Edit -> state path in the clock worker: 0c8f4d531 and 1eee9b067 (T-4442 stages 2-3: owed train work in five
     pieces, each a task), ab36091f9 (follow-up holds removed), 95ee7a06a (edit traits table).
   - Demand work that now starts right after the load, beside the edit: b3c985c09 and 5ebe708c5 (split zones on by
     default, slot pool), cf06d394e (pack sweep and nearby opens deferred to after the load's hold: they now run just
     when the bench edits), 592e9bddd (idle whole refresh), e15bddbde, d07112a17.
   - The network the edit's state rebuilds: TrackEase and platform work (070c48f79, a4a2cf2ed, 8e557286b, 693aadca1,
     3115ee75e) and fd5468c4a itself (eased joins; the bad end, sim only). Weakest: edit_bench's "built" figures moved
     tens to a few hundred ms, not a second.
   The cause is not clear from code alone: the follow-up is a chain of timer tasks whose order depends on what else the
   worker and page are doing, which only a timed run shows.

## Step 0: where the second goes, on master, no build (~25 min, Sonnet tw-builder)

In a fresh master tree with its own Vite, `play.mjs start trainworld/T-007-real-nyc.save --port <its Vite> --cores 3`,
`do 'wait.final()'` until final, clock running at speed 1. A probe file in its scratch folder
(artifacts/trainworld/scratch/t6261/probe.js, run with `play.mjs do --file`) does three edits, each: pick 96 St as
perf_bench's PICK does, time `tw.client.edit({op:'removeStation'})` to the station leaving `tw.world.value.save.stations`
(20 ms poll), then read `tw.client.editLog.at(-1)` (the worker's `ms`: waited, forced, apply, patch, fromApply, the
pieces, total) and undo it (`op:'undo'`), wait for the undo's state.
- A: 2 s after `wait.final()` returns (the bench's moment); B: 30 s later; C: clock paused (`clock({ run: false })`).
Report the three times with their `ms` lines. Reading:
- A slow, B and C fast: a collision right after the load. `waited`/`forced` names what the edit queued behind in the
  worker; a small worker `total` with a late world means the page was busy (demand client work after the hold).
- A and B slow, C fast: the clock-running path (what runs between the follow-up's pieces while trains run).
- All fast (0.8 s or less): dev does not show it; skip to the bisect over all 437.
- If one part of `ms` holds most of the extra second, narrow the bisect list to the window's commits touching that
  part's files (`git rev-list --reverse df210148c..fd5468c4a -- <files>`), usually under 30 commits, 5 builds.
- If the code then makes the cause plain, stop here and plan the fix (planner-brief.md) instead of bisecting.
This is a game run in its own tree (the "App logic" row's one game run), not a benchmark, so no hold is needed.

## The bisect (if step 0 does not end it)

Who does what (tools/worker_allowlist.py, checks/agent-tree.mjs, tools/perf_bench.mjs `build`):
- A worker cannot put a past commit in its tree: `git checkout|switch|reset|restore` are denied and agent-tree.mjs
  refuses all but `rebase|continue <own tree>`. Its only build form is `perf_bench build . --label <tree>[-name]`, its
  own working copy. So **the orchestrator builds the dists**: `node trainworld/tools/perf_bench.mjs build <sha> --label
  t6261-<sha8>` makes a temp tree at the commit (`agent-tree.mjs new`), builds its WASM under the WASM lock and its Vite
  production build, removes the tree. 5-11 min each (v0472 299 s, pre5984 636 s), claims 4 cores. A build is not a
  benchmark run, so the orchestrator may run it; run it in the background and never beside a bench run.
  (The other route, `agent-tree.mjs new t6261-x <sha>` by the orchestrator and a worker per tree building `.`, needs
  one worker per commit: worse.)
- **One Sonnet tw-builder runs every measurement** (builder.py new; resumed with SendMessage per step), from its tree:
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node
  trainworld/tools/perf_bench.mjs run <main tree>/artifacts/trainworld/perfbench/dist/t6261-<sha8> --label t6261-<sha8>
  --saves nyc --no-ledger"` (about 4 min: NYC trips 80-110 s plus boot and the edit). It reports `edit` (editShows), the
  edit's cpu and threads, `work.markets`, `busy`, and NOISY. Run records land in perfbench/runs/ whatever the ledger flag.
- Order: `git rev-list --reverse df210148c..fd5468c4a -- trainworld/app trainworld/sim` (437, oldest first, linear).
  First point #219 4fbff6c7d (12-01 11:29), then halve: 9 builds. Quarter points if needed: #110 f1ed93c85 (11-30),
  #328 ac344035c (12-02).
- Reading one run: 0.8 s or less good, 1.2 s or more bad, 0.9-1.1 s or NOISY: one more run of the same dist.
- A dist that cannot load today's packs or the save (old code; packs are not versioned by build, T-4025): take its
  neighbour in the list. Check `work.markets` on every run: df210148c opened NYC's 9 markets on its own day; if the
  boundary pair differs in markets (0 against 9), the pair is not comparable: say so and rerun the good side's
  neighbour that opens 9.

**Stop rule:** the first bad commit is the list entry whose dist reads bad while the entry before it reads good, then
one `perf_bench compare <good dist> <bad dist> --saves nyc --runs 2` under the hold (ABBA, about 15 min) shows the
step with the order bias cancelled. If the boundary falls on the list's first entry, build df210148c itself on today's
packs to confirm the good end. If every point reads bad, stop: the good end does not hold on today's packs; report.
After the compare: hand the commit to a planner (planner-brief.md, {ID} = T-6261) for the fix; the fix restores the
goal (NYC under 0.8 s) on master's own perf_bench figure in the same run as master's.

## What the player will see

Nothing from this step. After the fix: removing a station (and, likely, any edit right after a game loads or while
the clock runs) shows up about a second sooner on New York, Tokyo and Belgrade: about 70% off that wait (1.5 -> 0.4 s).

## Edit time

No change in this step. The bisect's runs measure edit time; no code changes.

## Derived state

None.

## Production files

None in this step. Scratch only: artifacts/trainworld/scratch/t6261/ (probe.js, logs). Dists in
artifacts/trainworld/perfbench/dist/t6261-* go by themselves after 3 days unused (`perf_bench` prune).

## Deletes

- After the fix lands: the t6261-* dists (or let prune take them) and the scratch folder.

## Done command and tests

Step 0: the probe's three timed edits with their `ms` lines. Bisect: each dist's NYC `edit` figure, the boundary
pair's `compare --runs 2`. The fix (later plan) is done when master's `perf_bench run ... --saves nyc` reads edit 0.8 s
or less, with Tokyo and Belgrade in the next release run.

## Estimate and builder

- Step 0: about 25 min of one Sonnet tw-builder (play.mjs start 30 s, final about 2 min, three edits, write-up).
- Bisect over all 437: 9 rounds, each an orchestrator build (5-11 min, background) then a 4 min run plus a resume:
  about 2 hours wall clock, about 60 min of the builder. Narrowed by step 0 to about 30 commits: 5 rounds, about 1 hour.
- Builder: Sonnet tw-builder (a playbook, checkable numbers). Move to Opus if its figures and its claims disagree or a
  boundary pair keeps reading in the 0.9-1.1 s band.

Not simpler: bisecting edit_bench (it reads flat across the window); one compare of v0472 against beta96ab (already
known, names no commit).

VERDICT: simplest (for pinning the commit; the cause is not clear from code alone, so the fix gets its own plan)
