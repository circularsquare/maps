# T-6963 plan: far panning hitches in demandQueries

**Call made mid-build, 12-18 04:29 (orchestrator, to t6963):** Neon review findings: artifacts/trainworld/gemini/t6963-review.md (FIX, 1 finding). Fix it, rerun typecheck and the gates, and report. Ask before changing a test's expected result or loosening a check.

Written 12-18 against master 1315ea02d, from notes/T-6963-diagnosis.md. Paths are under `trainworld/app/src/` unless
they start with `trainworld/` or `artifacts/`. Nothing here was run.

## Goals check
No goal is made less true by the build below. The camera gate (under "Not asked for") would add a wait of up to about
2 s to an edit's figures only while the map moves; Performance 1 and 2 are measured with the camera still, so neither
moves. No refusal, rollback or undo is added (Track 4, Track 9 untouched).

## Simplest model and invariant
- **What the frame is.** A demand publish's main-thread half: the sums worker's reply task runs `unpackDays` (every
  line x day kind x purpose x period, plus station maps) and, in the same task through the awaiting job's
  continuation, `this.days = ...` (the `mainDemandByDay` / `demandByDay` batch, so every subscribed layer, panel and
  bubble recomputes), `settle`, `lodShown`. On her Asia save that is 177 ms in one task. Nothing is rebuilt by mistake:
  it is what a whole-save publish costs.
- **Invariant (build): a publish's unpacking and its applying are never one task.** `daysOf` hands its views back in
  a task of its own, after the unpack. Every publish path (publish, refreshDays, publishNewLines, fillNewZones,
  selectedRound, publishStep, publishCluster, and demandAside's cluster, aside and side publishes) awaits `daysOf`, so
  one yield there covers them all.
- **Invariant (with the gate, if Anita says yes): no task that unpacks or applies a publish starts while the camera
  moves, unless that publish has waited about 2 s.**
- **Why nothing simpler works.** The packing is already off the main thread (sums worker). What is left builds Maps
  and sets Preact signals, which must run on the main thread; the only main-thread choices are when, and in how many
  pieces. Storing once does not apply: nothing here is derived and repaired.
- **Honest about the goal.** The yield alone splits 177 ms into two tasks of unknown size; the long-animation-frame
  entries then name which half is heavy. If either half is still over about 50 ms, the goal is not met by this
  landing: the task stays open with the heavy half named (see "Done when"). The gate meets the goal only for pans
  shorter than its cap: the probe's far-z9 drags for about 16 s, so a 2 s cap still lands the publish mid-drag.
- **Track rules:** none touched. Rows added 0, removed 0.

## Changes (build: the yield only)
- **workers/demandClientPublish.ts `DemandClientPublish.daysOf`:** after `unpackDays` and the per-day loop that stamps
  stops, service, fares and bare zones, yield one task before returning. The yield is a message task (MessageChannel),
  never a timer and never `requestAnimationFrame`: a hidden page holds timers to once a second (docs/architecture.md
  "A hidden page") and stops animation frames, which would slow a background load by about a second per publish, or
  stop figures entirely. Callers already re-check their solve after the await (`s !== this.h.cur` and the like), since
  the sums worker round trip is already a gap of its own; the yield adds no new kind of interleaving.
- **One helper for the yield (consistency, no question needed):** `yieldNow` lives in workers/demandWorkerState.ts,
  a worker-side module the main thread must not import. Move it to a new leaf module `workers/yieldNow.ts`;
  demandWorkerState.ts re-exports it so its worker readers keep their imports. clockState.ts `editWaitsBehind` and
  game/busy.ts keep their own channels (one reuses a single channel on purpose; the other waits for a frame first).

## Changes (only if Anita says yes to the gate)
- **game/ui.ts:** beside `cameraMoving`, a setter that overlay.ts calls on movestart/moveend (so the flag and its
  waiters have one owner), and `cameraStill()`: resolves once the camera has been still for about 250 ms (the
  audioOut.ts `later()` shape), or once the caller has waited 2 s. The 250 ms matters: MapLibre fires moveend for an
  instant between drag strokes, when the next drag stops the inertia ease (handler_manager.ts `_camera.stop(true)`,
  camera.ts `_afterEase`), and a gate opening on bare moveend would land the publish on the next stroke's first frame.
  Camera follow (map/cameraFollow.ts `frame`) moves by `jumpTo`, which fires movestart and moveend inside one call, so
  it never holds the gate; the cap is for long keyboard or drag pans and a missed moveend.
- **map/overlay.ts `Overlay.constructor`:** the movestart/moveend listeners call the setter instead of writing
  `cameraMoving.now`.
- **workers/demandClientPublish.ts `daysOf`:** the yield above becomes `cameraStill()`, plus one more before
  `unpackDays` (after the sums reply). The gate sits after the reply, not at the head of `inOrder` as the diagnosis
  proposed: the worker round trip leaves time for a drag to start after a check at the job's head.
- **docs/architecture.md "While the camera moves":** add that demand figures wait for the camera to stop, at most
  about 2 s.
- Side effect to name in the report: `memCtrl.editTimed` and `noteEditSolve` time an edit to `refinedAt`, after
  `daysOf`, so an edit finished mid-pan reads up to 2 s longer.

## Readers, from a search
- **`daysOf`** (owner `DemandClientPublish`): demandClientPublish.ts:233, :278, :362, :401, :523, :570, :632, :634;
  demandAside.ts:310, :930, :934, :965. All are inside `inOrder` jobs (selectedRound runs inside publishCluster's).
- **`inOrder`** (owner `DemandClientPublish`): demandClientPublish.ts:231, :277, :346, :399, :462, :565, :620;
  demandAside.ts:291, :920, :956. Unchanged by the build.
- **`yieldNow`** (owner after the move: workers/yieldNow.ts): demandWorkerState.ts:626 (definition);
  demandWorkerTools.ts:20 (import), :418, :528, :539, :548; demandWorkerSolve.ts:15 (import), :159, :240, :250, :642,
  :670, :697, :788.
- **`cameraMoving`** (gate only; owner game/ui.ts, written by map/overlay.ts): today.ts:355; overlay.ts:166, :170.
- **Days set outside `daysOf`** (cousins, not changed): demandClientPublish.ts:744 `addBareViews` (called from
  demandClientPacks.ts:1232 `bareOpened`, which can fire while panning), demandAside.ts:319, :429, :445,
  demandClientCache.ts:241, :454. They pay the subscriber half without the unpack; none showed in the probe's long
  frames, so they stay as they are. If the heavy half turns out to be the subscribers, the next task covers them too.

## Deletes
- `yieldNow`'s body in workers/demandWorkerState.ts (moved, re-exported).

## What the player will see
With the build: nothing they could notice. Trip figures reach the map and panels one task later than now (well under
a frame's time), and a far pan's one long hitch becomes two shorter ones. No new text, no changelog item.
With the gate, only if Anita says yes: while the map is moving, newly calculated trip figures (after an edit, or
zones that opened during the pan) may update up to about 2 s later, or as soon as the map stops.

## Not asked for
- Should trip figures wait while the map moves (up to about 2 s, or until it stops) so a far pan doesn't hitch when
  they arrive? Her goal asked about frames, not about when figures show. A 2 s cap fixes short drags; a long pan like
  the probe's (about 16 s) would need a longer cap, or none (camera follow never holds it).
- Idea: if the heavy half is the subscribers to `demandByDay`, give the map layers the new figures one per frame
  instead of all in one batch.

## Edit time
No whole-world scan in a loop, no cache skipped. The build adds one task per publish, not per edit or preview. The
gate adds waiting, no work.

## Derived state
None. (The gate's waiters belong to game/ui.ts and are resolved by the camera's own events.)

## Production files
- Build: `trainworld/app/src/workers/demandClientPublish.ts#daysOf`, `trainworld/app/src/workers/yieldNow.ts#*` (new),
  `trainworld/app/src/workers/demandWorkerState.ts#yieldNow`.
- Gate (later, only on her yes): `trainworld/app/src/game/ui.ts#cameraMoving#cameraStill`,
  `trainworld/app/src/map/overlay.ts#constructor`, `trainworld/app/src/workers/demandClientPublish.ts#daysOf`,
  `trainworld/docs/architecture.md`.

## Done command, check, budget
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- No unit test: this is task timing, and nothing about it is likely to break quietly.
- **Timing check (a Sonnet builder, after the build):** copy artifacts/trainworld/scratch/pan-after/probe.mjs and
  run.mjs into the builder's own scratch folder; add each long frame's script list (ms and file:position, which the
  probe already collects) to the JSON it writes. Run both on one save in one core hold, master first:
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node <copy>/run.mjs <master Vite url> <tree Vite url> artifacts/trainworld/perfbench/saves/asianita-day633.save"`.
  Master's Vite runs in an agent tree at master (checks/agent-tree.mjs), as the pan-timings run did.
- **Done when (stop rule):** in the same run, far-z9's long frame that master shows in one task (entry in
  demandQueries.ts, the sums reply) shows on the tree as two, the second entered from the yield; the report gives
  each half's ms. Worst frame and frames over 50 ms on far-z9 and the other scenarios are no worse than master's in
  that run (single run; at least twice as bad goes to Anita at once).
  - Both halves under about 50 ms: goal met, task closes.
  - Otherwise: land the yield anyway (it names the cost and halves the stall), and the task stays open (`finish --left`),
    its Goal unchanged and its Context naming the heavy half and its ms, with the gate question to Anita beside it.
- Budget: "App logic" row (typecheck plus one game run showing the fix: the probe is that run). No benchmarks.

## Estimate and builder
- Builder: **Astra** (app code). Similar work: T-6951, T-6948, T-6953 today, App logic, Astra: 4, 33 and 22 min
  (agent-tokens.jsonl).
- Build: about **15 min** (one yield, one helper moved, typecheck, gates). Timing check: about **35 min** (two loads of
  the Asia save to demand final, five scenarios each). About 50 min in all.
- Gate, if she says yes: about 20 min more, and the same probe once.

VERDICT: simplest
