# T-5828 plan: the branch ghost follows the pointer from the first move

## Cause (from reading code; nothing was run)
**Premise:** for the first moves of a branch, the ghost moves only when the worker answers. The page lays its own ghost only while the newest answer matches the ghost the page laid when that request was sent (trackDraw.ts:350, :364; read at :412 and :647). From a start on double track, that request-time ghost leaves from the clicked point along the centre line (trackDraw.ts:397, :487-502), but the worker first moves the start onto the picked track (route.rs:1224-1234).

How the 2 s happens:
- Before the first answer, the page draws its own guess (trackDraw.ts:367, :424-429).
- Answer 1 doesn't match, so `localOff` is set. Each answer is then drawn as it came, with no ghost between answers (trackDraw.ts:647-649).
- The request waiting since before answer 1 goes next (clockClient.ts:298-306). It was laid from the same guess, so answer 2 fails too.
- Only a request sent after answer 1 landed is laid from the worker's own leave (`tk.leave`, trackDraw.ts:355-357, :397), and that one matches.
- Two answers with nothing drawn between them is her "about once a second for about 2 s".

Guesses, not measured:
- **Each answer took about 1 s.** T-5278's 8.6 ms figure was a double-track branch, timed after warm-up and before T-5417's per-trial pass (notes/T-5278.md:46-48). The fix doesn't depend on it.
- **T-5836 may already have fixed part of it.** It landed after her test and puts the start on the drawn track (trackSnap.ts:136-139), which may already make the guess match on plain straight track.
- **What settles both:** the game run in step 1 and the bench in step 3. No diagnostics download is needed.

## Simplest model and invariant
**Invariant:** an answer switches the page's ghost off only when the page could not lay that answer's route from the answer's own start and heading (water, a ramp). The page's first guess at where the track leaves never does. So the first move after picking a branch point is drawn like the later ones, and no frame waits on the worker.

**Model:** check each answer against the ghost laid from its own leave (`leaveOf(a)`, which the callback already computes and stores as `tk.leave`) to its own request's end. ghostLocal.test.ts:116 already asserts that an answer laid again from its own leave is its own route. The request-time guess drops out of the decision, and nothing new is stored.

**Rejected:**
- Working out the worker's leave on the page at the click: a second copy of route.rs's start rule.
- Dropping `localOff`: water and ramp ghosts would draw wrong while the pointer moves.

## What the player will see
After clicking a point on double track with single track picked, the ghost follows the pointer from the first move. When the first price comes in, the ghost's start may step the last bit onto the track it branches from. Today that step comes with the third answer. Water and ramp routes look as they do now.

## Changes
- **trackDraw.ts `requestPreview`:** drop `held` (:350). For the callback, keep the request's `h`, its end height (`heightOf(tk, tk.endOf(h), h.lx, h.ly)`, as `localGhost` takes it), `tangent`, and the `tangentSpec(tk)` object. Keep its JSON string for `tk.leave.spec`.
- **The answer callback (:352-366):**
  - When `tangent` and `lv`: `const laid = ghostTangent(lv, h.lx, h.ly, z, specObj)`.
  - If `laid` and `a.verts.length >= 8`: `tk.localOff = sameRoute(laid.a.verts, a.verts, (x, y) => tk.screen(x, y), LOCAL_PX) ? null : from`. (`ghostTangent` returns `{ a, end }`, ghostLocal.ts:106.)
  - Otherwise `localOff` stays as it is, as today when `held` was null.
- **ghostLocal.test.ts:** only the sweep test's comment (:160-162), which names `requestPreview`'s request-time hold.
  - Its body and ghostLocal.ts are unchanged, so it needs no new run.
  - If the orchestrator wants one at landing, from `trainworld/app`: `NODE_OPTIONS="--import=data:text/javascript,globalThis.location={search:''}" npx vite-node src/map/ghostLocal.test.ts`. Workers can't run this form: the allowlist refuses the leading `NODE_OPTIONS`, and Gemini has no vite-node rule.
- **tools/edit_bench.mjs, new action `branch`:**
  - `CLICK_EDGES` also returns each piece's `tracks`. With `minTracks` 2 it admits 4-track pieces (:322), so the action takes the first `--runs` pieces with exactly 2 tracks, one per run, so the worker side starts cold each time.
  - Per run: zoom 16, track tool with `tracks: 1`. Press on the drawn track at the stretch's middle, then at once (no quiet wait) make 150 paced moves at 6 px a frame, 60° off the track.
  - Wrap `renderer.setPreview(s)` (renderer.ts:1109) to read the drawn ghost's far end. When `s?.count > 0` it is `(s.seg[(s.count-1)*4+2], s.seg[(s.count-1)*4+3])`, in local units, the last segment's second point (trackStrokes.ts:201, :235-258).
  - New ledger lines: `branch ghost still ms max` (the longest time while the pointer moves with that end not moving), `branch first answer ms`, `branch answer ms median`.
  - Add the action to the header's action list. Add one line per new figure in notes/T-4139.md.
- **Changelog:** one raw fix item in the track area: "When you branch off double track, the ghost follows the pointer from the first move."
- **In-game text:** none.

## Readers (found by search; the plan check confirmed them)
- **`held`:** trackDraw.ts:350, :364 only.
- **`tk.localOff`:** tools.ts:112. Its only writer is trackDraw.ts:364. Its reader is `startLocal` (:412), whose callers are segmentClick :128, `localAs` :417 (→ `drawGhost` :647), `drawStandIn` :425 and `clickAhead` :456. Their meaning is unchanged.
- **`tk.leave`:** tools.ts:117. Writer :357, reader :396-397. It is the one owner of where the track leaves a start: learned from the answer, kept per start and per settings.
- **`ghostTangent`'s one-entry cache** (ghostLocal.ts:109-121): the callback's lay replaces it, so the next frame lays once more.
- **`CLICK_EDGES`:** the click-run action (it ignores the new `tracks` field) and `branch`.
- **Found on the way (file, not fixed here):** edit_bench's "ghost trail px" reads the newest worker answer (edit_bench.mjs:163, :173), not the ghost drawn on the page.

## Edit time and derived state
- One page lay per answer replaces one per request. That should be well under 1 ms (a guess). No worker change.
- Nothing runs on an edit. No new derived state.

## Steps, done command, fixture (all of these may be run by the worker)
1. **One game run on master in the tree, before editing:** `node trainworld/checks/play.mjs` on T-007-real-nyc.save, with the bench's press and moves. Log each answer's ms and whether `tw.tools.localOff === tw.tools.start`.
   - If it never trips and the ghost moves every frame, T-5836 already fixed her case. Stop and report.
   - If neither shape reproduces in 2 runs, stop and report the shape needed.
2. The trackDraw.ts change. Then `npm run check --prefix trainworld/app` and `node trainworld/checks/gates.mjs --change fix`.
3. **Done command, run by the worker** (allowed by `bench_forms`, worker_allowlist.py:191-203):
   `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --save nyc --only branch --runs 3"`
   - **Done when:** `branch ghost still ms max` ≤ 50 on every run. Her report puts today's at about 1,000.
   - If `branch answer ms median` is over 50, file a sim edit-speed task with the numbers. Unmeasured suspects:
     - per-trial passes over every line: impact.rs:38-56, and :189-196 once a Split marks the op track_or_station (:115);
     - road tiles landing under a new ghost, which send a whole state when they change the blueprint's price (clockGround.ts:531-545).
- **Production files:** app/src/map/trackDraw.ts, app/src/map/ghostLocal.test.ts (comment only), tools/edit_bench.mjs, notes/T-4139.md.
- **Budget row:** Edit speed (typecheck, 1 game run, 1 edit_bench NYC run on the new build).

## Size
About 60 minutes for one Sonnet agent. The design is settled here, and the bench action copies the `ghost` action (edit_bench.mjs:431-461). The nearest finished task is T-5823, a track-pick fix of +139/-69 lines in about 33 minutes. I didn't run `agent_tokens.py stats` (read-only); orchestrator, please confirm.

## Plan check findings (notes/T-5828-check.md): all five held, all fixed above
1. **The unit test can't be run by a worker.** Only its comment changes now, and the orchestrator's command is given.
2. **The worker may run the bench under the hold.** The worker now runs it.
3. **`laid.verts` should be `laid.a.verts`.** Corrected.
4. **Where the drawn ghost's end is read.** The `setPreview` far-end read is written out.
5. **`CLICK_EDGES` could pick a 4-track piece.** The action now takes double track only.

Plan: PASS
VERDICT: simplest
edit time ok
derived state: none
visible: as asked
gaps: step 1 decides whether T-5836 already fixed her case; how long the worker takes per answer for a single-track branch on NYC is unmeasured (over 50 ms: file a sim task as above); file edit_bench's ghost trail reading answers instead of the drawn ghost
