# T-6891 plan: the stroke gather keeps what it holds while the view stays inside it

**Call made mid-build, 12-17 17:39 (orchestrator, answering t6891's question 1):** The setup failure is not your code: the US city packs (NYC included) are offline while world data rebuilds them, so the NYC save cannot load anywhere today. Recover, without the NYC save: use a fresh Berlin game (play.mjs, how-to at its top), lay enough lines and track that the map draws a full frame, and run your single in-game comparison there with the old unpadded upload forced for the baseline. No load-diagnostics additions to the probe. Timing on a big save is not yours: a bench builder times T-6891 with fps_bench after you report. If Berlin also fails to load, stop and report as left with the log tail. Question: "T-6891 setup blocked before either pan. play.mjs reload trainworld/T-007-real-nyc.save timed out at 60s and 170s and session ended. Headless probe on :6127 openGame saveVia post timed out waiting for lastLoad file and lines>0 at lib/play.mjs:176 after 300s. Typecheck green. Should I stop as left or recover setup with an explicit nyc city and save load diagnostics in the probe? I favor recovery since neither plan assertion ran, using a single in-game comparison with the old unpadded upload behavior forced for the baseline."

## Calls from the plan check (orchestrator 15, 12-17, notes/T-6891-check.md)
- `rendererStrokes.ts` `pickStrokes`: the padded `visibleRanges` call returns `null` when every chunk is inside the margin; treat that as the whole range `[0, vao.count]`, and fall back to the normal ranges when `vao.count > GATHER_MAX`.
- Measuring waits for fps_bench to be allowed to builders (orchestrator's step before launch) and for T-6892's `--workers 0`.

Written 12-17 against master 35138f939, read only (nothing run). Starting point: notes/T-6891-survey.md, section 1
suspect 2 and fix C (the survey's "suspect 3" in the brief's numbering). Paths are under `trainworld/app/src/map/`.
This is the first landing of T-6891; the task stays open for the rest of the survey's list.

## Simplest model and invariant
- **Today.** On every frame the strokes are redrawn (every moving frame, since the stroke cache's key holds the
  camera), `pickStrokes` (rendererStrokes.ts) culls the chunk boxes with `visibleRanges`, then `StrokeGather.fill`
  (strokeGather.ts) copies every visible instance's ten attributes and `bufferSubData`s all ten buffers, for the track
  set and the lines set, whether or not anything changed.
- **The asked fix alone fires rarely while panning.** Chunks are 16 instances (strokeLod.ts `CHUNK`), culled at level
  0 from z12 up (rendererParts.ts `cullLevel`), with a 48 px margin. On a pan of a big network some chunk box crosses
  the margin line almost every frame, so "skip when the ranges equal last frame's" would mostly skip on still redraws
  (a hover highlight, a selection), not on the frames she called slow.
- **Store once, with room.** The gather holds a superset: on a refill it gathers the chunks within a wider margin
  (`CULL_MARGIN_PX` plus a new `GATHER_PAD_PX`), and records what it holds (those ranges) and what they were read from.
  Each frame the normal cull still runs (it is cheap and already there); if its ranges lie inside the held ranges and
  the data is the same, nothing is copied or uploaded, and the gather's instances are drawn as they are.
- **Invariant:** the gather's buffers hold every instance of this frame's visible ranges, read from the current data.
  Checked by a subset test of the two sorted range lists, so it holds under any projection (globe or flat), zoom or
  rotation, with no camera maths. Equal ranges (the asked case) are the special case.
- **What "the same data" is.** One counter already owns it: `rnd.uploads`, which every GL upload outside the per-frame
  passes bumps (the counting wrapper in `NetworkRenderer.init`, plus the explicit bumps in `setNetwork`, `setAhead` and
  the move-plan setter), and which the stroke cache's own key trusts. Network edits that write into shared arrays
  (`netIn`) happen in `setNetwork`, which bumps it. Inside the frame, a band's widths and marks are swapped for new
  arrays when `perSegV` moves (`pickStrokes`), so the record also holds `rnd.perSegV` and the identities of the arrays
  passed to `fill` (`seg` from the strokes object, `wmul`, `full`, `speed`).
- **The pad.** `GATHER_PAD_PX = 128` CSS px beside `CULL_MARGIN_PX`, with a one-line why: at a brisk pan (about 12 px a
  frame) a refill about every 10 frames, for about 1.5x the drawn instances on a 1400x900 view. Off-screen instances
  draw no pixels, so the picture is the same. If the padded set is over `GATHER_MAX` (40,000), the refill gathers the
  normal set instead, as today.
- **Why nothing simpler.** Skipping only on equal ranges is in the model already but saves little on pans (above).
  Dropping the gather while moving (`?perfOff=strokeGather` draws range by range) rebinds ten buffers per range per
  pass, which T-1644 replaced for being slower.
- **Track rules:** none touched. Rows added 0, removed 0.

## Places that change
- **strokeGather.ts `StrokeGather`:** a record of what it holds (ranges, data stamp, source arrays); a method that says
  whether given ranges and stamp are covered by it; `fill` writes the record. The skip lives here, so the one class that
  owns the buffers owns the rule for when they are current.
- **rendererStrokes.ts `pickStrokes`:** after the normal cull, if the gather covers the ranges, return it without
  filling; else cull again with the padded margin and fill that (or the normal set past `GATHER_MAX`).
- **rendererParts.ts:** `GATHER_PAD_PX` beside `CULL_MARGIN_PX` and `GATHER_MAX`.

## Readers, from a search
- **`StrokeGather.fill`:** rendererStrokes.ts:512, its only caller. Owner strokeGather.ts.
- **`rnd.gathers`:** rendererStrokes.ts:509-510 (get or make), :675-676 and :720-721 (dispose when a set's copies are
  dropped or replaced). Owner renderer.ts:358.
- **`rnd.uploads`** (read only here): rendererDraw.ts:103 (stroke cache key); bumped at renderer.ts:402, :760, :1070,
  :1238. Owner renderer.ts:307.
- **`rnd.perSegV`** (read only here): rendererStrokes.ts:483-484, :581, :715; renderer.ts:749, :752; bumped at
  renderer.ts:587, :632, :747. Owner renderer.ts:365.
- **`rnd.strokeInstances`** goes up by the padded instances on held frames: read only by renderer.ts and rendererDraw.ts
  themselves (no check or tool reads it).
- **The complex-map snapshot** (overlay.ts `drawSnapshot`) draws the same sets with its own camera through the same
  gathers, so while the station panel's complex map is open the two views refill each other every frame, as today.

## Deletes
Nothing.

## What the player will see
Nothing but smoothness: panning a big network copies and uploads the visible track and lines only every few frames
instead of every frame. No new player text. A changelog item only if the measure shows a clear gain (orchestrator).

## Not asked for
Nothing visible. Ideas for later in T-6891, not this landing: survey fix E (bypass the stroke cache while moving,
measured first with `?perfOff=strokeCache`) and the snapshot view getting gathers of its own.

## Edit time and derived state
- **Edit time:** nothing per edit; an edit bumps `uploads`, so the next frame refills once.
- **Derived state:** the gather's record. Kept in sync by the data stamp and array identities above; one writer
  (`fill`), one reader (`pickStrokes`).

## Production files
- trainworld/app/src/map/strokeGather.ts#StrokeGather
- trainworld/app/src/map/rendererStrokes.ts#pickStrokes
- trainworld/app/src/map/rendererParts.ts#GATHER_PAD_PX

## Done command and tests
- `npm run check --prefix trainworld/app`
- One game run (App logic budget) on `T-007-real-nyc.save` in the tree's own Vite, a 100-frame `jumpTo` pan at z13:
  - `window.tw.renderer.gpuBytes.up` over the pan: master uploads every frame; the tree must upload on a small share of
    the frames. Report both byte counts.
  - Pixel check: at the pan's end, screenshot; then `window.tw.renderer.uploads++` and `map.triggerRepaint()` (forces a
    full refill), screenshot again. The two must be identical.
- `node trainworld/checks/gates.mjs --change fix`
- No unit test: the subset test is a few lines, and the pixel check covers it on a real network.

## Measuring before and after (orchestrator; a Sonnet bench builder)
- **Measured with no tool**, the bench's existing `street_pan`, `city_pan` and `zoom_sweep` phases (all `jumpTo`), so
  the `--tool` flag is not needed here. It lands with T-6892, which is the only task it measures; T-6891's run needs
  T-6892's `--workers 0` (Cores on Auto) and per-phase `overlayDrawMs`, so its bench run comes after T-6892 lands. The
  two builds touch no common file and can be built at the same time.
- **Prerequisite:** the same as T-6892's plan: fps_bench is refused to builders under bench_hold today
  (`worker_allowlist.py` `REFUSED_SCRIPTS`), so the orchestrator adds it to `bench_forms` or sanctions a scratch copy.
- **Save:** her NA save copied into `artifacts/trainworld/perfbench/saves/` (as in T-6892's plan).
- **Dists,** as notes/b6751.md: `<b>-master` and `<b>-tree` built by one bench builder.
- **Runs,** back to back, master first, in one hold:
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/fps_bench.mjs <dist> --save trainsworld-north-america-day-792 --workers 0 --label <b>-master"`,
  then `<b>-tree`. Two runs, about 3 min each.
- **Report:** per phase fps, p95 ms, jank, overlayDrawMs; the cores pinned.
- **Stop rule:** if the tree's `city_pan` overlayDrawMs is not below master's in the same hold, or its `zoom_sweep` p95
  is above master's (zoom refills every frame and pays one more cull), report both runs' phases and stop; no retry.

## Goals
No goal is made less true; none is about frame rate. No refusal or rollback added.

## Estimate and builder
- About 40 lines over three files. Similar: the T-6250 guard fix (19 min worker run), T-6822 and T-6816 (Astra, 8-12 min,
  25-40 lines). **About 35-50 min.**
- Builder: Astra (app code). Budget row: App logic (typecheck + 1 game run); the two fps runs are the orchestrator's.

VERDICT: simplest
