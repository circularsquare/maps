# T-6969 plan: Add a track's preview marks skipped segments

**Call made mid-build, 12-18 14:23 (orchestrator, to t6969):** review findings: artifacts/trainworld/claude-reviews/t6969-review.md (FIX - 2, no plan change). Fix them, then run agent_cargo.py test, wasm, typecheck, one screenshot of the red on hover and one after the pointer leaves, gates --change feature, and report.

Her yes 12-18 (a-2026-12-18-5): when Add a track on a big selection skips some segments, the preview counts them but
doesn't show which; mark the skipped ones on the map, in red. Written against master 491d6a11e. Paths are under
`trainworld/` unless they start with `sim/` or `app/` (both under `trainworld/`). Nothing here was run.

## Simplest model and invariant
- **Store each segment's outcome once.** `add_track_plan` already keeps `reasons: Vec<Option<Issue>>`, one entry per
  segment of the pick: `None` for a segment that takes a track, the reason for one that is skipped. Today it throws that
  away and hands back `done` (counted separately as `batch_done + step2_placed.len()`, patched in the two fallback
  branches) and `why` (the first reason). `AddPlan` keeps `reasons` and the segments' pieces instead, and the count, the
  first reason and the skipped pieces are all read from it.
- **Invariant:** for every `AddPlan`, `done == reasons.iter().filter(None).count()`, `total == reasons.len()`, `why` is
  the first `Some`, and the skipped pieces are exactly the pieces of the segments whose entry is `Some`. So the number in
  the hover ("on 100 segments"), its reason line and the red on the map can never disagree.
  - It already holds in every branch of today's code (in-batch and step-2-placed segments stay `None`; every alone
    failure and both fallback branches write a reason for each segment they drop), so making `done` and `why` methods
    over `reasons` changes no answer.
- **Map:** the red draws on the renderer's existing refused layer (`renderer.setRefused`, drawn red over the pick's
  band), which today shows only the Rebuild quote's `red` pieces, owned by `BlueprintBox.refreshHighlight`. No new layer,
  shader or colour.
- **When it shows:** while the pointer is on the selection bar's Add a track button, the same moment the hover with the
  count appears. That is "the preview" in her words; drawing red on every selection would paint picks made for other
  reasons (speed limits, levels). Drawn whenever that hover's answer has skipped segments and Add a track is enabled.
- **Why nothing simpler:** working the skipped segments out in the app (pieces picked minus pieces that grew a track)
  would be a second copy of the rule and only possible after the click. The sim already knows them per segment.
- **Track rules:** no row added or removed. This is display only; R-rows on laying are untouched.
- **Goals:** no new refusal, rollback or undo; no goal made less true.

## Answer shape
- `TrackApi::preview_add_track` returns `[price, done, total]` followed by the pieces of every skipped segment (all
  pieces of each, in segment order), only when ok and `done < total`. Refused stays `[-1, 0, total]`; all done stays
  length 3 (checks/t3166-quad.mjs asserts `q.length === 3` on a full fit; it keeps passing unchanged).
- `addTrackAnswer` (clockEdits.ts) sends `[price, done, total]`, then, only when it already sends kinds (refused or
  `done < total`): the count n of skipped pieces, the n piece ids, then the kinds as character codes. One tail layout;
  n is 0 on a refusal.
- `useAddTrack` parses n and the pieces and returns them as `skipped: number[]` beside `counts`.

## Changes
- **sim/src/track/wasm/crossings.rs**
  - `AddPlan`: drop `done` and `why`; keep `ops`, `trial`; add `segs` (each segment's piece ids) and `reasons`.
    Methods `done()`, `total()`, `why()`, `skipped()` (pieces of segments with a reason), all over `reasons`.
  - `add_track_plan`: stops counting `done`; the fallback branches keep writing `reasons` as today and no longer set
    `done`. The `done == 0` early refusal reads the same vector. Its `ops` choice is unchanged.
  - `preview_add_track`: reads `p.why()`, `p.done()`, `p.total()`; appends `p.skipped()` when ok and done < total.
    Doc comment states the tail.
  - `add_track`: unchanged (reads `ops`).
- **app/src/workers/clockEdits.ts `addTrackAnswer`**: the tail layout above; doc comment updated.
- **app/src/ui/TrackPicture.tsx `useAddTrack`**: parse n, the pieces, then the kinds from after them; return
  `skipped`. Tip text and `counts` unchanged.
- **app/src/game/blueprintPick.ts**: a new signal `addTrackRed` (pieces to draw red for Add a track's hover), beside
  `addTrackPicked`. One writer, one reader.
- **app/src/ui/Blueprint.tsx `BlueprintBar`**: the Add a track button gets pointer enter and leave (local state, as the
  Build tab's rows do with `bpHover`); one effect writes `addTrackRed` = the answer's `skipped` while hovered and
  `add.ok`, else empty, and empties it when the bar or button goes away (tool change, empty pick, unmount).
- **app/src/map/blueprintBox.ts `BlueprintBox.refreshHighlight`** and its effect in the constructor: the effect also
  reads `addTrackRed`; the refused strokes are `addTrackRed`'s pieces when it is non-empty, else the Rebuild quote's
  `red` as now (still suppressed while `bpHover` is set). One owner of the layer, one list drawn at a time.
- **docs/ui-building.md** "Add a track" hover sentence: while hovered, the segments that cannot take one are outlined
  in red on the map.

## Readers, from a search
- **`preview_add_track`** (owner crossings.rs): app/src/workers/clockEdits.ts:783; sim/src/track/wasm/addtrack_tests.rs:27,
  :198, :203, :207 (`&p[1..3]`), :236; invariants_tests.rs:230; wasm/spread_tests.rs:2065 (`[0]`); wasm/t4116_tests.rs:51
  (`[0]`). All read indexes 0-2 only; a tail breaks none.
- **`AddPlan` / `add_track_plan`** (owner crossings.rs): crossings.rs:33 (`add_track`, `ops` only), :44
  (`preview_add_track`). No other file.
- **`addTrackAnswer` / query `addTrack`** (owner clockEdits.ts): workers/clockQueries.ts:58; ui/TrackPicture.tsx:32
  (`useAddTrack`); checks/t3166-quad.mjs:85-86 (full fit, length 3 kept); checks/lib/reads.mjs:619 (timing only).
- **`useAddTrack`** (owner TrackPicture.tsx): ui/Blueprint.tsx:254; ui/TrackPicture.tsx:72-73 (the track picture's +, one
  segment: ignores `skipped`); ui/inspector/PlatformPicture.tsx:112 (one piece: ignores it).
- **`setRefused`** (owner renderer.ts): map/blueprintBox.ts:336 (only writer); renderer.ts:1294 (context restore).
- **`rebuildQuote.red`**: game/rebuild.ts:40, :86 (made); map/blueprintBox.ts:330 (only reader).

## Deletes
- `AddPlan.done` and `AddPlan.why` as stored fields, and the separate `done` counter in `add_track_plan` with its
  three reassignments in the fallback branches.

## What the player will see
With the Select tool (or blueprint tool) and a big selection where some segments can't take another track, putting the
pointer on Add a track shows the same hover as now ("Add a track on 100 segments for $40M (blueprint)", "Some cannot:
..."), and the segments that won't get a track are outlined in red on the map, the same red the Rebuild preview uses for
track it can't rebuild. Moving off the button takes the red away. When every segment fits there is no red; when none
fits the button stays greyed as now. No new text.

## Not asked for
- Keep the red after the click, until the selection changes, so "Added a track on 100 of 101 segments" points at them
  too? (Today after the click the hover re-asks about one more track on top.)
- On touch there is no hover, so no red. Show it while the selection is up on touch screens?
- A hover on a red segment giving that segment's own reason (the sim has one per segment now)?
- Show the red whenever the selection is up, not only on the button's hover?

## Edit time and derived state
- **Edit time ok.** No new trial; `skipped()` is one pass over the pick's segments; the answer grows by the skipped
  pieces only. The app draws those pieces' points from `edgePts`, as the Rebuild red does.
- **Derived state:** `addTrackRed` mirrors the latest hover answer while hovered; its one writer is BlueprintBar's
  effect, keyed on the answer and the hover, so it follows a new answer (world version or pick change) at once.

## Production files
- trainworld/sim/src/track/wasm/crossings.rs#AddPlan#add_track_plan#preview_add_track
- trainworld/sim/src/track/wasm/addtrack_tests.rs#t4024_side_and_refusals
- trainworld/app/src/workers/clockEdits.ts#addTrackAnswer
- trainworld/app/src/ui/TrackPicture.tsx#useAddTrack
- trainworld/app/src/game/blueprintPick.ts#addTrackRed
- trainworld/app/src/ui/Blueprint.tsx#BlueprintBar
- trainworld/app/src/map/blueprintBox.ts#refreshHighlight#constructor
- trainworld/docs/ui-building.md

## Tests and done command
- **Rust, extend `t4024_side_and_refusals`** (addtrack_tests.rs; fixture `scene(true)` there, xm already at 16 tracks):
  the `[xm, wx]` preview's tail equals the pieces of xm's segment (`track_segment(xm)`), and `[wx]` alone has length 3.
  No new test.
- **Game run, one screenshot** (budget row "App logic"): fresh game by the player's path with `play.mjs`: lay a short
  double, Add a track on it until it refuses (16 tracks), lay a second double off on its own, select both, hover Add
  a track; the screenshot shows the full one in red and the hover saying 1 segment. If it doesn't reproduce in 2 tries,
  stop and report. Screenshot to `artifacts/trainworld/t6969/`.
- Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `agent_cargo.py wasm`,
  `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change feature`. No standing checks
  in the tree (budget); t3166-quad.mjs's full-fit `length === 3` holds by the answer shape and runs at release.
- **Changelog:** one raw item: "Hovering Add a track outlines in red the segments that won't get one." (area building).
- **Player text:** none added or changed.
- **Overlap:** no open tree (bspeed3, d6838, t5900, t6366, t6837, t6846, t7000, t7004) touches these files.

## Estimate
- T-6962 (same function, Neon) ran 37 min launch to landing (launches.jsonl:1566, landings.jsonl:1113, +163/-71);
  T-6954 38 min. This adds three small app edits and a screenshot: **about 45-60 min, Gemini Neon.**

VERDICT: simplest
edit time ok
derived state: addTrackRed, one writer (BlueprintBar's effect), one reader (refreshHighlight)
