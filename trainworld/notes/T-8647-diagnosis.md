None of the three is a new release-blocking bug from `00136097..d834bfd3`; the update is safe to ship.

1. **`t3196-download-stall.mjs` (T-8648) — pre-existing race (check + minor game edge case)**
- **Logs:** Different places. Run 1 timed out at startup ([t3196-download-stall.mjs:43](file:///C:/Users/anita/projects/maps/trainworld/checks/t3196-download-stall.mjs#L43), 120 s, load flake); retry failed only at [L95](file:///C:/Users/anita/projects/maps/trainworld/checks/t3196-download-stall.mjs#L95) (`retry cleared the estimate without changing the price`).
- **Commits:** No changes in [roadFeed.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/roadFeed.ts); `af4a6cde1` (`clockGround.ts`) and `3327d1b09`/`395445de0` (`quotes.ts`) are intentional and unrelated (no `next.json` entry).
- **Cause:** Check calls `route.abort()` ([L91](file:///C:/Users/anita/projects/maps/trainworld/checks/t3196-download-stall.mjs#L91)) then immediately posts `preQueue` `retryGround()` ([L93](file:///C:/Users/anita/projects/maps/trainworld/checks/t3196-download-stall.mjs#L93)). If an abort has not yet cleared `roadFeed.fetches` ([roadFeed.ts:77-80](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/roadFeed.ts#L77-L80)), `ensure()` reuses the aborting promise, `finishEstimate()` ([clockGround.ts:622](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L622)) still sees `RoadsMissing`, and `~` stays.
- **Player impact:** Minor pre-existing edge case — clicking Retry while a road tile is mid-stall does not re-fetch it until its 45 s timeout ends, leaving `~` until another retry or Construct.
- **Fix:** In [roadFeed.ts:77-87](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/roadFeed.ts#L77-L87), retry once in `ensure()` if a reused promise resolves without adding `key` to `inModel` (or wait for aborts to settle before `retryGround()` at [t3196-download-stall.mjs:91-93](file:///C:/Users/anita/projects/maps/trainworld/checks/t3196-download-stall.mjs#L91-L93)).
- **Certainty:** High; printing `final` and `await total.innerText()` at L95 on a repro settles it.

2. **`t1177-cross-everyday.mjs` (T-8649) — check out of date**
- **Logs:** Identical in both runs at [t1177-cross-everyday.mjs:76](file:///C:/Users/anita/projects/maps/trainworld/checks/t1177-cross-everyday.mjs#L76): `period 4 bos` `citySummary[3]` (`walk`) is `45626.03431468186` vs `45626.03431468188` (delta `2e-11`, ~2–3 ULPs of `f64`); all other fields bit-identical.
- **Commits:** Intentional demand changes in `00136097..d834bfd3`, most likely `54fd39f6e` ("Attractions have their own bubbles...", [T-8614.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8614.md), `next.json` `c384`), shifted `bos` everyday `walk` so shared-line crowding MSA ([solve.rs:145](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/solve.rs#L145), [everyday.rs:1654](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L1654)) rounds by 2–3 ULPs (same class as `b5fa5f2de`'s fix for `citySummary[7]`).
- **Player impact:** None (`2e-11` walked trips out of 45,626).
- **Fix:** In [t1177-cross-everyday.mjs:75-76](file:///C:/Users/anita/projects/maps/trainworld/checks/t1177-cross-everyday.mjs#L75-L76), compare `citySummary` floats with `close(actual[i], expected[i], 1e-12, what)` instead of bit-exact `assert.deepEqual`.
- **Certainty:** High; running `t1177` on `54fd39f6e~1` vs `54fd39f6e` pins the exact commit.

3. **`t7482-beta-merge.mjs` (T-8647) — computer full**
- **Logs:** Different places. Run 1 passed 4 cases then timed out (120 s) at [L151](file:///C:/Users/anita/projects/maps/trainworld/checks/t7482-beta-merge.mjs#L151) (`once()`, no faults); retry passed 7 (including L151) then timed out at [L164](file:///C:/Users/anita/projects/maps/trainworld/checks/t7482-beta-merge.mjs#L164) (`once('full')`), both at [L101](file:///C:/Users/anita/projects/maps/trainworld/checks/t7482-beta-merge.mjs#L101) waiting for `.start-saves .start-save`.
- **Commits:** `betaSavesMoved`/`listSlots` ([saveFile.ts:1089-1227](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1089-L1227)) untouched. Start screen changed intentionally in `f0a7ff819` (T-8439: `#page-loading.opening`) and `0907a849f` (T-8602, [T-8602.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8602.md), `next.json` `c372`: `.start-menu.has-saves` rises); neither hides `.start-saves .start-save`.
- **Cause:** Overloaded machine (same run timed out `app-tests.mjs` at 3 min and `t3196` at 120 s, both passing on retry; `t7482` opens ~11 uncached Vite+WebGL pages).
- **Player impact:** None expected.
- **Fix:** None in game; on timeout at [t7482-beta-merge.mjs:101](file:///C:/Users/anita/projects/maps/trainworld/checks/t7482-beta-merge.mjs#L101), log `errors` and `#page-loading`/`.start-menu` DOM to rule out a rare IDB/lock hang.
- **Certainty:** Medium-high; one clean run of `t7482-beta-merge.mjs` on an idle machine settles it.

VERDICT: simplest
