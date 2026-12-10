# T-5464 plan: a track's lines side by side on the Kaubamaja loop (half 1 of the 12-10 diagnosis)

Read-only plan against master 80b64f811 (band files identical to 5fa7ea186). Paths under `trainworld/app/src/map/` unless
they start otherwise. Nothing here was run; the numbers quoted are T-5464's 12-05 Line-view look (notes/T-5464.md).

## Why the six earlier fixes didn't reach her picture (from the code)
A stroke's sideways place is `prof`/`entry` from `bands.of` / `bands.back` (networkLines.ts `rowStrokes`), and those
are made by `lineBands.ts` `bands()`: per line run, samples -> ribbon per sample (`ribbonAt`) -> per-line passes that
replace a sample's ribbon (short-run drop, "hold", the fit/snap S-curves) -> knots.
- **T-5398** (`bandConstants.ts` `bandWidth`) and **T-5464 Traffic** (`rendererShaders.ts` `lineK`): how wide a band is
  inside its slot. The slot numbers (`slotShift` via `shiftIn`) were untouched.
- **T-2141** (`ribbonPull`): how far a ribbon's middle may pull a line off its track. Slots untouched.
- **T-5473, T-5854**: rails and strokes now come from the sim's rows, but every row is still placed with the profile
  lineBands made from `BandLine.path` and `back` (networkLines.ts `rowStrokes`, the `prof`/`entry` lines).
- **T-5878**: the sim pairs a forward and a return row on a plain double. App slots untouched.
- None changed `bands()`. Since T-4814 (2628ee0bf) only caches touched it. So the two faults below were never reached:
  1. **A line's band is cut where its first run ends.** `expandRuns` makes run 0 (`path`) and a separate return run
     (`back`, key `BACK_KEY + id`) with its own profile. Lines 4 and 17 end run 0 at Kaubamaja, mid-loop, and carry on
     round the loop in the return run. So the pair walk (`part`) hits a path end on 48 and walks back, but walks on from
     46. That gives the order swap between 48 and 46. The two profiles also meet there with no curve between them:
     the joint jump (Line 17 -0.40 to +0.69). And every per-line pass sees a short run at a path end (19+48), not the loop.
  2. **A run can take a ribbon that has a slot for a line not on its track.** The short-run drop keeps a neighbour's
     ribbon if the line's own-edge lines are *in* it (`keeps`: one way only). A path end counts as "no neighbour": it
     passes. So a 2-line stretch takes a 3-line ribbon's slots. The hold checks distance (`sepAlong`), but the drop doesn't.

## Simplest model and invariant
- **Invariant:** at every point of a track, the bands across it are exactly the lines on that track there, in adjacent
  slots, in one order along any stretch with the same lines. Inside a change curve at a node where lines join or leave
  (T-2058's S-curve, her approved look), lines move between the two layouts together.
- **Model, two rules, both "one source":**
  - **One chain per line where the train carries on.** Where the return run starts at the node run 0 ends, and leaves
    by another edge (a loop or balloon terminal, not a turnback), the line is laid out as one run, `path` then `back`.
    That is how the train runs and how its rows are drawn. The profile is split back into `of` and `back` with today's
    shapes, so no reader changes. The walk, the runs and the curves then see the whole loop, like a line that passes
    straight through.
  - **A ribbon is carried onto a stretch only if it fits the stretch** (`carries`, one predicate for the drop and the
    hold). The ribbon kept must give the line's own track exactly the lines on its own edge there, both ways. Every other
    line in it must have a track within `HOLD_M` all along (`sepAlong`, today hold-only). Otherwise the stretch keeps
    its own ribbon, and fit/snap place the curves as they do today.
- **Why not the drawn rows as the band list (the brief's ideal):** the loop's two lines are on the loop in the paths and
  in the rows alike. Swapping the input list changes nothing in her picture: the slots go wrong after the input, in
  the run cut and the carry. Rows as the list belong to half 2 (a line's several strokes on one piece, T-6004).
- **Why not per-track easing (one block value per place for every line on it):** it's the fully stored-once answer.
  But it replaces the per-line run/drop/hold/smooth/align passes and T-4153's windows, kept samples and splices. That's
  about 3 landings and 400+ min, and edit time is at risk. The two rules remove every way her shape breaks the
  invariant: the cut and the carry are the only places where two lines on one track read different ribbons. Note it
  in DECISIONS.md under map look as the next step if a third shape turns up.

## Places that change
- **lineBands.ts `lineBands` / `expandRuns`:** `expandRuns` takes `ends`. For a line with `back`, if `back[0]` starts at
  the node `path`'s last entry ends at, and on another edge, it makes one `BandRun`: path and tracks joined (NaN where one
  side has no tracks), plus `split` = `path.length`. Otherwise it makes today's two runs.
  - `sameBandRun` covers the joined path already. `patchOn` needs no change: a chained line has no run 1.
- **lineBands.ts `bands()`, the per-line loop:**
  - Replace `keeps(u, x)` with `carries(u, x)`. A missing `x` (path end) still passes.
  - Two parts: (a) the lines of `x`'s ribbon on the track holding this line (its shape entries on that line's edge) equal
    `linesOf(edgeAtSample(j))` at every sample of `u`; (b) `sepAlong` over `u` against `x`'s other lines is `HOLD_M` or
    less.
  - The short-run drop asks `carries` of both neighbours. The hold asks `carries(x, a)` in place of `keeps(x, a)` and its
    own `sepAlong` call (it keeps `sub`, the key match and `HOLD_RUN_M`).
  - `sepAlong` already pushes its box to `holdBoxes`, so an edit near a carried stretch redoes the line and widens its
    window. No new dependency tracking.
- **lineBands.ts, the profile maps:** where `later` sets `mine.profile`, a chained line also keeps its two parts: entries
  before `split` and from `split`. A part with no nonzero entry (`nzE`) is null, as a lone run is today. Each is a new
  array only when the profile is.
  - The `of`/`own` and `back`/`backOwn` loop reads the parts for a chained line. `LineMemo` gets `parts`.
  - `profile` stays the whole chain's, for `copyEntries` and splices.
- **lineBands.test.ts (new, vite-node, built like curvedTerminus.test.ts: hand-made local-unit points and ends).** Two
  shapes. Assertions are on `lineBands` output read with `profileAt`.
  - **A, her loop:** a double edge (lines 1, 7, 22) to node J. Line 1 goes on along a diagonal through the loop's middle,
    20-60 m from it. A one-way single-track loop of five edges, J back to J, about 600 m. Lines 7 and 22 have run 0
    ending mid-loop at K and `back` going on round from K and back along the double.
    - Must show: on all five loop edges, at 20 points each, 7 and 22 are exactly `BAND_SHARE` apart, with the same sign
      everywhere.
    - Their mean is 0 outside the two end curves.
    - 7's and 22's values at K from `of` (last entry's end) equal those from `back` (first entry's start).
  - **B, a short stretch:** lines 7 and 22 leave the double for a 150 m single-track stretch and rejoin. Must show both
    are centred on it (mean 0, adjacent).
  - The test runs on master first and must fail on A as her picture does (not adjacent on the end of run 0, or a jump at K).
- **Docs:**
  - docs/ui-map.md "Along each line" (the drop/hold sentences): the ribbon kept must give the line's own track
    exactly its lines and keep every other track within 50 m. A line whose return run carries on round from where
    its first run ends is laid out as one.
  - docs/track-rules.md R39 tests column: add `app/map/lineBands.test.ts`.
  - notes/T-5464.md: the master debug reading (step 1), and before/after.

## Readers, from a search
| What moves | Readers (file:line) | Owner |
|---|---|---|
| run 1 / `BACK_KEY` (fewer of them) | lineBands.ts:144, :185-196, :245, :375-400, :2481 | lineBands.ts |
| `BandLine.back`, `backTracks` (input, unchanged) | networkLines.ts:1042-1043 (made); checks/t4153-net.mjs:135 | networkLines.ts `bandIn` |
| `LineBands.of/own/back/backOwn` (same shapes) | networkLines.ts:707, :736-738 (`makeSamples`), :1152 (`rowStrokes`), :1236, :1246, :1249; lineBands.ts:179, :244-245, :2475-2488 | lineBands.ts |
| `LineBands.order` (loop edges' values) | networkLines.ts:1111 (length only); lineBands.ts:251; checks/t1799-bands.mjs:42, :77, :85, :87 | lineBands.ts |
| `keeps` -> `carries` | lineBands.ts:2071-2075, :2082, :2103 | lineBands.ts |
| `sepAlong` (now the drop's too) and its boxes | lineBands.ts:1607, :2105; boxes: :1310-1315, :2022-2029, :2277-2282, :2467 | lineBands.ts |
| `dropped` (same meaning) | lineBands.ts:2068, :2086, :2108, :2115, :2138-2139, :2222 | lineBands.ts |
| `LineMemo.profile` (+ `parts`) | lineBands.ts:579, :2380, :2468, :2480-2486; bandSweep.ts:497 (`copyEntries`, whole chain) | lineBands.ts |
| `CORRIDOR_MIN_M`, `HOLD_M` | bandConstants.ts:30, :56; read only in lineBands.ts | bandConstants.ts |

## Deletes
- `keeps` in `bands()` (folded into `carries`).
- The hold's own `sepAlong` call and its `keeps` call (it asks `carries`).
- Run 1 for every chained line.

## What the player will see
At Kaubamaja in Tallinn, the red Line 4 and the salmon Line 17 are drawn touching each other over the single tram loop,
centred on it. There's no grey strip between them, no swap partway round, and no jump at the Kaubamaja stop. Other
tram loops and balloon termini where a line's return run carries on round look the same way. A short single-track
stretch that two lines take off a shared double keeps them centred on it rather than in the double's slots. Nothing
else moves. Zoomed in past about 16.5, where bands give way to lanes, two lines on one single track are still drawn
over each other (see the question). No new text. One changelog item, map area, `--fix`: "Lines sharing a tram loop
are drawn side by side with no gap between them".

## Edit time and derived state
- **Edit time ok.** A chained line has the same entries as its two runs had (today's return run already lays out its
  whole path). `carries` runs `sepAlong` only for short runs with lines from another track, in lines already being
  redone, as the hold does. No whole-save work per edit, no new scan inside a loop over lines.
- **Derived state:** `LineMemo.parts`, made in the same place as `profile` and replaced with it. Nothing else.

## Production files
- app/src/map/lineBands.ts
- app/src/map/lineBands.test.ts (new)
- docs/ui-map.md
- docs/track-rules.md (R39 tests cell)
- notes/T-5464.md
- Read only: networkLines.ts, bandSweep.ts, corridors.ts, bandConstants.ts.
- No open tree touches these (checked `git diff master...` for each tw/ branch).
- **Half 2 (T-6004), separate:** sim/src/track/wasm/polylines.rs `pair_rows`, polylines_tests.rs,
  app/src/workers/railPolylines.ts, networkLines.ts `rowStrokes` (`drawnBy`), strokeWidth.test.ts.
  - It shares only docs/track-rules.md (E19 row; this plan edits R39). This plan reads `rowStrokes` and doesn't edit it.

## Done command and tests (Claude; vite-node is allowed for Claude)
1. **Before any edit:** the new test (shapes A and B) on master's code: A must fail.
   - Then read master's per-line debug on her save: `lineBands(..., { debug })`, called in the page as
     checks/t1799-bands.mjs does, with `back` from `backPathOf(l.runRows)`. Record lines 7 and 22's runs, keys, dropped
     and holds on edges 19, 48, 46, 21, 17 in notes/T-5464.md.
   - **Stop rule:** if the debug shows neither run 0 ending at Kaubamaja nor a carried 3-line ribbon, stop and report
     what it shows. If A doesn't reproduce in 2 tries, build A from those real inputs (edges within 600 m of node 305).
2. **Before shots, master, same run:**
   - `node trainworld/checks/look.mjs --url http://localhost:<port>/ --fixture artifacts/trainworld/tallinn-repro-day77.save --steps artifacts/trainworld/scratch/t5854/tallinn.json --shots <scratch>/before`,
     plus a `tal-kaubamaja-z16` shot (`[24.7536,59.4342,16]`).
   - The same with the real NYC save and `t5854/nyc.json`.
3. **After the change:**
   - `npx vite-node src/map/lineBands.test.ts` and `npx vite-node src/map/bandConstants.test.ts` (from trainworld/app).
   - `npm run check --prefix trainworld/app`.
   - The same look runs into `<scratch>/after`, compared with `t5854/diff.py`'s method.
   - **Stop rule:** `tal-kaubamaja-z15` and `-z16` show no grey between red and salmon. Any changed pixels on the NYC
     shots, `tal-z14` or `tal-bastioni-z17` sit on a line that chains or a short stretch that no longer carries.
     Name each. Any other difference: stop and report.
   - One game run with `?patch=check` on the day77 save and one edit by Kaubamaja (remove and re-add a Line 4 stop):
     no "T-2238 check" or "T-4153 check" error in the console.
   - `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** App logic (typecheck + 1 game run; the look sheet is that run). No benchmarks.
- **Fixture:** hand-built in the test, as curvedTerminus.test.ts. Her save is
  artifacts/trainworld/tallinn-repro-day77.save (maps root), and the cameras are artifacts/trainworld/scratch/t5854/tallinn.json.

## Estimate
- **Similar:** T-5854 (strokes from rows, +347/-764, Opus) took 54 min over two runs. T-5464's own Line-view look took
  12 min. T-5398 took 11 min.
- **This:** about 60 lines in lineBands.ts, a 130-line test, three doc edits, a debug reading and two look sheets.
  **About 90-110 min, one landing.**
- **Builder:** Claude Opus. It's map drawing, and its tests run under vite-node.

## Open question for Anita
Zoomed in from about 16.5, the bands give way to lanes. Two lines on one single track are then drawn over each other on
the one rail, so salmon hides under red. That's the T-1799 design: lines go onto their real tracks, and a single track
has only one. Should a single track that carries more than one line keep its lines side by side at every zoom? I'd say
yes. It's a small separate renderer task (the band fold in rendererShaders.ts), not part of this landing.

VERDICT: simplest for half 1 at one landing. The fully stored-once version is per-track easing, about 3 landings, kept
for a third shape.
edit time ok
derived state: LineMemo.parts, made and replaced with profile
