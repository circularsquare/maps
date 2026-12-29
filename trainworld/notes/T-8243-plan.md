# T-8243 plan — No drawn gap where a line calls twice

**On the edge.** The evidence identifies the join and the zoom, but does not establish whether the player sees a step there. I would make that the first decision in this landing. I would not authorise a drawing change or a weaker check on the screenshot alone.

Read against master `a2b3d05c98175bc0afa91700c7b513de50e62ba0`. All repository paths below start at `trainworld/` unless otherwise indicated. Nothing changed.

## Cause first

The two strokes that should join are **the stroke leaving one routed row of piece 15 and the stroke entering the next routed row of piece 15, on Loop8's run 0**. At least one is a paired stroke.

The original game log supplies information missing from the picture.

- `C:/Users/anita/AppData/Local/Temp/tw-play/8800.log:4` records “3.10 px apart (banded, z15.9), pieces 15 -> 15, run 0 (pair)”.
- `../artifacts/trainworld/scratch/t8232/i5.js:2,9-14` takes the picture at **17.2**.
- Both `../artifacts/trainworld/scratch/t8232/i5-banner.png` and `../artifacts/trainworld/scratch/t8232/i5-8800.png` show continuous purple strokes around calls 13 and 14 at that zoom. Those calls are on different tracks. Joining their circles directly would be wrong.

Master splits routed rows into windows, allowing a row to share a stroke over only part of its length (`sim/src/track/wasm/polylines.rs:734-792,892-945`). Each routed row names the stroke drawing it (`:963-966`).

I5 takes the two consecutive rows, finds their drawn ends, applies the stored sideways moves and the opening of paired tracks, and measures the distance between the resulting positions (`app/src/map/drawnJoins.ts:58-107,115-141`).

At Berlin's latitude the last fully packed sample is approximately zoom 15.9. The ordinary line width there is 10.64 px, giving an ordinary unshared threshold of 2.66 px (`app/src/map/strokeWidth.ts:11-23,44-48`, `app/src/map/rendererParts.ts:80-93`). The reported 3.10 px exceeds that threshold.

**That explains the banner. It does not establish 3.10 px of empty map.** The check measures displacement, including a sideways step. Round ends can overlap while their centres differ (`docs/ui-map.md:146-147`).

I couldn't establish which two `drawnBy` values, stored moves and rail sides produced that displacement. The saved log lacks those values. A pair-to-single transition is plausible, but a transition between two pairs is also possible. The screenshot cannot settle visibility at 15.9.

## Simplest model and invariant

**Each consecutive passage along a line meets on the rail the train actually follows, using the same stored drawing positions the map uses.**

The sim already owns the route, stroke membership and shared meeting places. No new stop identity, join registry, repeated-station flag or repair after an edit is needed.

A simpler comparison of stroke middles loses the distinction between the two rails of a pair. Comparing whichever two rails happen to be closest can conceal a real wrong-rail jump. The existing control demonstrates that distinction (`app/src/map/drawnJoins.test.ts:193-206`).

Rule for the player — A line continues along its chosen track through a station, however many times it calls there. Exceptions none.

**Track rules** — R37, E19, R38 and R39 (`docs/track-rules.md:180-183`). Add 0 rows, remove 0, rewrite 0. No new words to count.

**Goals** — None further away. This protects Lines and trains on the map 2 and 3 (`GOALS.md:39-40`). No new refusal, rollback or change to a picked platform. Track 4, 6, 8 and 9 remain unchanged (`GOALS.md:8-35`).

## One landing

1. **Establish the two ends before editing production code.** Replay the Berlin case below on master's code in the worker's own game. Read the banner detail, locate the reported join, and inspect its two consecutive routed rows through `clockMain.drawnLines`.
2. Record the row indices, direction, branch, stroke membership, segment ends, lane pitch, rail side, stored place moves and shares, and the two contributions to the gap at the winning sample. Compare with the ordinary unselected Line view at that location, at zoom 15, the reported fold and 17.2. Keep the evidence in scratch.
3. Compare `drawnEnd` and `joinGapPx` with `rowStrokes`, `strokeEnd` and the vertex shader's actual movement of those same ends. In particular, distinguish a routed rail from an absorbed crossover and a shared pair from its individual members.
4. **If the drawing is continuous and I5 measured different positions from the renderer**, correct the mistaken interpretation in `drawnEnd` or `joinGapPx`, whichever owns it. Use the existing stroke data and width helpers. Extend the existing drawn-join fixture with the captured case.
5. **If the drawing is continuous and I5 measured it faithfully**, leave production code alone. Report the evidence. Changing the general meaning of a visible step needs a separate decision. Do not raise the threshold to silence this example.
6. **If the step is visible**, stop the check-only landing. Trace whether the two ends already share a meeting point in `route_joints`, `meeting_points`, `ease_onto_doubles` and the place table's `row`. Report the first divergence and plan the drawing correction as a separate landing against that evidence. Do not hide it in I5.

This is one bounded diagnosis and possible check correction. A change to the sim's placement model is outside this landing. Its scope cannot yet be estimated responsibly.

## Readers and owners

Grep results below cover the proposed check-only change. No production data changes owner.

| Thing and single owner | Readers, including tests |
|---|---|
| `drawnEnd` — `app/src/map/drawnJoins.ts:58` | `app/src/map/drawnJoins.ts:119-120`; `app/src/map/drawnJoins.test.ts:7,154,164,199` |
| `joinGapPx` — `app/src/map/drawnJoins.ts:96` | `app/src/map/drawnJoins.ts:138`; `app/src/map/drawnJoins.test.ts:7,41,45,49,53,57,61,66,72,76,157,171,182,203` |
| `drawnJoinBreaks` — `app/src/map/drawnJoins.ts:110` | `app/src/workers/clockInvariants.ts:8,48`; `app/src/map/drawnJoins.test.ts:7,104,126,148,237,244` |

Existing sources to read, with no ownership change:

| Thing | Owner and relevant use |
|---|---|
| Consecutive passage | `app/src/workers/railPolylines.ts:446-447`, read by `app/src/map/drawnJoins.ts:118` |
| Pair crossover membership | `app/src/workers/railPolylines.ts:52-55,72`, read by `app/src/map/drawnJoins.ts:119-120` |
| Routed row to drawn segments | `app/src/map/networkLines.ts:872,892-919`, read by `app/src/map/drawnJoins.ts:58-67` |
| Shared meeting point | `sim/src/track/places/near.rs:333-369,382-399,581-584`, used by `sim/src/track/places/table.rs:144-163,553-574,626-657` |
| Stored place interpolation | `app/src/map/linePlace.ts:13-21,50`, read by `app/src/map/drawnJoins.ts:80-87` |
| Drawn spacing and width | `app/src/map/strokeWidth.ts:44-54,171-176`, used by `app/src/map/rendererShaders.ts:312-318,439-446,506` and `app/src/map/drawnJoins.ts:81-89` |

## Deletes

Delete the incorrect calculation at its owner if the replay proves one. Retain no parallel calculation, old-result fallback, repeated-stop exception or special case for piece 15.

Remove the scratch instrumentation after recording the evidence. No saved data or save conversion changes. If no faulty calculation is found, delete nothing from production.

## What the player will see

The line keeps its selected platforms, route, width and colour. A player sees no change from a correction confined to the developer check. The red developer banner disappears only if it was reporting a join incorrectly. The existing “Runs the same track twice” warning stays.

## Not asked for

None. No new controls, shortcuts or changes to the player's line.

## Edit time

No whole-world scan inside a loop over stops, pairs or lines. No skipped cache, new placement pass, whole-save work or preview work. Keep the existing changed-line selection and placed-row gate (`app/src/workers/clockInvariants.ts:46-48,82-97`). The proposed check correction uses only the two ends already being inspected.

## Derived state

None added. The existing route rows, stroke membership and place table remain authoritative. Stops and waypoints need no separate treatment because I5 reads their resulting routed rows.

## Production files

Conditional on proving a check error, with no new production files.

- `trainworld/app/src/map/drawnJoins.ts#drawnEnd#joinGapPx`
- `trainworld/app/src/map/drawnJoins.test.ts#makeRow#joint#gaps` — extend the existing fixture and assertions.

No Rust, rules, wiki, player strings or changelog change for a developer-check correction.

If the evidence supports no change, there is no production landing. If it supports a drawing change, this file list is insufficient and must be replanned.

## Done command, fixture and budget

**Builder** — Gemini Neon. App logic budget, typecheck and one game run, no benchmarks (`CLAUDE.md:119-125`). Use the worker's own Vite and Berlin game.

**Fixture** — Copy the closed-ring geometry from `docs/test-scenes.md:40`, `sim/src/track/wasm/tests/scenes.rs:497`. Use the original four-track Berlin variant and its actual editing sequence from `../artifacts/trainworld/scratch/t8232/setup2.js:1-20`, `line3.js:1-10`, `exact.js:1-6` and `i5.js:9-14`. Keep automatic crossovers and the waypoint. Use the platform buttons corresponding to the original clicks. If it doesn't reproduce in two runs, stop and report the shape needed.

**Master result** — The original 8800 run reported one I5 place, 3.10 px at z15.9, piece 15 to 15, run 0. The picture confirms the separate repeated-track warning. I have not rerun the fixture on current master. Establish that baseline in the worker's game before changing anything.

**Test place** — Extend the existing Tashkent cut and packed-joint cases (`app/src/map/drawnJoins.test.ts:81-113,134-182`). No additional Rust track test or standing game check.

The captured case must reproduce the old numerical result before correction. The corrected check must agree with the actual drawn ends. Preserve detection of displaced singles, wrong-rail transitions and genuine parted host rails (`:53-54,193-206,240-246`). Keep the existing visibility threshold and all nine basic cases.

**Commands**, from the repository root, with the scratch replay prepared by the worker:

- `node trainworld/checks/play.mjs do --file artifacts/trainworld/scratch/t8243/loop.js`
- `npm run test:ts --prefix trainworld/app src/map/drawnJoins.test.ts`
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/play.mjs reload` for the corrected replay in the same game.
- Done command `node trainworld/checks/gates.mjs --change fix`

The worker allowlist returned allowed for Gemini and Claude for these commands. I supplied the existing temporary-directory location in memory because Python's automatic temporary-directory write probe fails in this read-only environment. I ran no game, test or gate.

**Stop rule** — Stop if the captured master case cannot be reproduced, the player-visible step is real, the proposed correction hides the existing wrong-rail or parted-rail controls, or the result needs a new threshold. Leave the original check intact in those cases.

## Estimate

**45–70 minutes**, including the evidence capture, for one Neon run.

Comparable work was T-7148, about 32 minutes from launch to landing, 59 lines added and 27 removed (`notes/launches.jsonl:1743`, `notes/landings.jsonl:1238`), and T-7156c, about 16 minutes, 22 added and 9 removed (`notes/launches.jsonl:1754`, `notes/landings.jsonl:1251`). Allow extra time for recreating the exact loop and comparing the drawing.

**Remaining uncertainty** — The precise source of the 3.10 px displacement and visibility at normal zoom are unverified. The simplest justified next step is to inspect the existing two stored stroke ends. A repair system would be premature.

VERDICT: simplest
