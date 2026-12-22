# T-7414 plan: beta 0.5.0.6, two fixes carried onto 0.5.0.5's code

**Call made mid-build, 12-21 22:40 (orchestrator, to t7414-session):** Part 1 is fine and done. Part 2 was refused because of the form of the command: your rules allow `node <your scratch folder>/<name>.mjs` with plain arguments, not with `--name` style options. T-7397's worker ran the same script as: node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7397/session.mjs long75 75 5 2 (name, minutes, reading every, speed). The script already takes those positions, and a free CDP port default is in it. So run: node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7414/session.mjs dry5 5 5 2 and, when that works, the same with: long75 75 5 2. Use forward slashes. If that form is refused too, stop and report the exact text; try no other way. Another worker has a game open on the same build, so the default port must differ from its: if the port is taken, change the default inside your copy of the script. Wait for the long run with a light check every few minutes; it takes about 12 minutes to load and 75 to play. Then finish session.md with the table and the three answers. 

Written by the orchestrator, 12-21 21:55. The update's scope, checks and what waits for Anita: notes/plan-0.5.0.6.md. Paths are from `trainworld/`.

## Simplest model

**Invariant: 0.5.0.6 is 0.5.0.5 (`51ade46f3`, the last commit of its release branch) plus the named fixes and nothing else.** Tree t7414 starts at that commit, never at master. It is not landed on
master with `finish`: master already holds every fix. It becomes the release branch the build is made from.

## Changes, one commit-sized group each, in this order

1. **T-7407, money** (master `77c41b39f`): `app/src/workers/marketWindow.ts` and its test, `demandWorkerTools.ts`, `demandSums.ts`, the two docs. Its
   review says every hunk but `changelog/next.json` applies as it is.
2. **T-7254's PC spike formula, only if it can be taken alone.** On master the end of a stroke is placed with
   `mix(offset0, offset1, along) + corner` (`app/src/map/rendererShaders.ts`, `STROKE_VS`). 0.5.0.5's shader is a different text, so read what its
   end-of-stroke line does and change only how the sideways shift is carried past the end of a short segment. If that needs more than about 10 lines,
   or any other part of T-7254, leave it out and say so. notes/T-7408-diagnosis.md "Fault A" has the reasoning.
3. **T-7397, the lag** (from master once it lands; the orchestrator says when): all its groups, 7 and 8 included. Its report on 0.5.0.5: 1-4 need imports
   placed by hand; in group 6 both marks files also clear on `worldFrameEpoch`, which stays; `today.ts` and `cellIndex.ts` are the same in both.

Not in: anything else from master, T-7408, version numbers, changelog, player text (the orchestrator's).

## Deletes

What the two landings delete on master goes here too. Nothing is kept beside the new code.

## What the player will see

The game stays quicker over a long session if the freezes come from the memory, money stops jumping after an intercity change, and (if 2 goes in) no long
spikes on wide lines when zoomed out. Nothing new on screen.

## Edit time and derived state

As in T-7397 and T-7407: no scan added. Derived state: none new.

## Production files

- `trainworld/app/src/workers/marketWindow.ts#*` (new)
- `trainworld/app/src/workers/marketWindow.test.ts#*` (new)
- `trainworld/app/src/workers/demandWorkerTools.ts#figures`
- `trainworld/app/src/workers/demandSums.ts#dayResult`
- `trainworld/app/src/map/rendererShaders.ts#STROKE_VS`
- `trainworld/docs/demand-runtime.md`
- `trainworld/docs/code-map.md`
- and T-7397's own files, once it is on master

## Tests and done command

- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app` for marketWindow, demandWorkerQuery, solveGot and cellIndex (the last two after group 3)
- One game run of about 5 minutes on New York: load, draw a line, undo, open a marks view and the today panel twice; no page error, figures shown.
- `node trainworld/checks/gates.mjs --change fix`, for what applies to a tree cut from an older commit.
- For the report: `git diff --stat 51ade46f3`, and for each fix one line on where it differs from master's version and why.

The money fix can't be seen in a worker's game: that code can't open today's market packs. It is looked at on the release build, made with freeze
20261220-192931 (orchestrator, 12-21). The orchestrator runs the rest: held saves, smoke, `perf_bench` on New York, and the 75-minute session at night.

## Estimate

About 40 to 60 minutes, builder Opus.

VERDICT: simplest
