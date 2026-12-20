# T-7065 plan: a level change's refresh waits for quiet like an edit's

**Call made mid-build, 12-20 06:38 (orchestrator, to t7065):** Code review passed (artifacts/trainworld/review/t7065-code-review.md). Now the plan's one game run, as its stop rule says: her NA day-861 save, on master's build and on your tree's, a level change after load with no edit in the last 2 minutes. Master sends the whole-save refresh within seconds of the refine; the tree sends none before 2 minutes after the refine's done, and does send one after. Use wait.mjs or play.mjs waits, no sleep loops. Report the times from both, then Fate: done if it holds. No benchmark is wanted.

Serves goal P3 ("The city you're looking at loads without waiting for the rest of the save"), and helps P1. Written
against master e816cff86 (T-6594 landed as af4084fdd). Not track work: 0 rule rows added, 0 removed. Nothing here was run.

## The cause

A level change (coarse to fine, 2 s after a pan) reopens the zone and its solve is a T-1609 local refine (2.8 s for
Philadelphia on the 12-14 NA run). Its periods are held `LOCAL`, so `DemandClientPublish.solveDone` counts it towards the
idle refresh (T-1736 added `|| !this.localEdits` on purpose, so a refine's periods are solved whole some time). But
`refreshSoon` times the refresh from `editAt`, the last *edit*. With no edit in the last 2 minutes the timer is already
past and the refresh, a whole-save solve (220 s on 1 worker), starts at once: 0.3 s after the refine in the 12-14 run
(notes/city-load-scale-2026-12-14.md). While it runs, every other zone's level change and newly opened zone waits
behind it (`flush` holds while `firm()`), and an edit past 40% of it waits for its end (T-3925), so a pan followed by an
edit can wait minutes. Her decision (DECISIONS 2026-11-24, T-2188) is "a quiet refresh 2 minutes after the last edit".

## Simplest model and invariant

**Invariant: the idle refresh starts `REFRESH_IDLE_MS` after the later of the last edit and the last local result not
made by an edit (a level change's refine, or a kept local result shown at a load), and never sooner.**

The model: store that second moment once (`localAt` on `DemandClientPublish`), written where such a result lands, and
time the refresh from the later of `editAt` and `localAt`. `localEdits` keeps its meaning and T-1736's counting.

Why nothing simpler works: (a) never refreshing after a refine (the 12-14 note's "count only edits") is a one-token
change, but a player who only pans would keep refined periods solved against frozen loads for the whole session, which is
what T-1736 removed; it reverses that call for no gain once the refresh is quiet. (b) Writing `editAt` at a refine
(as `noteCachedLocal` does now) makes `editAt` mean two things, and `asideSoon` reads it as the last edit.

## Changes

- `DemandClientPublish`:
  - new field `localAt` (performance.now(), 0 at start), doc: when the newest local result not made by an edit landed.
  - `solveDone`: in the branch where the solve leaves a local result, when this solve refined zones (`s.local` has
    any) set `localAt` to now. Counting of `localEdits` unchanged.
  - `noteCachedLocal`: sets `localAt` instead of `editAt` (`editAt` then means only "the player's last edit", as its doc
    says; `asideSoon`'s quiet wait is unaffected since a side job needs an edit's solve, which writes `editAt`).
  - `refreshSoon`: the wait runs from the later of `editAt` and `localAt`; its doc comment says so.
- `demandClientCores.ts` `REFRESH_IDLE_MS` comment: "after the last edit or level change".
- docs/demand-runtime.md, "The idle refresh" paragraph: 2 minutes after the last edit or level change, with a local
  result shown (a city edit's or a T-1609 refine's). The "Levels of detail" sentence on the refresh needs no edit.

## Readers, from a search (owner: `DemandClientPublish`; `editAt` also written by `DemandClient.submitNetwork`)

| Thing | Readers (file:line) |
|---|---|
| `localEdits` | demandClientPublish.ts:68 (def), :118, :448, :450, :483, :491 |
| `editAt` (pub) | demandClientPublish.ts:83 (def), :119, :484; demandClient.ts:674 (writer); demandAside.ts:127 |
| `refreshSoon` | demandClientPublish.ts:120, :454, :481 (def) |
| `noteCachedLocal` | demandClientCache.ts:230; demandClientPublish.ts:117 (def) |
| `REFRESH_IDLE_MS` | demandClientCores.ts:494 (def, comment :489-493); demandClientPublish.ts:51, :484, :493 |
| `Solve.local` | demandClientCores.ts:284 (def); demandClientSolve.ts:549 (writer, from `done.local`); no other reader |

No check or tool reads `localEdits`, `editAt` or `refreshSoon` (searched checks/ and tools/; `clockPanic.ts`'s
`saves.editAt` is another field). t4220-aside-equal.mjs posts `refresh: true` to workers directly: unaffected.

## Deletes

- `noteCachedLocal`'s write of `editAt`.

## What the player will see

On a big save, looking at a city until it is worked out in detail no longer starts a recalculation of the whole save
right away. That recalculation now waits for 2 minutes with no edits and no other city changing detail, as it does
after an edit. An edit made soon after panning around no longer waits minutes behind it, and other cities changing
detail are not held up. Figures are the same once the quiet recalculation lands. No new strings. One changelog item
(loading, `--fix`): an edit made soon after looking at a new city no longer waits for the whole save to be calculated again.

## Not asked for

None.

## Edit time and derived state

No scan, no cache skipped: one timestamp written per solve done and per kept local load. Derived state: `localAt` is
a stored moment, read only by `refreshSoon`; nothing to keep in sync (the refresh's `max` reads both moments fresh).

## Production files

- trainworld/app/src/workers/demandClientPublish.ts#localAt#solveDone#noteCachedLocal#refreshSoon
- trainworld/app/src/workers/demandClientCores.ts#REFRESH_IDLE_MS (comment only)
- trainworld/docs/demand-runtime.md ("The idle refresh")
- changelog: one item, as above

## Done command, test, budget

Budget row "App logic": typecheck and one game run; no benchmark, no unit test (one timer base; the run shows it).

- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- **The game run**, master and the tree, same driver, `?debug=1`, Auto cores, 4 cores held: her NA save
  `artifacts/trainworld/scratch/orchestrator/na-1219/north-america-day-861.save` (copy it to the scratch folder), opened
  as a file over a new game as in `artifacts/trainworld/scratch/cityload/` (cmd-*.js, the 12-14 driver). After the load's
  final, with no edit, centre a zone `lodState().coarseOpen` lists and wait for its refine solve's done (`s.local` names it).
  Record seconds from that done to the next solve with `refresh` in the solve log, and whether one is sent.
  **Stop rule:** master sends the refresh within seconds of the refine (the 12-14 run: 0.3 s); the tree sends none before
  `REFRESH_IDLE_MS` after the refine's done, and does send one after it (clock running). Master's figure in the same run
  is the reference.

## Estimate

About 30 minutes: build 10 (T-7187's builder took 6.5 and 13 min for a change of similar size), the NA game run on
master and the tree 20 (load about 5 min each, plus the 2-minute wait). One landing. Builder: Sonnet, as filed (app
code only, the files and the stop rule are settled here).

VERDICT: simplest
