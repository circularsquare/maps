# T-6807 plan (rewrite 6): a stroke's key does not change because its line is drawn faded

**Mid-build call, 12-17 (orchestrator 11, from Neon's review artifacts/trainworld/gemini/t6807r6-review.md):** a
stroke faded because its line is waiting on owed service (every row of the line faded) keeps its stretch key; a stroke
faded while other strokes of the same line run (a detour off the spine) keeps key -1 as today, so the Traffic table never
numbers a faded stroke's ribbon as live. One condition in planOf, decided per line.

Earlier rewrites, and what disproved them:
- Rewrite 3 assumed the sim's changed set was too wide. Step 1 measured Dirty at 7 edges, 13 nodes, 0 lines.
- Rewrite 4 assumed new `EdgeRails` objects for unchanged pieces drove `buffers`. Built in tree t6807, it saved ~18 ms of 486.
- Rewrite 5 assumed `lows` (lineBands) widened `ribbon.changed` to all of line 1's edges through a changed pair rule.
  Probe 2 (tree t6807, notes/T-6807-probe2.md, `--runs 3`, samples 1-3 alike) found the widening in the strokes
  themselves: of line 1's ~29 edges outside `record`'s 12, 28-29 differ only in `SlotStroke.key` (never window, tracks or
  way). ribbonSlots' dirty is 38-42, near 101-105, 14 lines redone (7 `prof` differs, 7 only ribbon ids). Middle drop:
  dirty 1, 2 lines, none moved. It is not a first-edit effect.

Read-only plan against master. Serves Performance 2 (T-6807's tag). Makes no goal less true.

## Why line 1's keys churn (from code)

`networkLines.ts#buildLines` `planOf` gives each stroke `key` = its stretch's first stop (node, and how many times that
node came earlier in `l.stops`), but **-1 when the stroke's row is `LINE_FADED`**. The sim marks a row faded when its
d-entry is not in `svc_geom(l)`'s live segments (`polylines.rs#line_polylines_in`), and `svc_geom` returns no service at
all while edits are owed and the line's old service crosses a piece that is no longer live (`service.rs#svc_geom`,
`owes() && stale()`). A stop edit draws while owed: the edit's own map patch (`clock.worker.ts`, `lineStops` ops skip
`settleOwedNow`) and the follow-up's `state(false)` (`clockFollowUp.ts#followSteps`). Then the settled state is drawn again.

- End drop: the automatic turnback crossover (`finalizeLineCrossovers`) splits line 1's pieces at the new terminus, so
  line 1's old service is stale. Every row of line 1 comes out faded and every key goes to -1: dirty becomes every edge
  of line 1 (12 + ~29, the measured ~40). When the services settle, the keys come back and the same width repeats. The one
  "count" edge fits too: `terminal_alt_ends` reads `drawn_geom`, so the alt rows vanish while owed.
- Middle drop: no crossover, nothing stale, no fade. Dirty 1, which shows the key's derivation from the stop list stays
  stable when stops are renumbered.

**What the 7 "visibly moved" lines are.** They move only because of the key churn. A ribbon's id (`ribOf`) is built
from its members' keys, and a line's chain cuts a new piece wherever a ribbon id changes (a stretch-only step, with no
shift, at each of line 1's stops). With line 1's keys all -1, those cuts go away for the lines sharing its ribbons, so
their knot lists and recipes (`prof`) come out different while every shift stays the same. The other 7 get new ribbon ids
only. After the fix, none of the 14 is redone except where `record` changed. That matches live 0.4.7.4, which redraws 1
line. endLineAt's 1 `prof` line at the terminus is real and stays.

## Simplest model and invariant

**Invariant: a stroke's key names the stop-to-stop stretch it lies on, and nothing else. Whether trains run it yet
never enters the key. Fade lives only in `stretch` (-1: no riders in Traffic) and the drawing flags.**

One owner: `planOf`'s `stroke` builds the key from the stretch index in every case; the fade test only sets `stretch`.

The design note's alternative (the sim sends each row's first stop node, and `planOf` stops deriving keys from
`l.stops`) adds a column to every line row in the sim, the protocol and `DrawnLineRow` for no gain. The middle drop
proves the derivation is already stable, and the measured fault is the fade branch alone. `stroke_lead` (the sim picks a
stroke's columns from a running row first) also reads fade, but probe 2 saw no direction or window change, so it stays.
If Step 1 shows keys still churning, it is the next suspect.

Track rules: 0 rows added, 0 removed (a drawing memo).

The tree's rails-identity change fits the same invariant one stage earlier: a piece's `EdgeRails` keeps its identity
while its value is unchanged (`railPolylines.ts#sameRails`, `clockMain.ts#putRails`). It is already built and reviewed and
saves ~18 ms. It stays in this landing.

## Build (one Sonnet builder in tree t6807, Edit speed row)

**Step 1, change and confirm (about 25 min).**
- `map/networkLines.ts#buildLines` (`planOf`): the stroke's key comes from the clamped stretch index whether or not the
  row is faded. A faded row still passes `stretch` -1. The `-2` for a line with no stops stays.
- `map/ribbonSlots.ts#tableOf` (`numOf`): a key's stretch number is taken only from strokes with `stretch` >= 0, so a
  key held only by faded strokes still reads -1 and the Traffic table keeps today's numbers.
- Scratch counters (removed before landing): per `ribbonSlots` call, `dirty.size`, `near.size`, lines redone; per
  `planOf` call, line 1's strokes with `stretch` -1.
- One `bench_hold.ps1 -Cores 4` session: `edit_bench --save nyc --only order --steps --runs 3 --no-ledger`, the tree,
  then master (the main tree's own Vite), back to back.
- Stop rule (tightened by the plan check, notes/T-6807-check.md): the tree's end drop `n.lines.slots` (median of 3) must be
  at most half of master's in the same session (about 331 -> 54 ms is expected), and the tree's end-drop dirty must be
  under 20 (probe 2's master baseline: 38-42, middle drop 1). If not, stop and report: the counters say whether line 1
  was faded while owed (then something else churns the key: `stroke_lead` or stale turn-row stretches next) or never
  faded (the mechanism above is wrong).

**Step 2, finish (about 10 min).** Remove the counters. Update the `SlotStroke` comment in ribbonSlots.ts to the new
invariant (the "-1 where `stretch` is" clause goes). Update `planOf`'s comment to match. Keep the tree's rails change.
Typecheck, the game run, gates.

Not changed, on purpose: the sim (`svc_geom`, `stroke_lead`, row columns); `lineBands` (`lows`, `holds`: rewrite 5's
target, not measured as the widening); `ribbonSlots`' walk; the speeds loop (T-6837).

## Readers, from a search (master)

| Thing | Owner | Readers, and what this plan does |
|---|---|---|
| `SlotStroke.key` | networkLines.ts:1074 `planOf` `stroke` | ribbonSlots.ts:89 `shapeOf`, :92 `sameStrokes`, :213 `numOf`, :294 `covers`, :411 `valAt` (`ribOf`). All read it as stretch identity; fade no longer reaches them |
| `SlotStroke.stretch` | networkLines.ts:1074, :1091 (-1 when faded), :1103 | ribbonSlots.ts:93 `sameStrokes(nums)`, :213 `numOf` (now skips -1); networkLines.ts:1132, :1133, :1196 `addAlong` -> `Strokes.stretch` -> trafficBands.ts:95, :105, bandConstants.ts:517-518. Unchanged |
| `LINE_FADED` on rows | polylines.rs:481-483 (spine), :503 (turn), :587 (terminal), :609 (alt) | networkLines.ts:1091 `planOf` (now `stretch` only); :1129 `strokeFlags` (drawing). polylines.rs:422 `stroke_lead`. Unchanged |
| `railMerc` (tree change) | clockMain.ts:74 (tree) | tree :434, :436-438 `putRails`, :446, :467; downstream identity readers networkEdges.ts:426, :440, :593; lineBands.ts:868-869 `record` (master, as rewrite 5 listed) |

## Deletes

- The fade branch in `planOf`'s stroke key (a faded stroke's key of -1).
- The "-1 where `stretch` is" clause in the `SlotStroke` comment.
- The tree's `railMerc.clear()` in `forget(all)` and `railLists`' whole branch (already done in the tree).
- Step 1's scratch counters.

## What the player will see

Removing a line's end stop shows up faster on big saves. On NYC the ~300 ms spent laying out every line along the
edited line again goes. Any edit that lays a crossover while services are being worked out gets the same. Nothing drawn
changes: the `?patch=check` compares stay clean.

## Not asked for

- Reading the code, while an end-stop drop's services are still being worked out, the edited line (and any line through
  the new crossover) is drawn as if no train runs it yet: faded, for the moment before the services settle. Step 1's
  counter will say whether that really happens. If it does, should a line keep its running look until its new service is
  ready? (A small sim change in `svc_geom`'s owed rule; not in this build.)

## Edit time and derived state

Removes work. No scan in a loop over stops, pairs or lines, no cache skipped, no whole-save work per edit. Derived
state: none new. The key becomes a pure function of the stop list and the stretch index.

## Production files

- `trainworld/app/src/map/networkLines.ts#buildLines`
- `trainworld/app/src/map/ribbonSlots.ts#tableOf#SlotStroke`
- `trainworld/app/src/workers/railPolylines.ts#sameRails` (tree, built)
- `trainworld/app/src/workers/clockMain.ts#putRails#railLists#forget` (tree, built)
- No sim, no docs change. Changelog: "Removing a line's end stop shows up faster", area lines.

## Done command, tests, stop rules

- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts`
  (existing sections must pass, the Traffic table ones most of all); `node trainworld/checks/gates.mjs --change fix`.
- No new unit test. A wrong key shows in `?patch=check`'s whole-pass compare (T-6077 check), which the game run covers.
- One game run, NYC, `?patch=check`: drop line 1's end stop from the group panel, then undo. No `T-6077 check` or
  `T-2238 check` errors (the T-4149 line-5 error is master's, filed separately). Look at the Traffic view once after.
- Bench: Step 1's session is the Edit speed row's one run. Its stop rule compares with master in the same session. The
  task's Goal (within 20% of live) closes only if met. Otherwise the report restates what is left as the Goal: bands'
  crossover geometry (`b.steady` ~54 DEV ms), speeds (T-6837, ~49), and the shared middle-drop gap (246 vs 143 built).

## Estimate and builder

Expected saving: `n.lines.slots` 331 to about endLineAt's 54, `n.lines.loop` 101 to about 10-12, `n.lines.samples` 23
to about 4 (DEV ms). That is about 385 of 599 DEV `buffers`, roughly 300 of 709 ms built (dist): about 40% off the end
drop's wait. The rails change adds ~18 ms (2.5%). That leaves about 390 ms against live's 177, so the Goal likely stays
open.

About 35 min of one agent: 25 for Step 1 (two lines of code, then the bench session under the core hold; T-6804 and
T-6816 took 8 min each for code of this size) and 10 for Step 2. Builder: Sonnet tw-builder (drawing code, no track rule,
a pattern to follow, success read off the bench).

VERDICT: simplest (the key is the stretch's identity alone; one branch deleted, no new state, no sim change).
