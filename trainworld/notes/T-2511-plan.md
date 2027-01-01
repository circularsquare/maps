# T-2511 plan: the sea runs on past the edge of the schematic

Written 2027-01-01 against master 6b00a16f1. One landing, about 60-75 min. Stands alone: T-3453 is closed without a build (notes/T-3453-plan.md), and a finer grid would have kept the same edge, so there is no order between them.

**Differs from the rule in notes/T-2511.md:** that note wanted the sea to run on between regions too. Here it runs on only when the drawing is one region. With several, nothing changes.

**Low worth, so hold it until Anita takes up rivers again.** LINES.md has schematic-rivers as "Paused by her", water is experimental and off by default, and the cut shows only zoomed out. Of the four saves looked at, two are one region (real New York, player-big) and two are several (player-typical 2, North America day 883 3), so those two would look as they do now.

## Simplest model and invariant
**Water that meets the drawn grid's edge along a long stretch has no edge there: its outline leaves the grid at right angles, far past anything the view can show. Where several regions are drawn, each region's sea is clamped back to its own grid.**

- The outline of the sea already runs along the grid's edge wherever water touches it. That stretch is moved outward, before the outline is fitted, so the coast itself stays one continuous line.
- "Far" is 10 times the grid's longer side. Zooming out stops where the drawing is half the view, and the view's middle stays on the drawing, so a normal window never reaches it.
- "Long" is an eighth of the grid's longer side. With a twentieth, Tokyo Bay ran east as a channel in the trial; with about an eighth it stayed as it is now. Shorter stretches keep today's cut.
- **Why clamp for several regions:** land isn't drawn, only the background, so one region's far sea would cover another region's land.

Why nothing simpler:
- A larger grid only moves the cut, and costs time on every map.
- Painting strips of sea outside the grid leaves hairlines and a step in the coast, because the fitted coast moves off the grid's own corners. A trial with separate pieces showed the hairlines.

Track-rule rows: 0 added, 0 removed.

## Trial
A patched copy in memory, not in the repo: `artifacts/trainworld/scratch/schemplan/sea.mjs`. The step that makes the map took no longer (real New York 2.6 s before, 2.1 s after; player-big 8.2 and 6.3 s; single runs, so read them only as "no slower").

Not tried: routed rivers together with the far sea, several regions together, and anything in the game.

Pictures, before on the left and after on the right:
- `C:\Users\anita\projects\maps\artifacts\trainworld\scratch\schemplan\sea-nyc.png` (the clear win)
- `C:\Users\anita\projects\maps\artifacts\trainworld\scratch\schemplan\s2-all.png` (Tokyo, player-big, North America, each region drawn by itself; the hairlines there are the trial's extra pieces, which this plan leaves out)

## Places that change
1. **`sheetLines.ts`**
   - New function `runOn`: takes one traced ring with its points and tolerances, and moves each long stretch on the grid's edge outward. A stretch that turns a grid corner goes out diagonally there. The points where the coast meets the edge are pinned. A ring that lies wholly on the edge (all water) also works.
   - `sheetMap` calls it in the ring loop before `fitOcti`, and puts the grid's box on the water it returns.
   - The two numbers go in `SheetLinesOptions` and `SHEET_LINES`.
2. **`water.ts`**, `DiagramWater`: new field `grid`, the drawn grid's box in layout units.
3. **`regions.ts`**
   - `placeParts` boxes the sea clamped to `grid`, so regions are placed as now.
   - `mergeParts` clamps each part's sea and `seaRings` to `grid` when there is more than one part. With one part it leaves them.
   - One clamp helper for both. A merged drawing carries no `grid`.
4. **`docs/ui-diagram.md`**, "Past the carried map's edge": add the rule in two sentences. In the same edit, fix the T-3453 clause in "Regions" (text in notes/T-3453-plan.md).

Stop rules:
- If player-typical (2 regions) looks different from master beyond the corners of the cut, stop and report.
- If `bandFillets` is slower than on master for New York with rivers drawn, stop and report. It files each outline edge by the squares it crosses; the far edges run straight along an axis, so it should not be.

## Readers
From a search of `app/src` for `.sea`, `seaRings`, `bandFillets(` and `waterGrid(`. Owner of the sea's outline: `sheetMap`.

| Reader | Effect |
|---|---|
| diagram/regions.ts:198 `placeParts` | changes, clamps |
| diagram/regions.ts:247, 289, 291, 323 `mergeParts` | changes, clamps |
| diagram/draw.ts:740 `paint` | none: fills what it is given; also used for the saved picture and SVG, which are cut at the picture's edge |
| diagram/sheetLines.ts:847 `bandFillets` | reads the far outline; see the stop rule |
| diagram/ferryWater.ts:43 `waterGrid` | none in code: cut to its own box. A ferry past the grid can now find sea there |
| workers/diagram.worker.ts:94, 132, 182 | none: passes the water on whole |
| diagram/view.ts:1035 | none: stores it and composes again |

The fit and zoom limits read `d.box`, which doesn't include water.

## Deletes
Nothing is replaced. The plain sea box in `placeParts` goes, in favour of the clamped one.

## What the player will see
With water turned on and one region drawn, zooming out shows the sea carrying on to the edge of the window. Today it stops in a straight line some way past the stations. A coast that reaches the grid's edge goes on from there as a straight line, which on a continent can look odd: in the North America trial, Hudson Bay fills the whole top right and South America becomes a straight-sided column. With several regions, or water off, nothing changes.

No in-game strings. Changelog, area schematic, fix: "the sea on the schematic no longer stops in a straight line when your network is one region"

## Not asked for
None.

## Left out
- **Jamaica Bay missing and the Boso side of Tokyo Bay:** these come from how sea is recognised on the ground (`groundSea`), a different fault. Keep them as what is left of T-2511.
- **T-8299 (water time):** separate. This adds work only along the outlines.

## Edit time
edit time ok: nothing runs during an edit. The added work is one pass over the outlines when the schematic is laid out.

## Derived state
derived state: none kept. `grid` is made with the sea and sent with it.

## Goals
No goal in GOALS.md names the schematic's water. No refusal or undo is added.

## Production files
- `trainworld/app/src/diagram/sheetLines.ts#sheetMap#SheetLinesOptions#SHEET_LINES#runOn` (`runOn` new)
- `trainworld/app/src/diagram/water.ts#DiagramWater`
- `trainworld/app/src/diagram/regions.ts#placeParts#mergeParts#cmdsBox`
- `trainworld/docs/ui-diagram.md`

## Done and tests
- Budget row: app logic. Typecheck `npm run check --prefix trainworld/app`, after `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`.
- One game run with `trainworld/checks/play.mjs`, water on (`anitabuilder-diagram-water` = 1 in local storage), zoomed fully out, one screenshot each:
  - `artifacts/trainworld/perfbench/saves/T-007-real-nyc-converted.save`: the Atlantic and the Sound reach the window's edge, rivers and their corners look as on master.
  - `artifacts/trainworld/perfbench/saves/player-typical.save`: same as master.
- Both are existing saves, so there is no fixture to build. The New York run waited about 3 minutes for trips last time.
- No new test: nothing here has broken before, and the screenshots show it.
- Result on master for these screenshots: the straight cut, as in the left half of `sea-nyc.png`.

## Estimate
60-75 min. Recent schematic fixes of 44-99 added lines took 60-145 min from launch to landing (T-6944 60, T-8421 65, T-8253 72, T-8433 145). Builder: Claude Sonnet or Gemini Neon; the shape of the change is settled here.

visible: one region with water on, zoomed out
gaps: rivers with the far sea, and the several-region clamp, have not been run

VERDICT: simplest
