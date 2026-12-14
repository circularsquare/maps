# T-6316 plan: side platforms on a quad's two outer tracks only

## Settled with Anita (12-14, wins over the text below)
- **The button is in**, with the hover "Side platforms on outer tracks".
- **It always shows**, like the side, island and single platform buttons: "i dont think it should show only once you have tack or 3 or more, the buttons shown shoudl not depend on what you're hovering over". So no `wideTrack` condition on it.
- **From the check** (notes/T-6316-check.md): add app/src/i18n/context.json for the new key, and `outer` to `STATION_TEMPLATES` in checks/lib/actions.mjs. Its
  second gap (a hidden button) is gone, since the button always shows.
- **The count beside the buttons** says "4 platforms" today. With this button on four tracks there are two, so it must count tracks there. Reuse a string the game already has for
  "4 tracks" if there is one; otherwise list the new one for review.
- **On one or two tracks** every track is an outer one, so it places exactly what Side places, ghost and price included. One test each.

Written 2026-12-14 against master 1af61c2ef. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Read from the
code only: nothing was built or run. One landing, about 45 minutes, Gemini Neon. **The button waits for Anita's yes; without it there is nothing to build.**

## What is stored today
- **No model change is needed.** A station stores one record per platform: its piece, its track and its side (`PlatformAt::On` in `StationData::at`). Nothing
  requires the tracks to be neighbours. The map already draws a box for each group of neighbouring tracks (T-5063), so bare middle tracks show.
- **The template is not stored.** Side, Island and Single are only how the click picks tracks and sides (`pick_plan` in wasm/across.rs, `template_faces` in wasm/stations.rs).
- **Side on 4 tracks** gives four platforms: the two outer ones facing out, and an island between the middle two, which pushes the tracks apart.
- **A player can already make this station, in two clicks:** Single platform on one outer track, then Single platform on the other at the same spot. The second
  joins the first (E15), and both face out, so no track moves (T-5254). Max Xiong evidently didn't find it.
- **Copy layout loses it.** `layout_of` (wasm/layout.rs) reads "Side, 2 tracks", so the copy lands on two neighbouring tracks.

So the task's goal is reachable today. What is missing is one click and a correct copy, and the copy needs a template to name.

## Model and invariant
**One more template, Outer: it covers the same tracks side by side as Side with the same count, and puts a platform on the first and last of them only, each facing out.**
After the click it is an ordinary station: each platform is stored by its own track, and nothing reads the template again.

**Why nothing simpler.** Doing nothing leaves the two clicks and the wrong copy. Changing what Side does on 4 tracks would break the layout most players want. A "skip the
middle" switch beside the count would be a second setting that means nothing for Island and Single.

## Changes (if she says yes)
1. **wasm/stations.rs**: `TEMPLATE_OUTER` (3). `template_faces` answers, for each covered track, a side or no platform. Only Outer ever answers no platform.
2. **wasm/across.rs `pick_plan`**: a covered track with no platform is left out of the pieces' lists. The covered count is at least 3 for Outer, or as many tracks as there are:
   on a double it gives what Side gives, on a single what Side gives. Nothing is refused. A piece that gets no platform is not in the plan, so it gets no empty station.
3. **wasm/wedge.rs `facing_island_partner`**: Outer counts as Side there, so facing another station across a gap still joins into an island.
4. **wasm/layout.rs `layout_of`**: two platforms with bare tracks between them, both facing out, read as Outer with the count of tracks from one to the other. Anything else reads as today.
5. **The page:** `StationTemplate` and `TEMPLATE_CODE` (app/src/game/ui.ts, and its list of saved values), the list in app/src/game/stationLayout.ts, the pick's type in
   app/src/workers/protocolEdits.ts and app/src/map/tools.ts, the button in `StationTemplates` (app/src/ui/ToolBar.tsx), one icon (app/src/map/icons.tsx).
   - The button shows only when the game has a piece of 3 or more tracks, like the count beside it (`wideTrack`).
   - With Outer picked the count goes no lower than 3, and picking Outer at 2 sets it to 4.
6. **Docs.** track-rules.md R14: "A station sits on one or more of the tracks side by side, such as the outer two of a quad." track-and-service.md "Station templates" and
   "Copy layout". docs/ui-building.md, the station bar.

A station clicked on a joint drops any template today. That is T-6485, and it should carry this one too. Not handled here.

## Deletes
None. R14's word "adjacent" goes, which the code hasn't required since T-5063.

## Readers (from a search)
```
template_faces     wasm/stations.rs:1966 (owner)  wasm/across.rs:264  (re-exported wasm/draw.rs:11)
TEMPLATE_*         wasm/stations.rs:1946 (owner)  610 612 1160 1169 1172  wasm/across.rs:213 235 239 248 252 295  wasm/wedge.rs:444 539
                   wasm/layout.rs:46 49 67 70  wasm/snapshot.rs:786
layout_of          wasm/layout.rs:16 (owner) 80  -> app/src/workers/clockQueries.ts:37 -> app/src/game/stationLayout.ts
stationTemplate    app/src/game/ui.ts:457-465 753  app/src/game/stationLayout.ts:8 18  app/src/map/stationTool.ts:690  app/src/map/tools.ts:207 467 472
                   app/src/ui/ToolBar.tsx:314-326
```
Owner of which tracks get a platform: `pick_plan`. The ghost, its price and the placed station all come from it, so the ghost needs no change.
`one_for_node` (wasm/stations.rs:1165) treats Outer as Side.

## Tests
- **First, on unchanged code (wasm/template_tests.rs, `route(a, 4)`):** Single on slot 0, then Single on slot 3 at the same spot, gives one station on slots 0 and 3 with no
  moved track. If it doesn't, stop and report: the claim above that the model already holds this is then wrong.
- **Outer on 4 tracks** gives the same record as those two clicks. On 3, 5 and 6 tracks: first and last of the covered tracks. On 1 and 2 tracks: what Side gives.
- **Across two doubles** (as `t3982_layout_across_pieces`): one station, one platform on each piece, on the far tracks.
- **Lines:** on `four_track()` (wasm/tests/scenes.rs), an Outer station at a middle stop: a line on the outer tracks stops, and the Express on the inner ones passes.
- **Built:** placed over built track, the quote equals the charge for two platform tracks, and no track moves.
- **Copy layout** (wasm/layout_tests.rs): Outer reads back as Outer with its count, and Side, Island and Single read as before.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change feature`, then after
  `agent_cargo.py wasm` one screenshot of the bar and one of an Outer station on a quad.

## What the player will see
A fourth button in the station bar, once the game has track of 3 or more. On four tracks it places a platform beside each outer track and leaves the middle two bare, so trains
on them run through. It costs what a two-track station costs and moves no track. Copy layout copies such a station correctly.

New text, for her review: the button's hover, **"Side platforms on outer tracks"**.
Changelog (track): "Stations can have side platforms on only the outer tracks of wide track". "Thanks" to Max Xiong if the changelog names players.

## Not asked for
- **The button itself.** Her yes was to the station, and it can already be made in two clicks. **Should the station bar get a fourth button for it?** I'd add it: nobody will find the two clicks.
- Should Outer also be a way to change a placed station, in the station panel? Not needed: removing the middle platforms there already works.

## Edit time and derived state
- **Edit time ok:** the same one pick per hover and click. No scan, no cache skipped.
- **Derived state: none.** The layout is read back from the stored platforms when Copy layout is pressed.

## Overlap
- **T-6472** edits `pick_pushes` in wasm/across.rs, and this edits `pick_plan` there: no shared function, but start after it lands.
- **T-6362** edits `station_ops_with` in wasm/stations.rs, not `template_faces`. **T-6485** will rework how `pick_plan`'s answer is used at joints: whichever is second rebases.
- **T-6478, T-6476, T-6474:** nothing shared but docs/track-rules.md (other rows).

## Production files
Plus wasm/template_tests.rs, wasm/layout_tests.rs.
```
trainworld/sim/src/track/wasm/stations.rs#TEMPLATE_OUTER#template_faces
trainworld/sim/src/track/wasm/draw.rs#TEMPLATE_OUTER
trainworld/sim/src/track/wasm/across.rs#pick_plan
trainworld/sim/src/track/wasm/wedge.rs#facing_island_partner
trainworld/sim/src/track/wasm/layout.rs#layout_of
trainworld/app/src/game/ui.ts#StationTemplate#stationTemplate#TEMPLATE_CODE
trainworld/app/src/game/stationLayout.ts#TEMPLATES
trainworld/app/src/workers/protocolEdits.ts
trainworld/app/src/map/tools.ts#pickAt
trainworld/app/src/map/icons.tsx
trainworld/app/src/ui/ToolBar.tsx#StationTemplates
trainworld/app/src/i18n/messages/en.json
trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/docs/ui-building.md, trainworld/changelog/next.json
```

## Estimate
About 45 minutes: the two-click test 5, sim 10, page 10, tests and gates 20. About 60 lines plus tests. A guess from its size: the last template change (T-4774, a count for Side and Island) is older than the landing log.

VERDICT: simplest
