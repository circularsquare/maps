# T-8441 plan: pinching on a phone zooms the map, never the panels

**Call made mid-build, 12-30 11:42 (orchestrator, to t8441):** Right to stop, and right about the schematic: my draft was wrong. Without the page zoom a phone could no longer enlarge it, so it gets a pinch of its own in this task. Take the two-pointer handling out of map/regionMap.ts into one small shared helper that both drawings use (centre and factor of a two-finger move; each keeps its own zoom function, the schematic's being the one its wheel uses, with the same limits); no second copy. If the timetable chart has a zoom by wheel or buttons and no pinch, give it the same helper only if that is a few lines; otherwise its buttons are enough: say which. Files now: app/src/ui/style-main.css, app/src/map/regionMap.ts, app/src/diagram/view.ts, the new helper beside them, the listener for Safari, docs/ui-panels.md. Then the plan's proof: page scale stays 1 on a panel, the top bar and a dialog; map, schematic and region goals zoom by pinch; one-finger dragging and scrolling as before. Changelog item as in the plan, plus nothing else. Picture: artifacts/trainworld/review/t8441-schematic-pinch.png (scratch if you can't write there).

A player (Discord, passed on by Anita 12-30): "the mobile web app zooms the ui on pinch which is easy to accidentally trigger, maybe zoom should be limited to map zoom and not accidentally zooming the ui on mobile".

**Rule.** The page itself never zooms by touch. What takes a pinch is the map and the drawings that have their own zoom (schematic, timetable chart).

**Steps**
1. One rule at the root (html): `touch-action: pan-x pan-y`. It holds for everything inside; elements with their own touch-action stay as they are, since the browser takes the narrower of the two. .tt-scroll and .tt-chart in style.css may no longer need their own: another task holds that file, so name them in the report.
2. Safari on iPhone and iPad: check in the current WebKit docs whether touch-action on the root is enough or the page still zooms by its own gesture events. Only if it does: one gesturestart listener on the document that prevents it, for the page only.
3. The viewport line stays without user-scalable=no: Safari ignores it, and browser zoom on a computer (Ctrl + plus) must keep working.
4. Pages outside the game (privacy, terms) keep their zoom.

**Proof.** One run in a touch emulated browser at a phone's size: a two finger pinch on a panel, the top bar and a dialog leaves visualViewport.scale at 1; on the map it changes the map's zoom; a panel, a dialog and the timetable chart still scroll with one finger; the schematic still zooms by pinch. One picture. What only a real iPhone can show: say so in one line for Anita.

Strings none. Changelog: one item, "pinching on a phone no longer zooms the panels". Docs: one sentence in docs/ui-panels.md where touch is described.

Budget: logic

## Production files

- `trainworld/app/src/ui/style-main.css#html`
- `trainworld/docs/ui-panels.md`
