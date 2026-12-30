# T-8441 plan: pinching on a phone zooms the map, never the panels

A player (Discord, passed on by Anita 12-30): "the mobile web app zooms the ui on pinch which is easy to accidentally trigger, maybe zoom should be limited to map zoom and not accidentally zooming the ui on mobile".

**Rule.** The page itself never zooms by touch. What takes a pinch is the map and the drawings that have their own zoom (schematic, timetable chart).

**Steps**
1. One rule at the root (html): `touch-action: pan-x pan-y`. It holds for everything inside; elements with their own touch-action stay as they are, since the browser takes the narrower of the two. Then see which of the single rules are no longer needed (.tt-scroll, .tt-chart) and take them out.
2. Safari on iPhone and iPad: check in the current WebKit docs whether touch-action on the root is enough or the page still zooms by its own gesture events. Only if it does: one gesturestart listener on the document that prevents it, for the page only.
3. The viewport line stays without user-scalable=no: Safari ignores it, and browser zoom on a computer (Ctrl + plus) must keep working.
4. Pages outside the game (privacy, terms) keep their zoom.

**Proof.** One run in a touch emulated browser at a phone's size: a two finger pinch on a panel, the top bar and a dialog leaves visualViewport.scale at 1; on the map it changes the map's zoom; a panel, a dialog and the timetable chart still scroll with one finger; the schematic still zooms by pinch. One picture. What only a real iPhone can show: say so in one line for Anita.

Strings none. Changelog: one item, "pinching on a phone no longer zooms the panels". Docs: one sentence in docs/ui-panels.md where touch is described.

Budget: logic

## Production files

- `trainworld/app/src/ui/style-main.css`
- `trainworld/app/src/ui/style.css`
- `trainworld/docs/ui-panels.md`
