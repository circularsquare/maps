Size: about 15 min, one landing. Fits the 20-minute trivial lane.

# T-6429 plan: no directions box on desktop in the platform picture

Written 12-13 against master 693e99a9b. Read only, nothing run. Revisits T-6389 (c6544bdb0). Her 12-13: "thats all we
need for desktop. so yeah i think we can just remove the box for desktop. i think for phone tapping to open the box is
also fine."

## Simplest model and invariant
- **Invariant: the directions box opens only on touch input. On mouse input a track stroke takes the selection bar's
  gestures and nothing else** (right-click flips, Shift-click one-way/two-way, Shift-right-click automatic). A plain
  left click does nothing.
- **How "phone" is told apart: the `touchInput` signal** (app/src/map/touch.ts:10, set by the last pointer type, used by
  every touch/mouse split in the app). `DirectionToggle` already branches on it. No new device test.
- **The change is one argument.** In `DirectionToggle` (app/src/ui/TrackArrows.tsx) the mouse branch passes `toggle` as
  the plain-click action: `directionMouse(mouse, toggle)`. Drop `toggle` there, so the plain click falls back to the
  row's own `pick`. Platform-picture rows have no `pick` (`directionRow` in TrackPicture.tsx sets none), so the click
  does nothing. The touch branch (`{ onClick: toggle }`) is unchanged, so a tap still opens the box.
- Why nothing simpler: this is the smallest change. Rendering a separate desktop element in PlatformPicture.tsx would
  repeat the `touchInput` split that `DirectionToggle` already owns.
- The element stays a `<button class="pp-track">` on desktop, with today's tag: track name plus the gesture hints
  (`directionMouse`'s `data-tip`). The pointer cursor stays, because right-click and Shift-click do something.

## Changes
- **app/src/ui/TrackArrows.tsx `DirectionToggle`**: the mouse branch calls `directionMouse(mouse)` with no click
  action. Rewrite the doc comment if it mentions the click opening the box. `open` can now only be set on touch.
- **docs/ui-inspectors.md** (platform picture paragraph, about :962): "click or tap a stroke to open the directions
  box, right-click to flip, ..." becomes "tap a stroke on a phone to open the directions box; with a mouse, right-click
  to flip, Shift-click to switch between one-way and two-way, or Shift-right-click to restore automatic direction
  where available [T-6389, T-6429]". docs/ui-building.md (touch section) already says "tap", so it is unchanged.
- **Changelog**: item c592 (T-6389, unreleased) says "click a track". Reword it with `tools/changelog.py reword`:
  "Track directions can be changed from a station's platform picture: right-click a track to flip it, Shift-click to
  switch between one-way and two-way, or tap it on a phone." No new item, since the click-opens-box behaviour never shipped.

## Readers, from a search (owner: `DirectionToggle`, branching on `touchInput`)
| Thing | Readers |
|---|---|
| `DirectionToggle` | TrackArrows.tsx:79 (bar picture, touch only, no `mouse` row, unaffected); inspector/PlatformPicture.tsx:349 (the one with a `mouse` row) |
| `directionMouse` | TrackArrows.tsx:62 (bar arrows on desktop, click = `r.pick`, unaffected), :91 (this change) |
| `.pp-track` | style-inspector.css:414-418; checks/lib/reads.mjs:150-153 (reads `data-tip` and lines only, unaffected) |
| `.directions-toggle[aria-expanded]` | style-screens.css:365 (the bar's toggle class, not `.pp-track`, unaffected) |

## Deletes
- The `toggle` argument in `DirectionToggle`'s mouse branch. Nothing else.

## What the player will see
With a mouse, clicking a track in a station's platform picture no longer opens the directions box. Right-click
still flips it, Shift-click still switches one-way and two-way, and the hover still lists those. On a phone, tapping a
track opens the box as before. No string changes.

## Not asked for
- Idea: with a mouse, a plain click on a stroke could pick that track in the selection bar, as the bar's own arrows do
  (`pick`). Want that, or should a plain click stay doing nothing?

## Edit time and derived state
- Edit time: nothing. No new scan or cache.
- Derived state: none.

## Production files
- trainworld/app/src/ui/TrackArrows.tsx#DirectionToggle
- trainworld/docs/ui-inspectors.md
- trainworld/changelog/next.json (via `changelog.py reword c592`)

## Done command and check
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- One game run (budget "App logic"): `node trainworld/checks/play.mjs` on NYC, a built double-track station with its
  panel open. At desktop size, click a `.pp-track` stroke: no `.directions-pop` appears, and a right-click changes its
  tag (as T-6389's NYC check did, notes/T-6389.md). At 390 x 844 with touch, tap the stroke: `.directions-pop`
  appears. One screenshot of the phone box to artifacts/trainworld/scratch/t6429/.
- No unit test. The rule is one argument, and the check above covers both sides.

## Estimate and builder
T-6389 took one 5.4 min Astra run (+68/-45). This is a one-argument change plus a doc line and a changelog reword:
**about 15 min** with the check. Builder: Gemini Neon (track-rework line). It is also small enough for the 20-minute
trivial lane.

VERDICT: simplest
