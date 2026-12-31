# T-8569: phone sliders, tick boxes, tutorial card, small taps

Budget: ui

From `notes/T-8526.md`, faults 1, 2, 3, 14 and part of 6 (16 follows from 2). Pictures of today: `artifacts/trainworld/review/phone-0.6/`.
About 60 to 80 minutes, mostly CSS. One landing.

## What the player will see

On a phone:
- Every slider in Settings has a bar wide enough to drag, with its whole number beside it. Where label, bar and number don't fit on one
  line, the bar goes under the label.
- Sliders and tick boxes are as big as on a computer (about 14 px), and a slider reacts to a finger within 24 px of height.
- The figures of the track or station being placed, and the reason a place is refused, lie over the tutorial card.
- The cross that removes a stop and the plus and minus of a stepper take a tap a bit beside them. They look the same.
- Small destination dots are easier to hit.

On a computer with a normal screen nothing changes. On a sharp screen (pixel ratio 2) sliders and tick boxes get as big as on a normal one.

## The rule underneath

A control's size is in CSS px, rounded to whole device pixels; `--px` (one device pixel) is for line widths and small gaps only. Today
sliders and tick boxes multiply `--px`, so they shrink as the screen gets sharper.

## Changes

1. **Sizes** (`style.css`, the range input's track and thumb, the shared tick box and its tick, `.lines-box .vis-check`, `.slider.diagram-width`):
   one custom property for the control size and one for the slider's bar, set once with `round(nearest, <n>px, var(--px))`, where n is what the
   rule gives today at ratio 1. Read by all of them. Look for every other size over about 6 that multiplies `--px` in the three style files:
   list them in the report, and change those that are a control to press.
2. **Slider touch height**: 24 px on a coarse pointer, by the input's own height, without moving the rows on a computer.
3. **Settings on a narrow window** (`style-screens.css`, the block where `--pane-w` is 40%): the slider row wraps, the input takes the whole second line
   (`flex: 1 1 100%`), the number stays beside the label. No minimum width of 0 there.
4. **Tutorial card**: on the narrow layout the build tag lies above the card (z-index only; `pointer-events: none` is there already). Nothing is folded or moved.
5. **Taps**: on a coarse pointer the stop cross and the stepper's buttons get a wider hit area through a pseudo-element, at most to the middle of the gap to
   the next control, so two never overlap.
6. **Dots** (`map/demandHover.ts`, `MIN_PICK_PX`): a tap made with a finger uses a wider least width (16 px), a mouse keeps 8. The kind of pointer comes from
   the event or the place that already knows it; no second guess of "is this a phone".

## Not in it

The three phone wordings (faults 4 and 5) wait for Anita's words and go in by themselves. Faults 7 to 13, 15 and 17 stay as they are.

## After the check (overrides the text above)

From `T-8569-check.md`, all five taken over:
- **Each control keeps its own size** (`.vis-check` 12, tick box 14, slider and thumb 15, slider bar 3): each number goes through
  `round(nearest, Npx, var(--px))`, no shared property for all. The thumb's `margin-top` is (bar - thumb) / 2. The ring inside
  `.lines-box .vis-check` and the padding of `.lines-box.vis-on .sort-head` follow, or the header stops lining up.
- **Dots**: `demandHover.ts` reads `touchInput.peek()` (map/touch.ts) where the least width is used; that covers every way a tap comes in. `main.ts` is not touched.
- **Where things are**: the stepper's buttons and the stop cross are in `style-inspector.css`; the build tag's order goes into `style-screens.css` beside `.guide`.
  `widgets.tsx` and `style-main.css` need nothing.
- **Settings**: the order in the page is label, bar, number, so the bar needs `order: 1` to go under both; the label's least width (9.2em on `.slider.wide`)
  is let go there. It goes in the `@container pane (max-width: 200px)` block, so rows are on one line again when the player widens the pane. Look at the
  Cores row with its Auto button.
- Margins and paddings stay logical (start, end), for `rtlCss.test.ts`.

## Production files

- trainworld/app/src/ui/style.css
- trainworld/app/src/ui/style-inspector.css
- trainworld/app/src/ui/style-screens.css
- trainworld/app/src/map/demandHover.ts

## Done when

- Typecheck and gates pass.
- Screenshots at 390 x 844, ratio 3, touch: the Settings tab, the Modes window, the Lines list with ticks, the tutorial card with a station being placed, an open line's
  stops. The same Settings tab on a computer at ratio 1 is equal to master's, and at ratio 2 the controls are as big as at ratio 1.
- On that phone page: each slider's box in Settings is at least 100 px wide and 24 px tall (read from the page), dragging Size changes its number, a tap 6 px beside a
  2 px destination dot opens it, and a tap between two stop crosses removes the nearer one or nothing, never the other.
- Dark theme and a right-to-left language looked at once each.

No new test. No goal in GOALS.md is touched. No player text.
