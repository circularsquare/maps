# T-8775 plan: the lost graphics box above open windows, and the window's name in the loss line

**Call made mid-build, 01-01 22:49 (orchestrator, to lostbox):** Opus reviewed your work: the model is right, two regressions to fix (artifacts/trainworld/review/lostbox-T-8775-final-20270101224742694570-opus.md, read both findings whole). 1: keep z-index 101 on .loading-screen for browsers without showModal, and give the feedback form a place above it there (this changes the plan's line, approved; write it in the plan). 2: the page note 'sent! thank you for feedback' must show above the box: put it in the top layer with the existing showTag helper (tip.ts), its popover margin, border and inset reset, and let it read failureScreenUp instead of startup being failed, which also covers graphics lost mid-game. Then typecheck, gates, one screenshot of the note above the box in a game with lost graphics. No other change. Report in at most 8 lines.

By reading master, 2027-01-01. Nothing was run. Diagnosis: notes/T-7628-leaderboard.md, section 3.
**Differs from the task's goal:** open windows don't close. They stay under the box with what was typed in them, and are there again if the graphics return.

## 1. The model
**Invariant: a box that must be answered is a native modal dialog, opened when it comes up. The browser puts the newest modal on top and makes all else unclickable.**
- Today every window and question is one (`useModalDialog`, ui/Modal.tsx); only the failure screen (`LoadingScreen`) is a plain `div` with a z-index, which can't rise above a modal.
- Closing the windows instead needs a list of every window's own open signal, and throws away typed text (sharing a game, a share's title, feedback). A higher z-index can't work.
- **Same rule for the others:** all of `LoadingScreen`'s forms (lost graphics, no WebGL2, no SIMD, a failed load with Try again) are one component, so all get it. Questions
  (`ToolNotes`, `Friends`, `ReportAsk`) already follow it. The notices at the top centre (`DemandStopped`, `ModelStopped`, `FiguresStopped`) can wait for a window to close: unchanged.
- **Typed text:** kept while the box is up and after the graphics return. Reloading, which the box asks for, loses it, as any reload does today.

## 2. Changes
1. **ui/LoadingScreen.tsx `LoadingScreen`:** both returns become a `<dialog class="loading-screen" role="alertdialog">` opened through `useModalDialog`; keep the focus on its first button, also when the sentence changes while it is up.
   - It can't be dismissed: Esc and `cancel` are refused, and if the browser closes it anyway (Android's back, a second Esc) while `up`, its `close` event opens it again. No outside click.
   - **While the page starts** (`#page-loading` still has `opening`) the box stands in the page under the logo and no window can be under it: use the `open` attribute there, not modal, so it looks as today.
2. **ui/LoadingScreen.tsx `startLoadingGate`, game/keys.ts:** keys are blocked while the box is up unless the key's target is inside a modal dialog. Only the top modal can have the focus, so this
   covers the box, the feedback form and a question that comes up later. It replaces the `feedbackOpen` exception.
3. **ui/FeedbackPanel.tsx `FeedbackOpen`, `FeedbackButton`, `FeedbackPanel`; ui/Modal.tsx `Modal`:** the form may already be open, with text, under the box; then `feedbackOpen` is true and the click does nothing.
   Both buttons call one function that opens the form and raises it. `Modal` passes `again` on to `useModalDialog`, which already closes and opens the same element; the text is the component's state and stays.
4. **ui/style-main.css `.loading-screen`, ui/account.css `.fb-panel`:** undo the browser's own dialog box (margin, border, size limits, text colour), no second dark sheet (`::backdrop` clear), and the grid only while open. `.opening .loading-screen` stays. Keep `z-index: 101` on `.loading-screen` and place `.fb-panel` above it (`z-index: 102`) for browsers without `showModal` (approved plan change from review).
5. **ui/PassingNote.tsx, ui/style-main.css `.page-note`:** put the page note in the top layer with `showTag` (`ui/tip.ts`), reset popover defaults (`inset`, `margin`, `border`, `padding`, `background`), and read `failureScreenUp` instead of `startup === "failed"` so it shows above the box for mid-game lost graphics too.
5. **game/diagnostics.ts `runningLine`:** after `tool ...`, `window ...`: the class names of every open `<dialog>`, oldest first, or `none` (`window saves-panel acct-panel lb-panel` is the leaderboard). Read from the page, so
   no list to keep and no translated or typed text. It is read at the first canvas lost, before the box. It goes only with a feedback report, whose privacy text says "what the game was doing then". The daily counts (`graphicsLine`) don't change.
6. **docs/ui-panels.md "Loading":** the box is a modal above open windows, which stay under it; the loss line names the open windows.

## 3. Readers (one owner each)
| Thing | Readers | Owner |
|---|---|---|
| `.loading-screen` | checks/loadfail.mjs:182, :197; checks/t2704-worker-retry.mjs:33, :37, :45; checks/t3734-load-gap.mjs:265, :326; style-main.css:209, :212 | `LoadingScreen`; the class stays, so the checks need no edit |
| `dialog:modal` | main.ts `menuOrDialogOpen` (now true with the box up too, which is right) | the browser |
| `feedbackOpen` | FeedbackPanel.tsx:121, :130, :144, :162, :206, :240; LoadingScreen.tsx:261 (goes) | FeedbackPanel.tsx |
| `blockKeysOutside` | LoadingScreen.tsx:261; StartMenu.tsx:330 (unchanged) | game/keys.ts |
| `useModalDialog` | Modal.tsx:68; Community.tsx:414; Friends.tsx:19; ToolNotes.tsx:77 | Modal.tsx |
| `runningLine` | main.ts:435 | diagnostics.ts |

## Deletes
The `feedbackOpen` exception in the key block.

## 4. What the player will see
With any window open, the box comes up over it, its button and keys work, and the feedback form opens above it. Nothing else looks different. No new text. Track rows: 0 added, 0 removed. Goals: none touched. Edit time: nothing added. Derived state: none.
**Not asked for:** nothing.

## Production files
- trainworld/app/src/ui/LoadingScreen.tsx#LoadingScreen#startLoadingGate
- trainworld/app/src/ui/Modal.tsx#Modal
- trainworld/app/src/ui/FeedbackPanel.tsx#FeedbackOpen#FeedbackButton#FeedbackPanel
- trainworld/app/src/game/keys.ts#blockKeysOutside
- trainworld/app/src/game/diagnostics.ts#runningLine
- trainworld/app/src/ui/style-main.css
- trainworld/docs/ui-panels.md

## 5. Done
`npm run check --prefix trainworld/app`; one game run with `checks/play.mjs` on a new city (its `do --file` in the worker's scratch folder; no standing check). Two losses in the one game, since a player can't reach the form from Saved games. First with Saved games open:
make `getContext("webgl2")` return null; lose the map's and the network's contexts with `WEBGL_lose_context`; wait for the box. It must show, each against master's answer by reading (box behind, button dead):
1. the element at the middle of Submit feedback is that button, and Esc leaves the box up; 2. clicking it puts the form on top and typing works; close it;
3. the kept line (`tw-graphics-refused` in localStorage) names the saves window; 4. with `getContext` back and both contexts restored, the box goes and Saved games is there.
Then with the feedback form open from Settings and a few words typed: the box is on top, and Submit feedback brings the form up with the words kept.
One screenshot of step 1 (the page's own, since `shot` waits for the map). Plus the start: the box under the logo looks as on master, by reading the CSS. If the box doesn't come in 2 runs, stop and report. One changelog item, a fix.
**Estimate:** 45 minutes (a judgement, no like task looked up). Builder: Sonnet; every choice is made here.
VERDICT: simplest
