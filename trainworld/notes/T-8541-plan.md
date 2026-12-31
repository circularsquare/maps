# T-8541 plan: fares, schedule and crowding use the shared window

Written 2026-12-31 against master 74746bb24, from code-health-2026-12-31-app.md finding 3, each claim read in the code. Nothing was run. App only. One landing.

## 1. The model

**Invariant: `Modal` owns every centred panel's frame and keys, and one hook owns typing in a value's box. A box that is being typed in keeps its own Escape, so no window has to ask what the key came from.**

**`Modal` gets four optional props**, each used by at least two of the three windows:

| Prop | For | Used by |
|---|---|---|
| `label`, required by the type when `title` is not plain text | the screen reader name; `title` may then be a bullet and a name | Schedule, Crowding |
| `headCls` | the heading row's `sp-title` (sticky, its own spacing) | all three |
| `onEscape`, else `onClose` | what Escape and the browser's own cancel do first | Schedule, Fares |
| `onKey` | every key but Escape: `undoKeys` | all three |

- The close button always carries `sp-close`: every CSS rule for that class is under `.sp-title`, so other windows don't change.
- `WindowNotice` and the switch buttons go in the `head` prop there is, in the order they have now.
- `undoKeys` is a prop and not built in: the other windows (saves, account, community) don't undo track today and shouldn't start.

**The number boxes: neither becomes a `TypedValue`; all three share a hook, `useTyped`, in `widgets.tsx`.**
- `TypedValue` hands over a number, but `HoursBox` needs the text ("6-10, 16-20"). `LevelStepper`'s button has its level's color, its own label and its own classes. Fitting both would add about five options with one user each.
- What is really copied is the draft, the focus on opening, Enter, leaving the box, Escape and the input-method check. `useTyped` holds that: given what to do with the text typed, it returns whether the box is open, how to open it with a starting text, and the input's handlers. Each place keeps its own button and input markup, so the look can't move. About 45 lines go and 25 come.

## 2. Escape, in order

| Window | Now | After |
|---|---|---|
| Schedule | a picked train is let go, else the window closes; from the hours box too, which is the bug | the hours box cancels its typing; else a picked train; else close |
| Fares | nothing if the focus is in any input; else Add point is let go; else close | a box cancels its typing; else Add point; else close |
| Crowding | closes | closes |

- **Fares needs its test for inputs replaced.** `TypedValue` boxes already stop their Escape. Two inputs are left: the fare area's name and the areas' checkboxes. The name box gets its own Escape: a changed name goes back and the key stops there; with nothing changed the key goes on to the window. A checkbox has nothing to cancel, so Escape closes the window. Today it does nothing after a click on one.
- All other keys go to `undoKeys`, which already leaves text fields alone.
- `Modal` ignores an Escape that belongs to an input method (`composing`). Of the three, this matters only in Schedule.

## 3. What changes

- `Modal.tsx#Modal`: the four props; its key handler calls `onEscape` or `onKey`. Existing callers compile unchanged.
- `AdvancedFares.tsx#Panel`: `Modal` in place of its dialog, `onEscape` its `escape`, no test for inputs. `#FareAreas`: the name box's Escape.
- `SchedulePanel.tsx#Frame`: `Modal`, with the word "schedule" inside `title`, and `head` as mode, notice, actions.
- `CrowdingPanel.tsx#CrowdingDialog`: `Modal`, with `head` as notice, switch.
- `widgets.tsx#useTyped` (new, exported), used by `#TypedValue` and `#LevelStepper`. `LevelStepper` keeps `latest`, its clamping and the shake.
- `schedule.tsx#HoursBox`: `useTyped`. It keeps its span, shake, refusal and `onShort`.
- `docs/ui-windows.md` "Schedule panel" and `docs/ui-panels.md` "Advanced fares": Escape in a box cancels only the box.

## 4. Readers (grep, `app/src/ui`)

- **`useModalDialog` and `useOutsideClose`**: AdvancedFares.tsx:188, :191; SchedulePanel.tsx:460, :464; CrowdingPanel.tsx:899, :901 (these go); Modal.tsx:53, :54; ToolNotes.tsx:75, :77; Community.tsx:411 and Friends.tsx:16 (the first only). The last three are yes or no questions in the `confirmation` frame, not this window, so both stay exported.
- **`undoKeys`**: AdvancedFares.tsx:231, SchedulePanel.tsx:469, CrowdingPanel.tsx:911. Owner stays `game/fareUndo.ts`.
- **`Modal`'s other callers**, untouched: AccountPanel, Changelog, Community (2), DemandSheet (held by running work), FeedbackPanel, Leaderboard, ModesSheet, RealNetworks, RegionGoals, SavesPanel, SideSwitch.
- **`TypedValue`**: widgets.tsx:151 (`Stepper`), FareGraph.tsx:232, :272. Its props don't change.
- **`HoursBox`**: schedule.tsx:458. **`LevelStepper`**: widgets.tsx:314.

## Deletes

Three hand-built dialogs with their close buttons, two copies of the typing code, Fares' test for inputs, and imports left unused (`useModalDialog`, `useOutsideClose`, `tipKeys`, `composing`, `useRef` where nothing else uses them).

## 5. What the player will see

- Escape while typing a row's hours puts the hours back and leaves the schedule window open.
- In Advanced fares, Escape in an area's name puts the name back, and Escape closes the window after a click on an area's checkbox.
- Nothing looks different. Strings: none added or changed.

Not asked for: nothing. The name box is the goal's "Escape in a box cancels only the box"; the checkbox follows from it.

Edit time: none. Derived state: none. Goals: none less true.

## 6. Production files

- `trainworld/app/src/ui/Modal.tsx#Modal`
- `trainworld/app/src/ui/widgets.tsx#useTyped#TypedValue#LevelStepper` (`useTyped` new)
- `trainworld/app/src/ui/AdvancedFares.tsx#Panel#FareAreas`
- `trainworld/app/src/ui/inspector/SchedulePanel.tsx#Frame`
- `trainworld/app/src/ui/inspector/CrowdingPanel.tsx#CrowdingDialog`
- `trainworld/app/src/ui/inspector/schedule.tsx#HoursBox`
- `trainworld/docs/ui-windows.md`
- `trainworld/docs/ui-panels.md`

## 7. Check

- `npm run check --prefix trainworld/app`.
- One game through `play.mjs` on the typical save, a running rail line's schedule window: click a row's hours, type, press Escape. The window must still be open with the old hours (by the code, master closes it). Escape again closes it. Open it again, pick a train in the timetable: the first Escape lets it go, the second closes.
- One screenshot, of the schedule window, whose heading has the most in it: bullet and name, Simple / Exact, the crowding button, the close button at the right end.
- No new test. Changelog, one fix, area scheduling: "fixed Escape closing the schedule window while typing hours".

Builder: Sonnet, 40 minutes (the task's estimate; recent landings of this kind record no working time).

VERDICT: simplest

## After the check (this wins over the steps)
1. Escape in a fare area's name calls both `stopPropagation()` and `preventDefault()`, or the dialog's own cancel closes the window.
