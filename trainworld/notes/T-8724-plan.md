# T-3377: paste in a mod and turn it on. Landing 2, the Mods section

**After the check:** code-map.md is in the files. The error with Copy error is shown to Anita with a picture before this landing goes on for players.

Written 2027-01-01. After landing 1 (T-3377-mods-plan.md), which has the box, the calls, what was tried and what stays open.

**Model.** One list in the browser, `{id, name, page, on}`. *Invariant: a box is open exactly while its mod's switch is on and a game is open.* Nothing simpler keeps a mod between visits.
Track rule rows: none. Goals: none further away.

## What to build (about 75 min)

1. **`game/mods.ts`** (new). The list in localStorage, under one key shared by the live game and the beta; add, remove, switch. A write that fails says so and changes nothing. Before boxes open, the ids being started are noted; the note goes after 10 s or when the page closes. A note still there at the next start switches those mods off. Boxes open once a game's network is in the page, never on the start menu.
2. **`ui/ModsSection.tsx`** (new), in Settings after Performance. A new mod starts switched off.
3. **`ui/ModPanels.tsx`** (new). A panel per mod that is on, in a column at the map's left edge: name, close, the frame, and under it the last error with Copy error. F2 hides them.

**What each control copies**

| Control | Copies |
|---|---|
| The section | `SettingsSection` (ui/SettingsSection.tsx); it folds and is searchable by itself |
| A mod's switch | `Check` (ui/widgets.tsx) |
| Remove, and its question | the remove button and `ask.value` of a fare area (ui/AdvancedFares.tsx, `remove`) |
| Add a mod, Add | `btn text`, as the section's neighbors |
| The text box | the message box of `FeedbackPanel` |
| Open a file | the hidden file input of `ModButton` (ui/NewGame.tsx), accepting `.html` and `.txt` |
| Copy error | the copy button of `CopyLink` (ui/Community.tsx), with `copyPanel.copied` |
| A panel's head and close | the Getting started card's `guide-head` and `guide-x` (ui/Guide.tsx, ui/guide.css) |

**No fold button** (orchestrator: it goes if closing and opening again is good enough). It is: close switches the mod off, and its switch in Settings opens it again. Opening again starts the mod afresh.

**Where it isn't:** on phones (`mobileDevice()`) and in a browser without Trusted Types there is no section and no box opens. A phone has no room for panels, and nothing was tried on one.

## Production files

- `trainworld/docs/code-map.md`
- `trainworld/app/src/game/mods.ts#*` (new)
- `trainworld/app/src/ui/ModsSection.tsx#*` (new)
- `trainworld/app/src/ui/ModPanels.tsx#*` (new)
- `trainworld/app/src/ui/SettingsTab.tsx#SettingsTab`
- `trainworld/app/src/main.ts#*`
- `trainworld/app/src/ui/style-screens.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-windows.md`

`main.ts` only gains the panels' root and the start call. `ui-windows.md`: "Modded games" says that mods from this list never mark a game.

## Done when

One game run, with a screenshot of the section and a panel: a pasted page shows up in the list, switched off; switched on, it answers; it survives a reload; it is switched off by its panel's close and removed; a normal game played with it on has no `modded` mark; an error shows in the panel; a mod that kills the page while starting is off at the next start. Typecheck and i18n check. No benchmarks.

## What the player will see

Settings gets a Mods section. They press Add a mod, paste what an AI wrote or open a file, and switch it on. A small panel with the mod's name opens on the map. If the mod breaks, its panel shows the error.

## Player text (drafts for Anita)

| Key | Where | Text |
|---|---|---|
| mods.title | Settings heading | Mods |
| mods.add | button | Add a mod |
| mods.addTip | its hover | Mods can read your network, rename things and recolor lines |
| mods.paste | empty text box | Paste a mod |
| mods.file | button | Open a file |
| mods.save | button under the box | Add |
| mods.remove | hover | Remove {name} |
| mods.removeAsk | question | Remove {name}? |
| mods.removeYes / toolNotes.cancel | buttons | Remove mod / Cancel (reused) |
| mods.none | refusal | No mod in this text |
| newGame.modSize | refusal | The mod file is larger than {size}. (reused) |
| mods.full | refusal | This browser has no room for another mod. |
| mods.syntax | refusal | Line {line} of the code has a mistake: {error} |
| mods.died | under a mod's row | Turned off because the game stopped while this mod was starting |
| mods.close | the panel's close, hover | Turn off {name} |
| mods.copyError | button by an error | Copy error |
| copyPanel.copied | after it | Copied (reused) |
| (in the box, English) | a stuck loop | this loop never ended, so the game stopped it |
| (in the box, English) | a file from outside | {address} didn't load. mods can't use the internet |

The hover leaves out "can't use the internet": one small way stays open in Chrome (landing 1), so the game doesn't promise it.

**Not asked for:** the error with Copy error. The orchestrator keeps it.
**Readers:** `SettingsTab` is drawn by app/src/ui/Dock.tsx:52 only. The list is new and read by `mods.ts` alone.
**Edit time:** none. **Derived state:** open boxes follow the list, in `mods.ts`.

## Deletes

None. Nothing is replaced.

## Left out, and why

A mod's own saved notes (it forgets everything at a reload; the first thing I'd add, as one call), dragging panels, phones, a list to browse or links that install: a mod starts as a file.

Estimate 75 min. Builder: Sonnet.

VERDICT: simplest
