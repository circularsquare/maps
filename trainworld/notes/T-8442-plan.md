# T-8442 plan: "Load a mod" is an icon button beside Settings

**Call made mid-build, 12-30 08:57 (orchestrator, to t8442):** From the orchestrator, one small extra in map/icons.tsx, since you hold that file: Anita wants the monorail mode icon about 1 px lower ('maybe it sits a little high rn and can be shifted down like a px'). Shift the whole monorail drawing down by 1 unit of its 20 unit box; shorten the legs by what is needed so its foot stays inside the box. Add the row of mode buttons, enlarged, before and after, to your pictures. Its color is another task.

Hers, 12-30, with a picture of the main menu's bottom row (language menu, gear): "oh also this new "load a mod" button is quite conspicuous. i think lets have it as an icon button next to settings. maybe a folder icon? idk what icon peple usually use to denote mods. hover should say load a mod".

**Icon:** a puzzle piece, what browsers and most programs use for extensions and mods. Drawn like our other icons (docs/ui-panels.md "Look": same grid, same line width as the gear). Draw a folder too, for the picture only, so she can compare.

**What she gets**
1. In ui/StartMenu.tsx's row with the gear: a square icon button directly beside it, same size and style, hover and label "Load a mod" (newGame.loadMod, reused). The text button in ui/NewGame.tsx goes.
2. Clicked, it opens the file picker. A good file opens the New game sheet (or stays in it) with the mod's box shown as today: name, entries, the leaderboard sentence and Remove mod. A bad file shows today's error in the same place.
3. The New game sheet inside a running game (ui/SavesPanel.tsx) has no such row: the same icon button stands at the end of its bottom row, after Back.
4. The mod chosen is held in one place that both use: no second copy of the picker, the check or the error.

**Pictures,** cut to the menu, light and dark: the main menu with the new button, the same with a mod loaded, the sheet in a game; and the row once with the folder icon instead. A phone's width once.

Strings: none new, none removed. Changelog: change T-3377's item only if its words no longer fit. Docs: the sentence on mods in docs/ui-windows.md.

Budget: ui

## Production files

- `trainworld/app/src/ui/StartMenu.tsx`
- `trainworld/app/src/ui/NewGame.tsx`
- `trainworld/app/src/ui/SavesPanel.tsx`
- `trainworld/docs/ui-windows.md`
