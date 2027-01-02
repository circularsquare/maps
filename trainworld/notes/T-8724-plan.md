# T-8724: a player opens a mod from a file and switches it on and off

**Call made mid-build, 01-02 04:24 (orchestrator, to modfile):** Opus clears it with one fix (artifacts/trainworld/review/modfile-T-8724-final-20270102042137496991-opus.md): the frame gets no title, because the game's hover would show a stranger's words as its own; use aria-label with the fixed tag, 'Mod: <name>'. Two small things from your pictures: in Settings the error runs straight on from the mod's name ('Morning report Line 2 of the code has a mistake'), so put a colon after the name there (the same key pattern other places use for a name with a message), and give a mod that is broken the same row as the others, with the error under its name and its bin. Then typecheck, the mod test, gates, both pictures again, report.

Cut out of notes/T-3377-mods-plan-2.md (the whole, with its check) on 01-02; this file is what the builder follows.

## After the plan check (orchestrator, 01-02 04:10; these win over the text above)
Check: notes/T-3377-check-2.md, passed with fixes.
- **A mod always looks like a mod.** The panel's bar and every error of a mod start with a fixed "Mod" tag the mod can't change, and the error names the mod. Errors are shown at most once a second per mod, the last one wins.
- **The start guard:** the note is cleared only after the mod has run for 10 seconds, never by closing the page; so the test closes the page after 1 second and finds the mod off.
- Calls are allowed one by one, by name (`can(page)`), never by group. Never on the start menu: a game has to be open.
- `docs/modding.md` joins landing A's Production files; the new rules go under "Mods that are a web page", and `mods.test.ts` cites that.
- `mod-examples.mjs` also runs when `types.ts` or `clockSaves.ts` change.
- Landing B comes before C as planned. `radio.html` stays out; `getTimetable`'s sample is checked all the same.



**Model.** One list in the browser, `{id, name, page, on}`. *Invariant: a box is open exactly while its mod's switch is on, a game is open and the account panel is closed.* (`openBox` already does the last part.) Nothing simpler keeps a mod between visits.

1. **`game/mods.ts`** (new): the list in localStorage under one key, read fresh before each write so two tabs don't undo each other. Open, replace, remove, switch. A write that fails says so and changes nothing. `can(page)` gives the abilities of rule 1. Ids being started are noted before their boxes open; the note goes after 10 s or when the page closes normally; a note found at the next start switches those mods off. A mod without a title takes its file's name.
2. **`game/modBox.ts`**: `openBox` takes the mod's id and abilities; `answer` refuses a changing call outside them. The box still gets all names, so the refusal can say why.
3. **`ui/ModsSection.tsx`** (new), in Settings after Performance: "Open a mod", and a row per mod with switch, abilities and remove.
4. **`ui/ModPanels.tsx`** (new): a column at the map's left edge, one panel per mod that is on, about 280 by 220 px, the page scrolling inside. Name, close, frame, last error with Copy error. F2 hides them. The column itself must not scroll when a mod focuses something far down in its page (T-3377.md measured about 125 px in Chrome and Firefox).
5. **The flag:** `MODS_SHOWN = false` in `mods.ts`; `?mods=1` shows the section, for Anita on 8800. Landing C deletes both. `NewGame.tsx` has its own constant of that name for the settings file's button; it stays as it is.

| Control | Copies |
|---|---|
| Section | `SettingsSection` |
| Switch | `Check` (ui/widgets.tsx) |
| Remove, replace, and their question | a fare area's remove and `ask.value` (ui/AdvancedFares.tsx) |
| Open a mod | the hidden file input of `ModButton` (ui/NewGame.tsx), for `.html`, `.htm`, `.txt` |
| Copy error | `CopyLink` (ui/Community.tsx) |
| Panel head and close | `guide-head`, `guide-x` (ui/Guide.tsx, ui/style-screens.css) |

Not on phones (`mobileDevice()`) nor in a browser without Trusted Types: no section, no box. Neither was tried.

## Production files

- `trainworld/app/src/game/mods.ts#*` (new)
- `trainworld/app/src/game/mods.test.ts#*` (new)
- `trainworld/app/src/game/modBox.ts#openBox#start#answer`
- `trainworld/app/src/ui/ModsSection.tsx#*` (new)
- `trainworld/app/src/ui/ModPanels.tsx#*` (new)
- `trainworld/app/src/ui/SettingsTab.tsx#SettingsTab`
- `trainworld/app/src/main.ts#*`
- `trainworld/app/src/ui/style-screens.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-windows.md`
- `trainworld/docs/modding.md`
- `trainworld/docs/code-map.md`

`main.ts` only gains the panels' root and the start call. `ui-windows.md` "Modded games" says that these mods never mark a game; the test cites that heading.

**Readers:** `openBox` has no caller on master. `answer` is called in `modBox.ts` alone. `SettingsTab` is drawn by app/src/ui/Dock.tsx:52. The list is new, `mods.ts` owns it.
**Done when:** the unit test shows that a page naming `renameLines` gets it, one that doesn't is refused it, and a replaced mod is off. One game run with a screenshot of the section and a panel: opened from a file it is off; switched on it answers; it survives a reload; a second file with its name asks first; the panel's close switches it off; an error shows; a page closed 1 s after the switch has it off at the next start; the game has no `modded` mark. Typecheck, i18n check. No benchmarks. No changelog item yet (hidden).
**Edit time:** none. **Derived state:** the open boxes follow the list, in `mods.ts`.

## Deletes

None on master. Against the old plan: the text box for pasting, its button and two texts.

---


## What holds for all three landings
### Version 1, the whole list

- **Read:** `capabilities`, `status`, `listStations`, `listLines`, `getCrowding`, `getTimetable` (on master). `status` gains `game`, the key of the open save on this computer.
- **Rename and recolor:** `renameStations`, `renameLines`, `renameGroups` (on master).
- **Draw:** `drawOnMap(items)`: dots, straight lines and labels at a longitude and latitude. Each call replaces what this mod drew before.
- **Keep:** `saveData(data)` and `loadData()`: one piece of data per mod, at most 100 KB.
- **Hear:** `game.on("day", ...)` (on master) and `game.on("select", ...)`, a station or line the player clicks.

**Not in it: building.** Only Map Sketch wants it, the game has over 100 kinds of edit and none has a form we could promise to keep, and a mod that builds can ruin a save. The drawing half of that mod works in version 1.
**Not in it: the shape of tracks.** A line drawn by a mod runs straight from station to station. Trains per hour as a track color (Fumi) belongs in the game's own track colors.

### The rules, each in one place

1. **A mod can do only what its row in the list says.** Opening a file, the game looks for the names of the calls that change something (`rename...`, `drawOnMap`) in the page's text. Those found are written under the mod's name and are the only ones its box gets; any other is refused with an error. Nobody fills in a form, and a mod that hides a name only loses the call. A name that stands in a comment makes the row say too much, which is harmless.
2. **No extra question.** A new mod starts switched off with that line under its name. Switching it on is the yes.
3. **Everything is per computer.** File, switch and data live in the browser. Live game and beta share them (same site).
4. **A save knows nothing about these mods.** New names and colors are ordinary ones and stay. Drawings belong to the mod and go with it. So a save opened without its mod has nothing to report, on this computer or another. The "modded" mark stays for what it marks today.
5. **Opening a file with the name of a mod in the list replaces that mod**, after a question. It keeps its data and starts switched off. This is how someone goes back and forth with an AI without ten copies in the list.
6. **Slow or broken:**

| What happens | What the game does |
|---|---|
| The code doesn't parse | Refused on opening, with the line |
| An error while running | Shown under the panel with Copy error; the mod goes on |
| A loop that never ends | Stopped after 2 s, shown as an error (on master) |
| Too many calls | One at a time, 100 ms apart, 100 waiting at most (on master) |
| The page dies within 10 s of starting a mod | That mod is off at the next start, and its row says so |
| A mod that is only heavy | Nothing. It slows the game in Firefox and Safari until the player switches it off. Measuring it would need a limit nobody can name yet |

7. **The promise:** a call in `for-an-ai.txt` keeps its name, what it takes and every field shown in its sample. We only add. If one has to change, the new one gets a new name and the old one keeps answering. Mods can ask `capabilities().methods`. Landing C's check compares each sample with the game's real answer, so breaking the promise fails at our end first.

---

### Player text, drafts for Anita

| Key | Where | Text |
|---|---|---|
| mods.title | Settings heading | Mods |
| mods.open | button | Open a mod |
| mods.forAi | button (C) | Copy instructions for an AI |
| copyPanel.copied | after it | Copied (reused) |
| mods.reads | under a mod's name | Can read your network |
| mods.renames | the same | Can rename stations, lines and groups, and recolor lines |
| mods.draws | the same (B) | Can draw on the map |
| mods.replaceAsk | question | Replace {name}? |
| mods.replaceYes | button | Replace mod |
| mods.remove | hover | Remove {name} |
| mods.removeAsk | question | Remove {name} and its data? |
| mods.removeYes, toolNotes.cancel | buttons | Remove mod, Cancel (reused) |
| mods.none | refusal | No mod in this file |
| newGame.modSize | refusal | The mod file is larger than {size}. (reused) |
| mods.full | refusal | This browser has no room for another mod. |
| mods.syntax | refusal | Line {line} of the code has a mistake: {error} |
| mods.died | under a mod's name | Turned off because the game stopped while this mod was starting |
| mods.close | the panel's close, hover | Turn off {name} |
| mods.copyError | button by an error | Copy error |
| (error, English) | a call its row doesn't name | this mod's file never mentions {call}, so it can't use it |
| (error, English) | too much data | a mod can keep at most 100 KB |
| (Mouse gossip, English) | | {station} had {n} riders. go say hi |
| | | everybody is at {station} ({n} riders/day) |
| | | {line} left {n} mice on the platform. they are writing letters |
| | | nothing happened today. suspicious |
| (Lonely stations, English) | button | Name them after cheeses |
| | on a click | {station}: {n} riders/day |

The rows don't promise "no internet": in Chrome a mod can still make the browser look up a site's name (T-3377.md).


VERDICT: simplest
