# T-3377: mods, from the locked box to a player opening one

Written 2027-01-02. The box is on master (`modBox.ts`, `modPage.ts`, `mod-box.html`; record in T-3377-mods-plan.md and T-3377.md). Three landings follow, in this order:

| | Task | What is true after it | Min | Builder |
|---|---|---|---|---|
| A | T-8724 | A player opens a mod from a file, switches it on and off, sees its panel and its errors. Hidden behind a flag | 75 | Astra |
| B | new id | A mod can draw on the map, keep its own data, and hear what the player clicks | 70 | Astra |
| C | T-8725 | Two examples, instructions for an AI, a check that holds our promise. The flag goes, players get it | 60 | Neon |

A alone is the smallest useful version. B could wait, but the examples in C use it.
**This replaces T-8724-plan.md and T-8725-plan.md.** `brief.py` takes one Production files block per plan file, so each landing below is written to be copied out whole into its task's own plan file.

**Differs from what Anita decided, in one place:** she allows mods that build at normal prices to keep the leaderboards. Version 1 has no building at all (reason under "Version 1").
Goals: none gets less true. Track rule rows: 0 added, 0 removed.

## What players would write

**peanutmow's mod is still unknown.** trainsworld.org/mods says "Nothing listed yet" (read 2027-01-02), and none of their public repositories is a trainsworld mod, only a fork of the game.
**One real mod was found:** Map Sketch by tmkt (Discord, 2026-12-06), a browser extension written with AI. It draws on the map and turns a sketch into planned track, through `?debug=1`. tmkt asks for two things: a way in without debug, and staying on the leaderboards when the mod doesn't change the game.

| Mod | Comes from | Needs |
|---|---|---|
| A gossip paper about your riders | T-3377-design.md | read, day, keep |
| Lonely stations, circles around a place, a sketch of a future line | design; wishes g266, g234; Map Sketch's drawing half | read, draw, click |
| A radio that plays a note at each departure | design | read, clock |
| A pet that eats riders, a rival company's letters | design | read, day, keep |
| A quiz on your own map | Discord, "couple minigames" | read, draw |
| Name or recolor everything by a rule | Discord, "automatic recoloring by category"; cheese names | read, rename |

Left to the game itself: events that change demand, growth around stations, own attractions. They change the rules, so they come after version 1 and mark the save.

## Version 1, the whole list

- **Read:** `capabilities`, `status`, `listStations`, `listLines`, `getCrowding`, `getTimetable` (on master). `status` gains `game`, the key of the open save on this computer.
- **Rename and recolor:** `renameStations`, `renameLines`, `renameGroups` (on master).
- **Draw:** `drawOnMap(items)`: dots, straight lines and labels at a longitude and latitude. Each call replaces what this mod drew before.
- **Keep:** `saveData(data)` and `loadData()`: one piece of data per mod, at most 100 KB.
- **Hear:** `game.on("day", ...)` (on master) and `game.on("select", ...)`, a station or line the player clicks.

**Not in it: building.** Only Map Sketch wants it, the game has over 100 kinds of edit and none has a form we could promise to keep, and a mod that builds can ruin a save. The drawing half of that mod works in version 1.
**Not in it: the shape of tracks.** A line drawn by a mod runs straight from station to station. Trains per hour as a track color (Fumi) belongs in the game's own track colors.

## The rules, each in one place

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

# Landing A, T-8724: open a mod, switch it on and off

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
- `trainworld/docs/code-map.md`

`main.ts` only gains the panels' root and the start call. `ui-windows.md` "Modded games" says that these mods never mark a game; the test cites that heading.

**Readers:** `openBox` has no caller on master. `answer` is called in `modBox.ts` alone. `SettingsTab` is drawn by app/src/ui/Dock.tsx:52. The list is new, `mods.ts` owns it.
**Done when:** the unit test shows that a page naming `renameLines` gets it, one that doesn't is refused it, and a replaced mod is off. One game run with a screenshot of the section and a panel: opened from a file it is off; switched on it answers; it survives a reload; a second file with its name asks first; the panel's close switches it off; an error shows; a page closed 1 s after the switch has it off at the next start; the game has no `modded` mark. Typecheck, i18n check. No benchmarks. No changelog item yet (hidden).
**Edit time:** none. **Derived state:** the open boxes follow the list, in `mods.ts`.

## Deletes

None on master. Against the old plan: the text box for pasting, its button and two texts.

---

# Landing B, new task: draw, keep, hear a click

**Model.** What a mod drew is one list that lives as long as its box. *Invariant: the map shows exactly the last list of each open box.* Nothing is kept in the save or in the browser.

1. **`map/modMarks.ts`** (new): one GeoJSON source for all mods and three layers (lines, dots, labels), put in like the player's own drawings (`PencilTool` in map/pencilTool.ts) and again after a change of map style. Like those drawings they lie under tracks and stations, so a ring around a station has to be wider than its circle. Painted only when a mod calls.
2. **`game/modBox.ts`**: `drawOnMap`, `saveData`, `loadData` are answered here, since they need to know which mod asks; `bridge.ts` stays for what any caller can ask. Closing the box clears its marks, also while the account panel is open. A click is sent as `{kind, id}` for a station or line, and null when nothing is selected.
3. **What is let through:** finite longitude and latitude, colors as `#rrggbb`, sizes 1 to 40 px, labels through `oneLine` with `MAX_NAME`, at most `MAX_DRAWING_POINTS` points per mod (the limit of the player's own drawings). A wrong item refuses the whole call and names its number in the list. Labels are read as data, never as a pattern of the map's.
4. **`game/mods.ts`**: a mod's data under its own key, 100 KB at most, gone when the mod is removed, kept when it is replaced.
5. **`game/bridge.ts`**: `status().game`, the active slot's key, null for a network viewed from Community. A mod that wants data per game uses it as a name inside its own data.
6. **`mod-box.html`**: `on` also takes "select". Nothing else in it changes.

## Production files

- `trainworld/app/src/map/modMarks.ts#*` (new)
- `trainworld/app/src/map/modMarks.test.ts#*` (new)
- `trainworld/app/src/game/modBox.ts#openBox#start#answer`
- `trainworld/app/src/game/mods.ts#*`
- `trainworld/app/src/game/bridge.ts#status#BridgeStatus`
- `trainworld/app/public/mod-box.html`
- `trainworld/app/src/main.ts#*`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/modding.md`
- `trainworld/docs/code-map.md`

**Readers:** `selection` is owned by game/ui.ts:375 and only read here. `saveSlotsState` is owned by app/src/workers/clockSaves.ts:38 and only read here. `METHODS` (owner game/bridge.ts:825) is read at game/bridge.ts:828 (`capabilities`) and game/modBox.ts:67 and :117; the three new calls are added to the list the box gets and to what `capabilities` answers a mod, so a mod can ask for them.
**Done when:** the unit test shows that bad coordinates, colors and too many points are refused and a label with braces comes out as written. One game run with a screenshot: dots, a line and labels on the map; they survive a change of map style; they go when the mod goes off and when the account panel opens; data is there after a reload and after replacing the file; a click on a station arrives. Typecheck, i18n check. No benchmarks.
**Review:** by Opus, for the box only: does a new message or event give a mod a way out that T-3377.md closed?
**Edit time:** none: marks don't follow edits, the mod draws again when it wants to. **Derived state:** the map's source follows the open boxes' lists, in `modMarks.ts`.

## Deletes

None. Nothing is replaced.

---

# Landing C, T-8725: two examples, the how-to, the promise, and the switch

**Model.** Examples and instructions are plain files of the build. *Invariant: every call is in the instructions with a sample, every sample matches the game's answer, every example runs.* One check holds all three.

1. **Two examples**, each under 80 lines, in everyone's list from the start, switched off, without Remove. `mods.ts` keeps only whether each is on and its data.
   - **Mouse gossip** (`gossip.html`): each day, a few lines about the loneliest station, the busiest one and the line that left the most riders behind. Keeps the last seven days per game. Shows reading, `day`, `saveData`.
   - **Lonely stations** (`lonely.html`): rings around the ten stations with the fewest riders, and a click on any station tells its riders. A button names the ten after cheeses. Shows `drawOnMap`, `select`, renaming.
2. **`for-an-ai.txt`** and a button that copies it. English. The game in five lines; "answer with one HTML file, nothing loaded from elsewhere", the name in `<title>`; every call with what it takes and a sample answer as JSON; the two events; units; what isn't there (internet, localStorage, links, forms, popups, frames, `document.write`); figures are `null` while trips are being calculated; ask at most once a second; renaming many stations is one undo, many lines one undo each; the theme's colors; the promise (rule 7); both examples whole; then "My idea:".
3. **`docs/modding.md`** rewritten around this, with the promise. The headings "Mods that are a web page" and "The settings file" stay, since tests cite them.
4. **`mod-examples.mjs`**, one check on the typical player save: both examples draw and report no error; every call has a sample; each field in a sample is in the real answer with the same type (`null` passes). Runs only when `bridge.ts`, `modBox.ts`, `mod-box.html`, `mods.ts`, `modMarks.ts` or `mods/` change. Aim under a minute; the report gives its time.
5. **The flag goes:** `MODS_SHOWN` in `mods.ts` and `?mods=1` are deleted. This step waits for Anita's yes; without it the landing goes in with the flag.

## Production files

- `trainworld/app/public/mods/gossip.html` (new)
- `trainworld/app/public/mods/lonely.html` (new)
- `trainworld/app/public/mods/for-an-ai.txt` (new)
- `trainworld/app/src/game/mods.ts#*`
- `trainworld/app/src/ui/ModsSection.tsx#*`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/modding.md`
- `trainworld/checks/mod-examples.mjs` (new)
- `trainworld/checks/landing-checks.mjs`
- `trainworld/checks/INDEX.md`

**Controls:** the button copies `CopyLink`. The text is fetched when the section opens, so the copy happens inside the click, as Safari needs. `INDEX.md` comes from `tools/checks_index.py`.
**Readers:** the samples are read by the check and by people. `METHODS` gains the check as a reader.
**Done when:** the check passes and its time is in the report; one screenshot of both panels and the rings. Once by hand: the text with one idea goes to an AI, and the file that comes back runs unchanged. Typecheck, i18n check. No benchmarks.
**Changelog:** "added mods: open a web page an AI wrote, and it can read, rename and draw on your network", area community.
**Edit time:** none. **Derived state:** none.

## Deletes

- `MODS_SHOWN` in `trainworld/app/src/game/mods.ts` and its `?mods=1`.

---

## What the player will see

Settings gets a Mods section with two mods, switched off, each with a line saying what it can do. A button copies instructions; they add their idea, give it to an AI, save the answer as a file and open it. Switched on, it gets a small panel at the left edge of the map. If it breaks, the panel shows the error with a button to copy it, for pasting back to the AI.

## Player text, drafts for Anita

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

## Not asked for

- The copied instructions as a button in the game. Is that fine, or only on the modding page? I'd keep the button: it is how most people will get a first mod.
- Two examples standing in everyone's list. The orchestrator settled it for three; shown to Anita with a picture before C goes to players.
- The error with Copy error. The orchestrator keeps it; shown to her with a picture after A.

## What needs Anita

1. Switch mods on for players once C is ready and she has tried both examples on 8800? It is her "until there is something worth opening".
2. Only a file, or a box to paste the code into as well? I'd start with the file, as she said. Pasting saves a step for people whose AI gives no file, and adds about 15 minutes.
3. The texts above.

## Later, in this order

Building at normal prices, once someone asks for more than Map Sketch does. Changes to fares and rules, with the save marked, taking in the settings file that is now hidden. Phones. A list of other people's mods.

VERDICT: simplest

## After the plan check (orchestrator, 01-02 04:10; these win over the text above)
Check: notes/T-3377-check-2.md, passed with fixes.
- **A mod always looks like a mod.** The panel's bar and every error of a mod start with a fixed "Mod" tag the mod can't change, and the error names the mod. Errors are shown at most once a second per mod, the last one wins.
- **The start guard:** the note is cleared only after the mod has run for 10 seconds, never by closing the page; so the test closes the page after 1 second and finds the mod off.
- Calls are allowed one by one, by name (`can(page)`), never by group. Never on the start menu: a game has to be open.
- `docs/modding.md` joins landing A's Production files; the new rules go under "Mods that are a web page", and `mods.test.ts` cites that.
- `mod-examples.mjs` also runs when `types.ts` or `clockSaves.ts` change.
- Landing B comes before C as planned. `radio.html` stays out; `getTimetable`'s sample is checked all the same.
