# T-8796: mods draw on the map, keep data, hear clicks

Landing B, cut out of notes/T-3377-mods-plan-2.md (the whole, with its check notes/T-3377-check-2.md) on 01-02; this file is what the builder follows. Landing A is T-8724.

## After the plan check (orchestrator, 01-02 04:10; these win over the text above)
Check: notes/T-3377-check-2.md, passed with fixes.
- **A mod always looks like a mod.** The panel's bar and every error of a mod start with a fixed "Mod" tag the mod can't change, and the error names the mod. Errors are shown at most once a second per mod, the last one wins.
- **The start guard:** the note is cleared only after the mod has run for 10 seconds, never by closing the page; so the test closes the page after 1 second and finds the mod off.
- Calls are allowed one by one, by name (`can(page)`), never by group. Never on the start menu: a game has to be open.
- `docs/modding.md` joins landing A's Production files; the new rules go under "Mods that are a web page", and `mods.test.ts` cites that.
- `mod-examples.mjs` also runs when `types.ts` or `clockSaves.ts` change.
- Landing B comes before C as planned. `radio.html` stays out; `getTimetable`'s sample is checked all the same.
- **From landing A's review:** nothing a mod writes may show in the game's own style. No `title` on anything that holds a mod's words (the game's hover takes it over), and a label drawn on the map follows `oneLine` and the limits below.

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
