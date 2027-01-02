# T-8725: two example mods, the how-to for an AI, and the switch for players

Cut out of notes/T-3377-mods-plan-2.md (the whole, with its check) on 01-02; this file is what the builder follows.

## After the plan check (orchestrator, 01-02 04:10; these win over the text above)
Check: notes/T-3377-check-2.md, passed with fixes.
- **A mod always looks like a mod.** The panel's bar and every error of a mod start with a fixed "Mod" tag the mod can't change, and the error names the mod. Errors are shown at most once a second per mod, the last one wins.
- **The start guard:** the note is cleared only after the mod has run for 10 seconds, never by closing the page; so the test closes the page after 1 second and finds the mod off.
- Calls are allowed one by one, by name (`can(page)`), never by group. Never on the start menu: a game has to be open.
- `docs/modding.md` joins landing A's Production files; the new rules go under "Mods that are a web page", and `mods.test.ts` cites that.
- `mod-examples.mjs` also runs when `types.ts` or `clockSaves.ts` change.
- Landing B comes before C as planned. `radio.html` stays out; `getTimetable`'s sample is checked all the same.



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
