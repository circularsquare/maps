# T-3377: paste in a mod and turn it on (step 1 of section 4 of T-3377-design.md)

Written 2027-01-01. Three landings, one task each: **1 the locked box**, **2 the Mods section**, **3 examples and the page for an AI**.
The `## Production files` block is landing 1's; the other two are listed under their own headings.
Landing 1 shows a player nothing. Landings 2 and 3 go on master only once 0.6 is cut (Anita: no mods in 0.6).

**Model.** A mod is one web page kept as text in the browser. While its switch is on, the page sits in a locked frame and can only
post messages; the game answers a fixed list of calls. *Invariant: everything a mod gets or changes passes through one function, `answer`.*
Nothing goes into the save except ordinary renames and colors, so a game opens the same with or without its mods.
**Why nothing simpler works.** Running the text in the game's page gives it the sign-in. Putting it in the frame's `srcdoc` runs nothing: the
page's script rule is inherited (tried). So the frame needs one small page of its own, `mod-box.html`.

Track rule rows: none added, none removed. Goals: none further away; no edit is refused or rolled back.

## What the trial found

Test pages: `artifacts/trainworld/scratch/modsplan/` (`trial.mjs`, `stuck.mjs`, `guarded.mjs`, `misc.mjs`; outputs `chrome2.txt`, `firefox.txt`, `webkit.txt`).
Chrome 159, Firefox 151 with site isolation on, and WebKit 26.5, which is Playwright's Windows build and not Safari itself. No phone, no real Safari.

**1. A loop that never ends**

| | Chrome | Firefox | WebKit |
|---|---|---|---|
| Box from the game's own address | game keeps running | **game frozen** | **game frozen** |
| Box from another site | keeps running | keeps running | **frozen** |
| A check inside every loop (below) | no pause, mod goes on | 2 s pause, then fine | 2 s pause, then fine |

- Even in Chrome it isn't harmless. All boxes share one process; removing the stuck one doesn't end its loop. It keeps a core busy and no mod
  starts again until the page reloads (waited 30 s).
- So another origin, or a watchdog that removes the box, is not enough. **What works everywhere: the game puts a check into each loop of the mod's
  code before running it.** The check sends the box a message and throws an error if it hasn't come back after 2 s. A loop that waits
  (`await` a timer) ran on untouched. An `await` loop that never lets go is caught too. Cost: 30 million empty turns took 0.20-0.27 s rather than 0.08-0.10 s.
- Not caught: loops inside `onclick="..."` text, a slow regular expression, running out of memory. For those: a mod that was starting when the page
  stopped is switched off at the next start.

**2. The two leaks**

| | Today's page | With the fix | Tried in |
|---|---|---|---|
| The box moves itself to another address (script, `meta refresh`, link; also to a blob or data page) | **leaks** | closed | all three |
| WebRTC in the box | **connects** in Chrome, available in Firefox | closed | Chrome, Firefox. This WebKit has no WebRTC, so **Safari is untested** |
| WebRTC in a frame inside the box | **connects** in Chrome, available in Firefox | closed | same |

- Fix for the first: `frame-src 'self' https://accounts.google.com` on the game's page (Google's sign-in button needs the second).
- Fix for the second: the box deletes the WebRTC names, and lets nothing make a frame, which would bring them back. The `webrtc 'block'` policy did nothing in Chrome or Firefox.
- In Firefox only "can it make an offer" was tried, no real connection (that could open a Windows firewall question on Anita's screen).
- A third, small leak: in Chrome a `<link rel=preconnect>` tag opened a connection to another site. Closed by the same rule that stops frames.
- Left open: in Chrome a click on a link whose page is refused still opened a connection, with no request sent. A mod could hide a few words in a server name that way. I'd accept it: it knows only the network, which players share anyway.
- Also tried and refused in all three: fetch, beacon, pictures, styles and scripts from other sites, web sockets, popups, forms, moving the game's tab, reading the game's storage.
- `mod-box.html` opened as its own page, or framed by another site without the lock, must run nothing, or it would be a way to the sign-in. Tried: it runs nothing.

## Landing 1: the locked box (about 80 min)

1. **`app/public/mod-box.html`** (new, about 50 lines; the trial's box page is the model). Its policy: nothing from outside, inline script and style, pictures, fonts and sound
   from `data:` and `blob:` only, Trusted Types on. In order, its script: stops unless `self.origin` is `"null"`; deletes the WebRTC names, `DOMParser` and `XSLTProcessor`; makes the one
   Trusted Types policy, which turns frame, object, embed and link tags into unknown ones and refuses `srcdoc`; refuses `createElement` and `createElementNS` for the same tags; removes `document.write` from the mod's
   reach; defines `game` and the loop check; waits for the first message from its parent, writes the mod's page, and then reports errors and refused promises as messages. Base colors and font come from that first message, so a plain mod matches the theme.
2. **`app/index.html`**: `frame-src` added to the policy line. Check that Google's button still draws.
3. **`game/modPage.ts`** (new). `readPage(text)`: takes the page out of a pasted AI answer (the text between the three-backtick lines, if there are any), its name from `<title>`, max 200 KB. `stopLoops(code)`: parses with `acorn` and puts the check in every loop; a syntax error comes back with its line.
   `acorn` (MIT, no dependencies, 56 KB compressed) loads only when a mod is switched on. **The orchestrator installs it into `app/` before launch**, since trees share `node_modules`; its licence line goes where the other libraries' are.
4. **`game/modBox.ts`** (new). `openBox(mod, host)` makes the frame (`sandbox="allow-scripts"` and nothing else) and returns a close function. `answer` checks that the message comes from that frame and that the call is in the bridge's list, runs it, and sends back the value or the error's text.
   `dayPassed` watches the clock's hour and tells open boxes when the day goes up in the same game.
5. **`game/bridge.ts`**: `METHODS` is exported, so there is one list.

**The messages.** To the game: `{id, call, arg}`, `{error, line}`. To the mod: first `{page, calls, look}`, then `{id, ok, value}` or `{id, error}`, and `{event: "day", day}`. The author sees only `await game.listStations({...})` and `game.on("day", fn)`.

**The calls.** All of today's: `capabilities`, `status`, `listStations`, `listLines`, `getCrowding`, `getTimetable`, `renameStations`, `renameLines` (name, letter, color), `renameGroups`, plus the "day" event. The same rights for every mod, so no `asks` line in the file. When building comes, a mod has to ask for it and older mods stay as they are.

**Limits, in `answer`.** One call at a time per mod, the next at least 100 ms after the last answer; over 100 waiting are refused. Names are cut at 80 characters and letters at what the line's own letter box takes (12 if it has no limit): today the bridge takes a name of any length, and it would stay in the save.

**Tests.** `modPage.test.ts`: each of the five kinds of loop gets its check with and without braces, nested too; code without loops comes back unchanged; a syntax error gives its line; a pasted answer with chat around it gives only the page.
One game run on a dev server, opening boxes by importing `modBox.ts`: `listStations` answers; `renameStations` shows on the map and one undo takes it back; an unknown call is refused; an endless loop gives an error and the game goes on; `mod-box.html` opened alone runs nothing; the day event comes once at midnight. Plus the typecheck.

## Production files

- `trainworld/app/public/mod-box.html` (new)
- `trainworld/app/index.html`
- `trainworld/app/src/game/modPage.ts#readPage#stopLoops` (new)
- `trainworld/app/src/game/modPage.test.ts#*` (new)
- `trainworld/app/src/game/modBox.ts#openBox#answer#dayPassed` (new)
- `trainworld/app/src/game/bridge.ts#METHODS`
- `trainworld/app/package.json`
- `trainworld/app/package-lock.json`
- `trainworld/docs/code-map.md`

## Landing 2: the Mods section (about 85 min)

- **`game/mods.ts`** (new): the list `{id, name, page, on}` in localStorage under one key shared by the live game and the beta; add, remove, switch. A write that fails says so and changes nothing. Before boxes open, the names being started are noted; the note is cleared after 10 s or when the page closes. A note still there at the next start switches those mods off.
  Boxes open once a game's network is in the page, never on the start menu.
- **`ui/ModsSection.tsx`** (new), in Settings after Performance: a row per mod with its switch and Remove, then Add a mod, which opens a text box and "Open a file". A new mod starts switched off.
- **`ui/ModPanels.tsx`** (new): one panel per mod that is on, in a column at the map's left edge: name, fold, close (the same as its switch), the frame, and the last error under it. Folding sets the height to zero and never removes the frame, which would restart the mod. F2 hides them. No dragging.
- **Not on phones** and not in a browser without Trusted Types: the section isn't there and no box opens. A phone has no room for panels, and nothing was tried on one.
- Files: `app/src/game/mods.ts` (new), `app/src/ui/ModsSection.tsx` (new), `app/src/ui/ModPanels.tsx` (new), `app/src/ui/SettingsTab.tsx#SettingsTab`, `app/src/main.ts`, `app/src/ui/style-screens.css`, `app/src/i18n/messages/en.json`, `app/src/i18n/context.json`, `docs/ui-windows.md`.
- Done when, in one game run with a screenshot: a pasted page shows up in the list, is switched on, answers, survives a reload, is switched off and removed; a normal game played with it on has no `modded` mark; a mod that kills the page is off after the next start.

## Landing 3: examples and the page for an AI (about 75 min)

- **Three examples**, `app/public/mods/gossip.html`, `cheese.html`, `radio.html`, each under 80 lines. They stand in the list from the start, switched off, with no Remove.
- **`app/public/mods/for-an-ai.txt`** and its button, which copies it. English only. What it holds: the game in five lines; "answer with one HTML file, nothing loaded from elsewhere"; the name goes in `<title>`; every call with a sample answer; units (game seconds, riders per day, meters); what isn't there (internet, localStorage, forms, popups, frames, `document.write`); figures are `null` while trips are being calculated; big networks have thousands of stations, so ask at most once a second; renaming many stations is one undo, many lines one undo each; the theme's color names; two of the examples whole; then "My idea:".
- **`docs/modding.md`** rewritten around these mods, the settings file below them as it is.
- **One check**, a page test that opens the three examples on a saved game: each must draw and report no error, and `for-an-ai.txt` must name every call in `METHODS`. It catches a changed call before players do. Under a minute; it runs only when `bridge.ts`, `modBox.ts`, `mod-box.html` or `mods/` change.
- Files: the four new files in `app/public/mods/`, `app/src/game/mods.ts`, `app/src/ui/ModsSection.tsx`, `app/src/i18n/messages/en.json`, `app/src/i18n/context.json`, `docs/modding.md`, `checks/mod-examples.mjs` (new), `checks/INDEX.md`.
- Changelog: `tools/changelog.py add "added mods: paste in a web page an AI wrote and it can read and rename your network" --area community`.

## What the player will see

Settings gets a Mods section with three mods, all off, and Add a mod. They copy the instructions, tell an AI their idea, paste back the answer and switch it on. A small panel with the mod's name opens on the map. If the mod breaks, its panel shows the error, to paste back to the AI. The game keeps its place on the leaderboards.

## Player text (drafts for Anita)

| Key | Where | Text |
|---|---|---|
| mods.title | Settings heading | Mods |
| mods.add | button | Add a mod |
| mods.addTip | its hover | Mods can read your network, rename things and recolor lines. They can't use the internet |
| mods.paste | empty text box | Paste a mod |
| mods.file | button | Open a file |
| mods.save | button under the box | Add |
| mods.forAi | button | Copy instructions for an AI |
| copyPanel.copied | after it | Copied (reused) |
| mods.remove | hover | Remove {name} |
| mods.removeAsk | question | Remove {name}? |
| mods.removeYes / toolNotes.cancel | buttons | Remove mod / Cancel (reused) |
| mods.none | refusal | No mod in this text |
| newGame.modSize | refusal | The mod file is larger than {size}. (reused) |
| mods.full | refusal | This browser has no room for another mod. |
| mods.syntax | refusal | Line {line} of the code has a mistake: {error} |
| mods.died | under a mod's row | Turned off because the game stopped while this mod was starting |
| mods.close / mods.fold / mods.unfold | panel buttons' hovers | Turn off {name} / Hide {name} / Show {name} |
| mods.copyError | button by an error | Copy error |
| (in the box, English) | error for a stuck loop | this loop never ended, so the game stopped it |

In the examples (English only):
- **Mouse gossip**: "{station} had {n} riders. go say hi" / "everybody is at {station} ({n} riders/day)" / "{line} left {n} mice on the platform. they are writing letters" / "nothing happened today. suspicious"
- **Cheese names**: button "Name every station after a cheese", then "{n} cheeses. undo brings the old names back"
- **Train radio**: "plays a note when a train leaves", a line picker, "Play" and "Stop"

## Not asked for

- The three examples stand in everyone's list, switched off. Is that fine, or should they be only in the guide? I'd put them in the list.
- A broken mod shows its error in its panel, with Copy error. Is that fine? I'd keep it, since pasting it back to the AI is how a mod gets fixed.

## Everything that reads what this changes

- `METHODS`: app/src/game/bridge.ts:816, :819. Owner: `bridge.ts`.
- `bridge`: app/src/game/modded.ts:16, :49; checks/lib/reads.mjs:646. Neither changes.
- The page's policy: app/index.html:43; tools/sharepreview/worker.js:50 removes the whole line from share pages, which open no boxes.
- `moddedWhy`, `markModded`: never touched by a mod from this list.

**Edit time:** no work per edit or preview and no world scan. One small check per game hour while a mod is on. A mod's own `listStations` runs on the page, at most 10 times a second.
**Derived state:** none. An open box follows its switch.

## How it fits with the rest

- **Settings file** (T-3377-plan.md): stays as it is, button hidden. In step 3 it becomes the second kind of mod in this same list; then `ModButton` and `MODS_SHOWN` go.
- **trainsworld.org and other copies:** `trainsworld.bridge` and `trainsworld.markModded` stay on the page, and copies on other sites still mark their games. Userscripts keep working.
- **The downloadable game** (T-3988, not built yet): the box is an ordinary file of the build, so nothing extra. It must be served from an address, not opened as `file://`. Try one stuck mod there once it exists.

## Deletes

None. Nothing is replaced in this step; the follow-up that removes `ModButton` is step 3 of the design.

## Left out, and why

- The internet, other map pictures: decided. Drawing on the map, building, cash: steps 2 and 3.
- A mod's own saved notes: it forgets everything at a reload. The first thing I'd add, as one call.
- A list to browse, links that install a mod: mods start as a file.
- Phones, dragging panels, version numbers, rights per mod: nothing in this step needs them.
- A box on another site for Firefox: a second address to keep running, and it doesn't help WebKit.

Estimate: 80 + 85 + 75 min. The settings file (T-3377, 134 lines added) took its builder 15 min and T-8625 (218 lines) 18 min, before checks; each landing here is about 250-350 lines plus a game run. Builder: Opus for landing 1, where a wrong call is quiet; Sonnet for 2 and 3.

VERDICT: simplest
