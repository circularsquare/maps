# T-3377: paste in a mod and turn it on. Landing 1, the locked box

**After the second check (01-01, T-3377-mods-check2.md: pass with fixes):** the builder copies `ways.mjs` and `servers.mjs` into its own scratch folder and runs them there; the closed block before the mod also captures `performance.now`, `postMessage`, `Map` and `Promise` for the loop check and `game`. After the build an Opus review tries to break out of the box.

Written 2027-01-01, second version after the check (T-3377-mods-check.md). Step 1 of section 4 of T-3377-design.md, in three landings:
this one, then the Mods section (T-8724-plan.md), then three examples and the page for an AI (T-8725-plan.md). 0.6 is out, so none of them waits for it.
This landing shows a player nothing. `acorn` 8.19.2 is installed (Anita's yes 01-01).

**Model.** A mod is one web page kept as text in the browser. While its switch is on, the page sits in a locked frame and can only
post messages; the game answers a fixed list of calls. *Invariant: everything a mod gets or changes passes through one function, `answer`.*
Nothing goes into the save except ordinary renames and colors, so a game opens the same with or without its mods.
**Why nothing simpler works.** Running the text in the game's page gives it the sign-in. Putting it in the frame's `srcdoc` runs nothing: the
page's script rule is inherited (tried). So the frame needs one small page of its own, `mod-box.html`.

Track rule rows: none added, none removed. Goals: none further away; no edit is refused or rolled back.

## What was tried

Chrome 159, Firefox 151 with site isolation on, and WebKit 26.5, which is Playwright's Windows build and not Safari itself. **No phone, no real Safari.**
Pages and outputs: `artifacts/trainworld/scratch/modsplan/`. The box to copy is `box2.html` there.

**A loop that never ends** (`trial.mjs`, `stuck.mjs`, `guarded.mjs`, `scripts.mjs`)

| | Chrome | Firefox | WebKit |
|---|---|---|---|
| Box from the game's own address | game keeps running | **game frozen** | **game frozen** |
| Box from another site | keeps running | keeps running | **frozen** |
| A check inside every loop | no pause, mod goes on | 2 s pause, then fine | 2 s pause, then fine |

- In Chrome all boxes share one process. Removing the stuck one doesn't end its loop: a core stays busy and no mod starts until the page reloads (waited 30 s). So a watchdog that removes the box isn't enough, and neither is another origin.
- **What works everywhere: the game puts a check into each loop before running the mod.** The check sends the box a message and throws an error if it hasn't come back after 2 s. Loops that wait ran on untouched. 30 million empty turns took 0.20-0.27 s instead of 0.08-0.10 s.
- Not caught: loops in `onclick="..."` text, slow regular expressions, running out of memory. Landing 2 switches off a mod that was starting when the page stopped.

**The box moving itself** (script, `meta refresh`, link, blob or data page): it got out in all three with today's page. With `frame-src` on the game's page no request arrived in any of the three.

**WebRTC.** With today's page it connected in Chrome and made an offer in Firefox (no real connection tried there, which could open a Windows firewall question). This WebKit has none, so nothing is known for Safari. The box deletes its names, so what matters is whether a mod can make a frame inside the box that runs script, which brings them back. `webrtc 'block'` did nothing.

**Forty ways to a real frame or link tag** (`ways.mjs`, outputs `ways-*.txt`), each in a box of its own:

| | No tag rules (control) | First trial's rules | New rules |
|---|---|---|---|
| Ways that ran script in a frame | Chrome 26, Firefox 28, WebKit 25 | **2 in each** | none |
| Ways that made a frame or link, without script | the rest that work | 9 more in Chrome and Firefox, 7 in WebKit | none |

- **Neon's find is real:** `document.implementation.createDocument` made a frame and a link tag past the first rules in all three. The frame ran nothing, since Trusted Types refuses `srcdoc` on it by every way tried (property, attribute, attribute node, moved attribute, its value) and a `javascript:` address didn't run. The link did open a connection to another site in Chrome.
- **Two worse ones:** a mod that replaces `RegExp.prototype.exec` or `.test` switched the first rules off, and WebRTC was back in Chrome and Firefox. Replacing `Function.prototype.call` handed it the browser's own `createElement`.
- Also past the first rules: `adoptNode`, `importNode` and `cloneNode` on such a document, `new Document()`, and a custom element that extends the frame or link tag (Chrome and Firefox).
- Stopped already: `setHTMLUnsafe`, `setHTML`, `parseHTMLUnsafe`, shadow roots, templates, `foreignObject`, ranges, a name with a prefix.
- Four of the forty (`insertHTML`, XHR, a name that changes when read twice, a replaced array iterator) never worked in the control either, so they show nothing.

**Also refused by the new box in all three** (`new-*.txt`): fetch, beacon, pictures, styles and scripts from other sites, web sockets, workers, popups, forms, moving the game's tab, reading the game's storage.

**Call it "closed for what was tried", never "can't get out".** New browsers add new ways; the list in `ways.mjs` is the one to run again.

**Still open in Chrome:** when a mod moves itself by link, script or refresh, Chrome looks up the other site's name and may connect before refusing. No request is sent, but the name itself can carry text, and how often a mod could repeat it wasn't measured. A page can't stop it. I'd accept it: a mod knows only the network it was shown, and nothing of the sign-in. Firefox and WebKit made no connection, but their name lookups weren't watched.

## What to build (about 85 min)

1. **`app/public/mod-box.html`** (new, about 50 lines, from `box2.html`). Its policy: nothing from outside; inline script and style; pictures, fonts and sound from `data:` and `blob:`; `worker-src 'none'`; `frame-src 'none'`; Trusted Types required. Its script, in order:
   - stops unless `self.origin` is `"null"` and the browser has Trusted Types. So the page opened alone, or framed without the lock, runs nothing (tried in all three);
   - keeps its own copies of what its rules use and freezes `RegExp.prototype` and `String.prototype.replace`, before a mod can replace them;
   - deletes the WebRTC names, `DOMParser`, `XSLTProcessor`, `createDocument`, `createHTMLDocument`, `document.open`, `write`, `execCommand` and every `set...HTML` or `parse...HTML`;
   - gives a mod no links: nothing it makes can carry an address the browser opens, since a ctrl or middle click on a link opens a tab on any site whatever the lock says. `a`, `area` and `math` are refused like the frames, only HTML and SVG tags can be made, XML documents can't, nothing can be dragged, and nothing is pasted or dropped into an editable block;
   - has no way to move a page, its own or the game's: nothing callable is left on `History` and `Navigation`, and `frame-src` lets the frame hold only `mod-box.html` (`location` itself can't be taken away);
   - isn't there while the player is at their account: a frame can take the keyboard at any time, so `openBox` takes every mod's frame away while the account panel is open (`accountOpen`), the one place with password and email boxes, and starts the mod afresh after it. `inert`, `visibility` and `display: none` don't hold in every browser. Ordinary boxes, a station's name for one, stay as they are;
   - **where the hunt ends:** the box holds against everything a mod can do by itself and everything one ordinary click, key or scroll in the game can set off, with one exception a page can't close: Chrome looks up a site's name when a mod moves its own frame there, before refusing, and the name can carry text ("Still open in Chrome" above). What a player carries out by hand on purpose (reads a text and types it, copies and pastes it, right clicks a picture and opens it) is accepted: it can hold only the design of the open game, never the account, other saves or the leaderboard. Accepted too: extra steps in the tab's history, WebKit's "Script error." without a line, and a stuck loop holding the game for 2 seconds in Firefox and WebKit;
   - makes the one Trusted Types rule: frame, object, embed, link, `a`, `area` and `math` tags become unknown tags; `srcdoc`, script addresses and `javascript:` addresses are refused. The mod can't ask the rule for a trusted text itself;
   - lets `createElement` and `createElementNS` refuse the same tags, and custom elements no longer extend one;
   - defines `game` and the loop check, takes the first message from its parent, writes the mod's page, then reports errors, refused promises and files that didn't load. It listens to its parent only: another mod's box can post to it too.
2. **The game page's `frame-src`**: `mod-box.html` and `https://accounts.google.com/gsi/`, added by `openBox` with the first mod (`'self'` in `index.html` would let a mod open the game itself in its frame). Google's sign-in button must still draw.
3. **`game/modPage.ts`** (new). `readPage(text)` takes the page out of a pasted AI answer (between the three-backtick lines, if any), its name from `<title>`, at most 200 KB. `stopLoops(code, module)` puts the check in every loop; a syntax error comes back with its line.
   **Which script blocks:** no type, `module`, or a type with "javascript" or "ecmascript" in it. Modules are read as modules. Any other type (JSON, templates) is left as it is, since the browser doesn't run it. Import maps and imports from outside or from `data:` did nothing when tried; a script from outside doesn't load, and the error says which one.
   `acorn` loads only when a mod is switched on.
4. **`game/modBox.ts`** (new). `openBox(mod, host)` makes the frame (`sandbox="allow-scripts"`, nothing else) and returns a close function. `answer` takes messages only from that frame, checks the call with `METHODS.includes`, runs it, and sends back the value or the error's text. `dayPassed` watches the clock's hour and tells open boxes when the day goes up in the same game.
5. **`game/bridge.ts`**: `METHODS` is exported, so there is one list.

**Messages.** To the game: `{id, call, arg}`, `{error, line}`. `arg` is JSON text, or left out: a message can carry objects that are small to send and endless to read, and text can't. To the mod: first `{page, calls, look}` (look: the theme's colors and font), then `{id, value}` or `{id, error}`, and `{event: "day", day}`. The author sees only `await game.listStations({...})` and `game.on("day", fn)`.

**Calls.** All of today's: `capabilities`, `status`, `listStations`, `listLines`, `getCrowding`, `getTimetable`, `renameStations`, `renameLines` (name, letter, color), `renameGroups`, plus the "day" event. Every mod has the same rights. When building comes, a mod has to ask for it.

**Limits, in `answer`.** One call at a time per mod, the next at least 100 ms after the last answer; over 100 waiting are refused. A `call` that isn't text is ignored, an `arg` that isn't JSON text of at most 1 MB is refused. A call is for the game open when it came: its edits carry that game's stamp, and none is sent once the mod is off or another game is opened. Names are cut at 80 characters, letters at what the line's own letter box takes (12 if it has no limit). Today the bridge takes a name of any length, and it would stay in the save.

**`acorn`** (MIT, no dependencies, 56 KB compressed): the orchestrator installs it and owns `app/package.json` and `app/package-lock.json`; the builder leaves both alone.

## Production files

- `trainworld/app/public/mod-box.html` (new)
- `trainworld/app/src/game/modPage.ts#readPage#stopLoops` (new)
- `trainworld/app/src/game/modPage.test.ts#*` (new)
- `trainworld/app/src/game/modBox.ts#openBox#answer#dayPassed` (new)
- `trainworld/app/src/game/bridge.ts#METHODS`
- `trainworld/docs/modding.md`
- `trainworld/docs/code-map.md`

`modding.md`: a new heading **"Mods that are a web page"** with the rules of 3 above and the limits; the new test's first comment cites it.

## Done when

- `modPage.test.ts` shows: each of the five kinds of loop gets its check, with and without braces and nested; code without loops comes back unchanged; a module with `import` and top-level `await` is read; a JSON block is left alone; a syntax error gives its line; a pasted answer with chat around it gives only the page.
- One game run on a dev server, boxes opened by importing `modBox.ts`: `listStations` answers; `renameStations` shows on the map and one undo takes it back; an unknown call and `toString` are refused; an endless loop gives an error and the game goes on; `mod-box.html` opened alone runs nothing; the day event comes once at midnight.
- `ways.mjs`, copied with `servers.mjs` into your own scratch folder and run there, with the built `mod-box.html` in place of `box2.html`, in all three browsers: no way makes a frame or a link. It is a scratch script and stays one.
- The typecheck. No benchmarks.

## Everything that reads what this changes

- `METHODS`: app/src/game/bridge.ts:816, :819. Owner: `bridge.ts`.
- `bridge`: app/src/game/modded.ts:16, :49; checks/lib/reads.mjs:646. Neither changes.
- The page's policy: app/index.html:43; tools/sharepreview/worker.js:50 removes the line from share pages, which open no boxes.
- `moddedWhy`, `markModded`: never touched by these mods, so the game stays on the leaderboards (Anita, 01-01).

**Edit time:** no work per edit or preview, no world scan. One small check per game hour while a mod is on.
**Derived state:** none.
**What the player will see:** nothing yet.
**Not asked for:** nothing.

## How it fits with the rest

- **Settings file** (T-3377-plan.md): stays as it is, button hidden. In step 3 of the design it becomes the second kind of mod in the same list.
- **trainsworld.org and other copies:** `trainsworld.bridge` and `trainsworld.markModded` stay on the page, and copies on other sites still mark their games. Userscripts keep working.
- **The downloadable game** (T-3988, not built): the box is an ordinary file of the build. It must be served from an address, not opened as `file://`.

## Deletes

None. Nothing is replaced. `ModButton` and `MODS_SHOWN` go with step 3 of the design.

## Left out, and why

The internet and other map pictures (decided); drawing on the map, building and cash (later steps); a box on another site for Firefox (a second address to keep running, no help in WebKit); rights per mod (nothing here needs them).

Estimate 85 min. Builder: Opus, since a wrong call here is quiet.

VERDICT: simplest
