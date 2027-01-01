# T-3377: paste in a mod and turn it on. Landing 3, three examples and the page for an AI

**After the check:** `landing-checks.mjs` holds the trigger of `mod-examples.mjs`, and `checks/INDEX.md` comes from `tools/checks_index.py`. The three examples in everyone's list are shown to Anita with a picture before this landing goes on for players.

Written 2027-01-01. After landing 2 (T-8724-plan.md).

**Model.** The examples and the instructions are plain files of the build. *Invariant: every call in `METHODS` is in the instructions, and every example runs.* One check holds both.
Track rule rows: none. Goals: none further away.

## What to build (about 75 min)

1. **Three examples**, each under 80 lines. They stand in everyone's list from the start, switched off, with no Remove (orchestrator's call). `mods.ts` keeps only whether each is on; the page is read from its file, so an update reaches everyone.
   - **Mouse gossip** (`gossip.html`): each day, a few lines about the loneliest station, the busiest one and the line that left the most riders behind.
   - **Cheese names** (`cheese.html`): a button that names every station after a cheese, in one edit.
   - **Train radio** (`radio.html`): a line picker, and a note each time a train leaves, from the line's timetable.
2. **`for-an-ai.txt`** and its button in the Mods section, which copies it. English only. It holds:
   - the game in five lines, then "answer with one HTML file, nothing loaded from elsewhere", and the name goes in `<title>`;
   - every call with a sample answer, and `game.on("day", fn)`;
   - units: game seconds, riders per day, meters;
   - what isn't there: internet, localStorage, forms, popups, frames, `link` tags, `document.write`, `DOMParser`;
   - figures are `null` while trips are being calculated;
   - big networks have thousands of stations, so ask at most once a second;
   - renaming many stations is one undo, renaming many lines is one undo each;
   - the theme's color names, two of the examples whole, then "My idea:".
3. **`docs/modding.md`** rewritten around these mods. The headings "Mods that are a web page" and "The settings file" stay, since tests cite them.
4. **One check, `mod-examples.mjs`**: opens the three examples on the typical player save; each must draw and report no error; `for-an-ai.txt` must name every call in `METHODS`. It catches a changed call before players do. Aim: under a minute. It runs only when `bridge.ts`, `modBox.ts`, `mod-box.html` or `mods/` change; time it and say so in the report.

**What each control copies:** the examples' rows are landing 2's rows without Remove; "Copy instructions for an AI" copies `CopyLink` (ui/Community.tsx) with `copyPanel.copied`. The text is fetched when the section opens, so the copy happens inside the click, as Safari needs.

## Production files

- `trainworld/checks/landing-checks.mjs`
- `trainworld/app/public/mods/gossip.html` (new)
- `trainworld/app/public/mods/cheese.html` (new)
- `trainworld/app/public/mods/radio.html` (new)
- `trainworld/app/public/mods/for-an-ai.txt` (new)
- `trainworld/app/src/game/mods.ts#*`
- `trainworld/app/src/ui/ModsSection.tsx#*`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/modding.md`
- `trainworld/checks/mod-examples.mjs` (new)
- `trainworld/checks/INDEX.md`

## Done when

The check passes, its time is in the report, and one screenshot shows the three panels open. By hand once: the copied text is pasted to an AI with one idea, and what comes back runs as it is. Typecheck and i18n check. No benchmarks.
Changelog: `tools/changelog.py add "added mods: paste in a web page an AI wrote and it can read and rename your network" --area community`.

## What the player will see

Three mods in the list, switched off, and a button that copies instructions for an AI. They add their idea at the end, send it to an AI, and paste back the answer.

## Player text (drafts for Anita)

| Key | Where | Text |
|---|---|---|
| mods.forAi | button | Copy instructions for an AI |
| copyPanel.copied | after it | Copied (reused) |
| (Mouse gossip, English) | | {station} had {n} riders. go say hi |
| | | everybody is at {station} ({n} riders/day) |
| | | {line} left {n} mice on the platform. they are writing letters |
| | | nothing happened today. suspicious |
| (Cheese names, English) | button | Name every station after a cheese |
| | after it | {n} cheeses. undo brings the old names back |
| (Train radio, English) | | plays a note when a train leaves |
| | buttons | Play / Stop |

**Not asked for:** the examples standing in everyone's list. The orchestrator has settled it.
**Readers:** `METHODS` is now also read by the check. The rest is new.
**Edit time:** none. **Derived state:** none; the instructions are written by hand and the check holds them to `METHODS`.

## Deletes

None. Nothing is replaced.

## Left out, and why

Translations of the examples and the instructions: an AI reads English, and the examples are there to be copied from.

Estimate 75 min. Builder: Sonnet.

VERDICT: simplest
