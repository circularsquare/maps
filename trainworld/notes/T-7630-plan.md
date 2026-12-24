# T-7630 plan: a game never runs without intercity trips unless it says so

By reading, 2026-12-24. That J's box was unticked is still a guess (T-7630.md). The files below are the same on r051 and master today.

## Should running out of memory untick the box for every game? No

- The box is the player's setting. `retryDiedLoad` calls `dropMarket`, which writes it to the browser for good, for every game.
  New in 0.5 (3add0b644): 0.4.7.4 only halved the cores.
- The cores retry beside it already does it right: its lower count lasts for the tab, because "what memory is free depends on what
  else is open, and a stale low count would slow the game for good" (`demandClientCores.ts`). The same holds here.
- "Load without intercity trips" and "Play without intercity trips" call `dropMarket` too, so a choice for one load also sticks.

| Where the fallback is kept | Verdict |
|---|---|
| This page only | Any refresh runs out of memory again first, and the next retry can't tell that trips were already off |
| **This tab, for this game** | **Pick.** A refresh stays safe, other games and new tabs keep the player's setting |
| The browser, by slot | Goes stale: one bad evening with many tabs open leaves that game without trips for good |
| The save | A save moves to other computers |
| The setting, plus T-7630.md's two interface fixes | Says more, but every other game still loses its trips |

## Simplest model

**The setting is only ever changed by the player. What this page runs with is one value, fixed when its game starts loading.**

1. `dropMarket()` stops writing the setting. It leaves a mark in sessionStorage: "the next game that loads here runs without
   intercity trips".
2. When a game starts loading, the mark takes that game's slot. A mark naming another slot is dropped.
3. `marketOff()` is true when the setting is off or the mark is for this game. It is worked out once, at that moment, and every
   reader (packs, cache, help, the buttons) keeps calling it. Before a game is picked it follows the setting.
4. "Save and reload" in Settings clears the mark, as the Cores button clears the tab's core limit.

One landing. `game/loading.ts` doesn't import `game/ui.ts` today: `main.ts` calls the new function just before each of its two
`startGameWait` calls, and the slot of a file or new game is filled in where `noteLoadSlot` learns it.

**No loop.** The rule of one retry per load stays (`d.retry`). A game that ran without trips and dies in play still finds the mark
after the reload, so `retryPlan` goes on to less detail, then the out of memory screen, as today. The cost: in each new tab a game that
doesn't fit fails once with trips, then loads without (1 worker), or fails twice and lands on the out of memory screen (more workers:
that retry only cuts cores). The screen has "Play without intercity trips", so it is one click, but today such a game may just load.

**From the check (passed with fixes, T-7630-check.md):**
- `retryPlan(d)` runs before a game is picked, so it reads the tab's mark for `d.slot` itself, never only `marketOff()`. Otherwise a
  game that fell back, loaded and died in play would retry "without intercity trips" again and again.
- `noteLoadSlot` is skipped for test pages and shared networks being viewed: a game without a slot uses up the pending mark for its own
  page, so it can't reach a later game in the tab.

## The settings box, one behavior for on and off
The box shows the setting. When it differs from what the game runs with, the line under it is the Cores row's: "Applies after a reload"
and "Save and reload" (hidden where the Cores button is). It covers ticked, unticked, and ticked while the game fell back.
Changed: ticking in play no longer takes effect at the next edit. Today on and off differ, and off does nothing visible.

## Telling the player, J's state included
**While a game runs without intercity trips on a computer, the bottom of the map says so until the player closes it.** (`RetryNote`)
- It ran out of memory: today's sentence, without the 45 s limit. It comes back at the next load that falls back.
- The setting is off (J, if the guess is right, and anyone who forgot): two sentences the help panel already has. Closing it is
  remembered in the browser. Not for a network opened without trips. Phones keep their own note.
- `RetryNote` is mounted always, not only after a death, and the setting-off note waits for a loaded game with trips. Only the intercity
  note loses its 45 s limit; the cores and detail notes keep it. `help.aIntercity` gets its `setting` value.
- On a computer with 4 GB or less `DeviceNote` could show at the same time: it stays away while `RetryNote` shows.

Not picked: turning the box back on once for everyone on a computer. It frees J without a word, but nothing stored tells an automatic
off from a chosen one. A player who chose it for memory could run out twice and land on the out of memory screen.

## Strings

| Where | Text | |
|---|---|---|
| Settings, under the box | "Applies after a reload", "Save and reload" | reused (`settingsTab.coresReload`, `coresReloadButton`) |
| Note, ran out of memory | "This game ran out of memory, so it loaded again without intercity trips." | reused, unchanged |
| Note, setting off | "There are no intercity riders" and, on its own line, "Turn on Calculate intercity trips in Settings. It uses more memory." | reused (`help.qIntercity`, `help.aIntercity`) |
| Master only: note, ran out | old, as above -> "This game ran out of memory, so it loaded again without intercity trips. To try with them again, press Save and reload in Settings." | new, for Anita |

## Hotfix on 0.5.1, or master only
- **Hotfix:** everything above except the new sentence. No new text to translate, no trip figures or save format touched.
- **Master only:** the new sentence; the same rule for "Calculate trips in less detail", which the retry also writes for good (a few
  percent of riders, no lost income); the help entry's answer when the game fell back but the box is ticked.

## Checks

`oomRetry.test.ts`: after a death on 1 worker the setting is still on and `marketOff()` is true for that slot; false for another slot;
a second death in play, after the game had loaded, goes to less detail; a retry that dies gets the screen; after the mark is cleared trips are on.
Commands: `npm run test:ts --prefix trainworld/app src/game/oomRetry.test.ts`, `npm run check --prefix trainworld/app`,
`node trainworld/checks/gates.mjs --change fix`. Docs: the two passages on this setting and the notes in docs/ui-panels.md.
One game run, one small game: untick, tick, and fall back, each showing the line and coming back with trips after the button.

## Production files
trainworld/app/src/game/ui.ts
trainworld/app/src/game/loading.ts
trainworld/app/src/game/oomRetry.ts
trainworld/app/src/main.ts
trainworld/app/src/ui/RetryNote.tsx
trainworld/app/src/ui/DeviceNote.tsx
trainworld/app/src/ui/SettingsTab.tsx
