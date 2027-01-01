# T-4074 plan: a lost connection no longer reads as a new version
Plan, 2027-01-01, second version, after notes/T-4074-check1.md. Read in the code; nothing was run, and no request went to the live sites. [E] = estimate.
One landing. A second address and a mirror for Spain are off (the last two sections).
## Rule
**"There's a new version of the game." with Save and reload shows only when the server really has another version. Any other file that didn't arrive is a failed connection: the game says so, says the player can go on, and offers no reload.**
## What is wrong
- When a file of the page fails, `noteStaleBuild` sets `staleBuild` (`game/staleBuild.ts:9`) without asking why, and `ui/NewVersion.tsx` shows the new version notice. It happens the first time in a tab that the player opens the schematic (`diagram/view.ts:1010,1020`), draws a ferry (`ferry/ferryWater.ts:27`), changes the language (`ui/LanguageSelect.tsx:20`) or needs any other late file (`game/staleBuild.ts:33`).
- So a dropped train Wi-Fi, a firewall or a blocked site all say "There's a new version". Save and reload saves, then ends on the browser's error page, and the game can't be opened until the connection is back. In Spain that is the rest of the match.
- `buildChanged()` (`game/staleBuild.ts:16`) already answers the question. It reads the page from the server and compares its script with this tab's. No answer, an error status or a login page all give false. The demand side uses it (`workers/demandClientMemory.ts:242`); the notice doesn't.
## Change
All of it in `ui/NewVersion.tsx`. **`game/staleBuild.ts` is not edited, nor anything else the demand client loads**: its source is part of the key of players' kept trip results (`vite.config.ts`, `demandKey`), and a change would make every game calculate its trips once more. Only `main.ts` imports `NewVersion.tsx`, and message files are left out of the key.
1. A signal in the file, `note`: `null`, `"new"` or `"lost"`.
2. An effect at module level: when `staleBuild` turns true, call `buildChanged()`.
   - True: `note` is `"new"`. `staleBuild` stays true, as today.
   - False, or no answer after 10 s (`buildChanged` has no limit of its own): `note` is `"lost"` and `staleBuild` goes back to false. That way the next file that fails asks again, and the "figures stopped updating" notice, which waits while `staleBuild` is true (`game/figuresStopped.ts`), isn't held back for the rest of the session.
   - A true that comes after the 10 s still turns `"lost"` into `"new"`. `"new"` never turns back.
   - Until there is an answer nothing shows.
3. What shows. `"new"`: today's notice, unchanged. `"lost"`: the same box, role `status`, text A, and a close button (`btn icon`, `Icon.cross`, `modal.close`) in place of the reload button.
4. `"lost"` stays until the player closes it. It doesn't go by itself when the connection is back: the schematic's worker is not started again after its file failed, so a reload is then what cures it, and the text says when.
5. The file's top comment says the rule.
## Player text
| Key | Where | Old | New |
|---|---|---|---|
| A `newVersion.lost` (new) | notice at the map's top centre, a file didn't arrive and there is no other version | There's a new version of the game. [Save and reload] | Part of the game didn't download. The connection to anita.garden failed. You can keep playing, but don't reload the page until it's back. |
| `newVersion.note`, `newVersion.reload` (reused, unchanged) | the same notice, another version found | There's a new version of the game. [Save and reload] | the same |

- It names anita.garden because in Spain everything else still opens: "your connection" alone would read as wrong, and the player would reload.
- **Spain is not named.** "Some internet providers in Spain block it during football matches" is true today, but it means nothing to someone on a train elsewhere, and the court order is reported to end on 2027-06-20. No guess from the time zone.
- The note for A in `i18n/context.json`: where it shows, that "it" is the connection, and that anita.garden is not translated. Translations come with the release's sweep.
- Changelog, one raw item, area bug: "fixed losing your connection sometimes showing \"There's a new version of the game.\""
## Cases
| Case | Shows |
|---|---|
| Offline, bad signal, blocked provider, firewall with an error or login page | A |
| The signal is back before the check | A; its last sentence already holds, and a reload works |
| Tab older than the published game, its files gone | new version, as today |
| The same, but the check gets no answer | A; the next file that fails asks again |
| Demand's own files fail | "Demand stopped", already told apart, unchanged |
| A file gone while a game is starting (HTTP 404, `main.ts:233`) | unchanged |
## Not changed
- The failure screen of a load that never got in ("Failed to load :( Try reloading the page.", with Try again). No game is running there to lose.
- "{name} could not load" and "Terrain could not load": already true, and both try again by themselves.
- The browser's own error page on a first or returning visit: nothing of ours has arrived to speak.
## Checks
- Typecheck, `node trainworld/checks/i18n.mjs`.
- One game run on the tree's own Vite, a throwaway Playwright script in the scratch folder, New York. The game only ever asks the tree's own server.
  1. Once the game is in, abort every request to the page's address and open the schematic for the first time: A, no reload button, trains still run. One picture.
  2. Close A, let requests through, block only one language's message file and pick that language: A again.
  3. Answer the page's address with the same page but another name for its module script, and fail another language's file: the new version notice, with its button.
- The key: `git diff --name-only` holds no file the demand client loads; in `app/src` only `ui/NewVersion.tsx` and the message files.
- No benchmark: nothing is asked while all files arrive.
## Done when
Steps 1 to 3 show what they should, and `docs/ui-panels.md` has the rule beside the "Demand stopped" and "figures stopped updating" notices (about line 1476). Builder: Sonnet, one landing, about 30 lines of code [E]. Goals: none made less true. Left over, not worth a task: starting the schematic's worker again after its file failed.
## Spain: what was looked at and dropped
- **Second address** (play.anita.garden through the account server): the only way a blocked player could open the game. No monthly cost within the server's 1 TB and nothing per publish, but a server deploy, a DNS record, a Google sign-in setting, and the accounts' server carrying the traffic.
- **Mirror**: about 9 GB stored and a second 3.5 GB upload at every publish, for the same result. GitHub Pages and BunnyCDN have been blocked in Spain too.
- **Our own "can't be reached" page** for returning players: needs a service worker (ruled out, DECISIONS.md:527).
- **If it is ever taken up again**: the blocks run on every matchday this season, from shortly before kick-off to the end of the broadcast. The order is reported to end on 2027-06-20 (euronews.com, 2026-09-18). Providers hit: ooni.org/post/2026-laliga-collateral.
## Anita, 2027-01-01
"yeah a lot of peoople hae actually complained. but i agree i dont really wanna go through this effort." So no second address and no mirror. The message in an open tab stands.
## Production files
trainworld/app/src/ui/NewVersion.tsx
trainworld/app/src/i18n/messages/en.json
trainworld/app/src/i18n/context.json
trainworld/docs/ui-panels.md
trainworld/changelog/next.json
