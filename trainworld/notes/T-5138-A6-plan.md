# T-5138 A6 plan: who is building, and asking for the turn
2027-01-01, by reading maps master `d55a36feb`, the trees t8646 (gate), t8650 (sharing window) and turnrule (the rule), and `tw-shared-maps` `2b16623`. Nothing built or run. Comes after A5's landing 3, which sends the page its turn. Off for players until the server's switch.
**Invariant: the page shows one note about the turn, worked out by one function from the turn as the worker sends it, the server's news and two facts of its own. Buttons only change what this page wants; the rule (`workers/turn.ts`) decides the rest.** Nothing simpler holds: texts set where things happen would disagree with the rule after a lost answer, a reload or a second tab.
**Calls made here**, each easy to turn round: 1. **With the turn and nobody asking, nothing is shown.** A shared map played alone looks like any other (design, section 3). 2. **Take over asks first** when someone else is building ("owner wins and can kick with a prompt", Anita 12-01). From your own other device, or when nobody is building, it doesn't.
3. **Load it is a press, and needs no turn.** Watching never loads by itself, as a big map takes minutes. 4. **Keep building hides the request** until that person's request ends and a new one comes, and counts as activity, so the 10 minutes start again. The person asking isn't told no; they see that they asked, and can cancel.
## 1. Where it sits
A note at the top centre of the map, in the stack that holds "There's a new version of the game." (`.map-top-notices`, `main.ts`), in that note's look: accent border, no alarm colour. It sits under any tool bar and covers none. It stays while it is true, and has no close button except where section 2 says so. The bottom left holds 7 second notices and can't keep a button; the status tag belongs to trips and loading, and on a phone hangs under the sky picture; the saves panel is closed while playing.
- **Two rows at most**: who is building, with its button; under it a newer version, with Load it. **Phone (600 px wide or less)**: the same note, at most the map's width minus 20 px. The words wrap and the buttons drop under them at the right, 34 px high on touch. The tool bar is at the bottom there, so the two don't meet. At 375 px the longest note may take 3 lines of words and a row of buttons.
- **A window is open** (Schedule, Line crowding, Advanced fares): it can cover the note. So a request, and losing the turn, also go once through `notice`, which those windows show in their heading for 7 seconds. In **Saved games** the playing card's reason line says the same sentence as the note's first row, in place of "Someone else is building." for everyone.
## 2. What a person sees at each row of A5's rule
"Name" is the friend's name, "someone else" when the server sends none, and the own-device wording when the server says it is you (section 4).

| Rule row, or event | Note | Buttons |
|---|---|---|
| 1, own copy | Who built here, and that you're in your own copy (A5's text) | close |
| 2, giving back, pressed or idle | Saving your changes | |
| 2, giving back, `wanted.now` | Name is taking over. Your changes are being saved. | |
| 3, loading the newest | Loading the newest version | |
| 4, yours | nothing | |
| 4, and someone asks | Name wants to build. | Hand over, Keep building |
| 5, `want` just sent | nothing in the first second (usual when opening a map), then Loading the newest version | |
| server says `coming` | Waiting for Name to save | Cancel |
| 6, `asked` | You asked Name for a turn | Cancel |
| 7, someone else's turn | Name is building. You're watching. | Take over (owner) or Ask for a turn (friend) |
| 7, my other device's turn | You're building on another device. | Take over |
| 7, nobody's turn | Nobody is building. | Ask for a turn (works at once, for the owner too) |
| 7 or 6, and not the newest version | second row: Name saved new changes | Load it |
| this tab hasn't the slot's lock | You're building in another tab. | none: this tab can't take it |
| 8, no answer, after A5's wait | Can't reach the server (A5's text) | close, until an answer came and the next silence |
| 8, signed out | You're signed out (new), at once | Sign in |
| `gone`, `off`, `banned` | This game isn't shared with you anymore (A5's text); the owner sees nothing | close |
| a friend's page with mods on; older than the save | You can't build here with mods on.; the saves panel's "saved by a newer version" line | none |
| last save, or the newest version, failed | the reason the worker sends | close |

A refused click keeps A5's 7 second notice at the bottom left, with the same sentence as the note, from the same function. Load it while the turn arrives: one load at a time, as in row 3. It fails as row 3 does: old map stays, reason shown. Two tabs, one with the turn: the other's note changes at its next check, up to 20 s later. Accepted.
## 3. How it is built
- `game/turnNote.ts` (new): `turnNote(turn, news, mine, hidden)` gives `{rows: [{text, buttons}], close}`, pure, with a test over every row above; `turnSentence(...)` is its first row's text and is read by the refusal and the saves panel too. `ui/TurnNote.tsx` (new) draws it and holds the prompt for Take over (`Confirm` from `Friends.tsx`, not its danger colour).
- **The turn** is A5's page copy, sent whole by the worker at each change. It needs two fields beside `shown`: `doing` (`load`, `save` or none) and `locked`. **The news** (`TurnNews` in `cloud.ts`: `by`, `who`, `wanted`, `savedAt`) is already on the page's main thread, which sends the checks.
- **One new message to the worker**, `turnPress` with `ask`, `stop`, `give`, `keep` or `load`; `free` in `CLOCK_MSG_CLASS` and `MAP_CHANGE`. `ask` sets wanting `asked`; `stop` and `give` set `no`; `keep` restarts the 10 minutes; `load` runs landing 3's load with wanting as it is. The refusal text needs a name: `NotYourTurn` in `issues.ts` calls `turnSentence`. No name goes through the worker.
- **Edit time**: nothing. **Derived state**: none kept; the note is computed from signals. Keep building and close are remembered for the session, by who asked and by which note. **Goals, track rules**: none touched, no rows. **Deletes**: the fixed text behind `clockWorker.watching` at its two readers (`issues.ts`, `BLOCK_REASON` in `slots.ts`); the key stays as the sentence without a name.
## 4. The two open points, and names
- **Your own other device**: the page can't tell. It doesn't know its own friends id, and two people can have one name. The server says it: `"me": true` on `who`, `by` and `wanted.who` when that account is the caller, about 3 lines in `turnPerson` with a test. Until it is there the note shows your own name, which is odd but true, so the game's part doesn't wait for it.
- **Signed out** is known on the page (no session), so it is its own row with its own text and Sign in, at once and not after 3 minutes. Signing in under another account is A5's case: the slot is someone else's, and the map is watched.
- **Names of friends' friends, open with Anita (a-2027-01-01-8).** The server sends an empty name today, which is her pick if she says **no**: "someone else" everywhere, nothing to change. If **yes**: `turnPerson` gives every name on the map (one condition and its test), the sharing window gets a sentence that everyone in the game sees each other's names, and nothing here changes. The texts without a name stay either way, for an account since deleted.
## 5. Texts (drafts; a text pass, then she sees them before the switch)
Reused: every line of `T-5138-texts.txt` under "While someone else has the turn" and "When something goes wrong" except "You're watching. Ask for a turn to build."; Sign in; Cancel; the newer version line. That exception goes: with the button beside it, the note says "Nobody is building.", and the refusal says the same.

| Where | New text |
|---|---|
| Buttons | Take over / Ask for a turn / Hand over / Keep building / Load it |
| Prompt at Take over | Take over from {name}? They have 40 seconds to save. / Take over from someone else? They have 40 seconds to save. |
| Someone asks | {name} wants to build. / Someone else wants to build. |
| You asked | You asked {name} for a turn / You asked for a turn |
| Taking over from you; giving it back | {name} is taking over. Your changes are being saved. / Someone else is taking over. Your changes are being saved. / Your other device is taking over. Your changes are being saved. / Saving your changes |
| Waiting for them; nobody's turn | Waiting for {name} to save / Waiting for someone else to save / Waiting for your other device to save / Nobody is building. |
| A newer version | {name} saved new changes / Someone else saved new changes / You saved new changes on another device |
| Your other device; your other tab | You're building on another device. / You're building in another tab. |
| Signed out | You're signed out. If someone else builds before you're back, your changes go into your own copy. |
| Mods on | You can't build here with mods on. |

No hovers, except the full date on "saved new changes". Names are `{name}` in one message per sentence, never joined from parts. `context.json` notes for each; other languages wait for the release batch.
## 6. Landings and proof
**1** (75 min, Opus): the function and its test, the note, Ask, Take over with its prompt, Hand over, Keep building, Cancel, signed out, the name in refusals and the saves panel. **2** (50 min, Sonnet): Load it and the second row; own copy, taken off, no answer and failed saves moved from A5's plain notices into the note; windows' headings. Each is safe alone: without a shared record there is no turn, so no note. The 3 server lines are a task of their own, for the server's builder.
- **Test**: every row of section 2 with a name, without, and with `me`; and every `shown` value with every `wanted`, so none is without an answer and no button offers what the rule would refuse.
- **One run, two browsers**, A5's local server and accounts: b opens while a builds; b asks, a keeps building, b cancels, asks again, a hands over, b builds. a takes over through the prompt; b reads the warning and its last station is in a's map. a on a second device. b signs out. Screenshots at desktop width and 375 px of: watching with two rows, being asked, the prompt, signed out, and being asked with Schedule open. `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`. No new standing check, no changelog item until the switch.
**What the player will see**: nothing until the switch. **Not asked for**: a sound or a mark in the tab's title when someone asks while the game is in another tab. Without it the 10 minutes do the work. Left out.
VERDICT: simplest
## Production files
- `trainworld/app/src/game/turnNote.ts#*`
- `trainworld/app/src/game/turnNote.test.ts#*`
- `trainworld/app/src/ui/TurnNote.tsx#*`
- `trainworld/app/src/main.ts`
- `trainworld/app/src/game/turnCheck.ts#*`
- `trainworld/app/src/game/issues.ts#TEXT`
- `trainworld/app/src/workers/protocolState.ts`
- `trainworld/app/src/workers/clockFollowUpOrder.ts#CLOCK_MSG_CLASS#MAP_CHANGE`
- `trainworld/app/src/workers/clock.worker.ts#handleMessage`
- `trainworld/app/src/workers/slots.ts#BLOCK_REASON`
- `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/ui/SavesPanel.tsx#SavesPanel`
- `trainworld/app/src/ui/Friends.tsx#Confirm`
- `trainworld/app/src/ui/style-main.css`
- `trainworld/app/src/ui/style-screens.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-windows.md`
- `trainworld/docs/code-map.md`
## Later landings' files
- 2: `app/src/game/turnNote.ts` and its test, `ui/TurnNote.tsx`, `ui/WindowNotice.tsx`, `workers/slots.ts`, `workers/clock.worker.ts`, `en.json`, `context.json`, `docs/ui-windows.md`
- Server: `shonei-server-shared/trainworld_turn.go#turnPerson`, `trainworld_shared.go#twSharedPerson`, `trainworld_turn_test.go`, `docs/trainworld-api.md`
