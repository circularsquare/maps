# T-5138 A6 plan: who is building, and asking for the turn
2027-01-01, by reading maps master `44c6b7b29`, the built trees t8646, t8650 and turnrule, and `tw-shared-maps` `9a34788`. Both checks and the text pass are worked in. Nothing built or run. Off for players until the server's switch. **Starts when A5's landing 3 is on master** (not built yet), and with it the three trees:
- **t8646**: `saves.turn`, the tables in `clockFollowUpOrder.ts`, and the key `clockWorker.watching`, which the page turns into words. **t8650**: the exported `Confirm` and `Question`, `WithFriends.tsx`. **turnrule**: `decide`'s `shows` and `build`, `checkTurn`'s `TurnNews`, whose `SharedPlayer` lacks `me` (added here), and the lock steps in `T-8659.md`. **Landing 3**: `turnCheck.ts` and the turn sent to the page.
**Invariant: the page shows one note about the turn, worked out by one function from the turn as the worker sends it, the server's news and two facts of its own. Buttons only change what this page wants; the rule (`workers/turn.ts`) decides the rest.** Nothing simpler holds: texts set where things happen would disagree with the rule after a lost answer, a reload or a second tab.
**Calls made here**, each easy to turn round: 1. **With the turn and nobody asking, nothing is shown.** A shared map played alone looks like any other (design, section 3). 2. **Take over asks first** when someone else is building ("owner wins and can kick with a prompt", Anita 12-01). From your own other device, or when nobody is building, it doesn't.
3. **Load newest is a press, and needs no turn.** Watching never loads by itself, as a big map takes minutes. 4. **Keep building hides the request** until that person's request ends and a new one comes, and counts as activity, so the 10 minutes start again. The person asking isn't told no; they see that they asked, and can cancel.
## 1. Where it sits
A note at the top centre of the map, in the stack that holds "There's a new version of the game." (`.map-top-notices`, `main.ts`), in that note's look: accent border, no alarm colour. It sits under any tool bar and covers none. It stays while it is true, and has no close button except where section 2 says so. F2, which hides the interface, hides it too: the stack is missing from that list today (`html.ui-hidden`, `style-screens.css`).
- **One row as a rule**: who is building, with its button. Under it a newer version, with Load newest; above it a failed save or load, until closed. **Phone (600 px wide or less)**: the same note, in the stack's 44 px side margins, so 287 px of a 375 px screen. The words wrap and the buttons drop under them at the right, 34 px high on touch. The tool bar is at the bottom there, so the two don't meet.
- **The top bar's autosave banner** (`SaveNotice`) would say the same sentence a second time while watching, with a Saved games button, since `writable` is false then: it stays away while the note has a row on the turn.
- **A window is open** (Schedule, Line crowding, Advanced fares): it can cover the note. So a request, and losing the turn, also go once through `notice`, which those windows already show in their heading for 7 seconds. In **Saved games** the reason line says the sentence of the note's row on the turn, not in red. Save on the playing card is greyed while watching, with that sentence as its hover: today's would say that autosave stops in another tab.
## 2. What a person sees at each row of A5's rule
The first row that fits, from the top; the last two rows of the table come beside it and hide nothing. So after a failed save Hand over, Keep building, Ask for a turn and Take over stay usable, and a takeover still warns. "Name" is the friend's name, or "someone else" when the server sends none. "Me" is the server's `"me": true`: your own account, elsewhere.

| Rule row, or event | Note | Buttons |
|---|---|---|
| `gone`, `off`, `banned` (a friend) | This game isn't shared with you anymore. With unsent changes, in the same note: Your changes are in your own copy. | close |
| 1, own copy; also an owner who stopped sharing with changes the newest version lacks | Who built here (Name, or me), and that you're in your own copy | close |
| 8, signed out, at once | You're signed out; the part about your changes only if you had the turn | Sign in |
| another account signed in | You're signed in to another account | none: signing back in ends it |
| a friend's page with mods on; older than the save | can't build with mods on; the saves panel's "saved by a newer version" line | none |
| 8, no answer, after A5's wait | Can't reach the server; the part about your changes only if you had the turn | close, until an answer came and the next silence |
| 2, giving back, with something to save | Saving your changes; with `wanted.now`: Name is taking over, or me | none |
| 2, giving back, nothing to save (`save: false`) | row 7's note at once | as row 7 |
| 3, and 5 (`want` just sent) | Loading the newest version | none |
| 4, yours | nothing | |
| 4, and someone asks | Name wants to build | Hand over, Keep building |
| server says `coming` | Waiting for Name, or your other device, to save | Cancel |
| 6, `asked` | You asked Name for a turn | Cancel |
| 7, someone else's turn | Name is building. You're watching. | Take over (owner) or Ask for a turn (friend) |
| 7, me | You're building in another tab or on another device | Take over, no question |
| 7, nobody's turn | Nobody is building | Ask for a turn (works at once, for the owner too) |
| 7 or 6, and not the newest version | a row under it: Name, or me, saved a new version | Load newest |
| last save, or loading the newest version, failed | a row above it: the reason the worker sends | close, for this row only |

- **A tab without the slot's lock** (a second tab of the same game) shows these same rows and buttons. Ask, Take over and Load newest first try the lock. Had: A5's rule goes on, and a turn the closed tab left behind is this tab's. Not had: a 7 second notice says the game is open in another tab. So no press does nothing, and nobody is stuck once the first tab closes. It never takes the lock by itself, or a first tab that reloads would lose its turn to a tab in the background.
- **`turn-used`** only asks again with a new id: the note stays as it was. A refused click keeps A5's 7 second notice at the bottom left, with the note's sentence. Load newest while the turn arrives: one load at a time, as in row 3; if it fails, the old map stays.
## 3. How it is built
- `game/turnNote.ts` (new): `turnNote(turn, news, mine, hidden)` gives rows of `{kind, text, buttons, close}`, pure, with a test over every row above; `turnSentence(...)` is the text of its row on the turn, never the failure's, and is read by the refusal and the saves panel too. `ui/TurnNote.tsx` (new) draws it and holds the prompt for Take over (`Confirm` from `Friends.tsx`, not its danger colour).
- **The turn** is A5's page copy, sent whole by the worker at each change, with two more fields: `doing` (`load`, `save` or none) and `newest` (whether the memory is on the version of the last answer). **The news** (`TurnNews` in `cloud.ts`: `by`, `who`, `wanted`, `savedAt`, each person with `me`) is already on the page's main thread, which sends the checks. "Had the turn" is the rule's `build` in the last turn sent.
- **One new message to the worker**, `turnPress` with `ask`, `stop`, `give`, `keep` or `load`; `free` in `CLOCK_MSG_CLASS` and `MAP_CHANGE`. `ask` (Take over too) sets wanting `asked`; `stop` and `give` set `no`; `keep` restarts the 10 minutes; `load` runs landing 3's load with wanting as it is. Getting the lock follows `T-8659.md`: `adoptShared`, `copyOf(..., true)`, another write id passed as `slot`. The refusal text needs a name: `NotYourTurn` in `issues.ts` calls `turnSentence`. No name goes through the worker.
- **Edit time**: nothing. **Derived state**: none kept; the note is computed from signals. Keep building and close are remembered for the session, by which note and who asked: by name where the friends `id` is empty, as it is between two people who aren't friends, and forgotten once nobody asks. **Goals, track rules**: none touched. **Deletes**: the fixed text of `clockWorker.watching` at its readers on the page: `issues.ts`, and the saved-games reason, which comes through `workerText` in `clockClient.ts`. The worker and its key stay as t8646 has them; the key's words are the sentence without a name.
- **Names: everyone on a shared map sees everyone's** (Anita, 01-01; the server since `9a34788`). A name is still empty for someone blocked, gone or no longer on the map, so the texts without a name stay. The sharing window gets one sentence that says so, under its two lines on what friends get.
## 4. Left out of the first version
One second of nothing before "Loading the newest version": it may flash on opening a shared map. The full date in a hover. Changes to the windows' headings: they show `notice` already. A sound or a mark in the tab's title when someone asks: the 10 minutes do the work. None loses an edit or leaves someone stuck. **Kept against the check**: the own-device wording, as the server sends `me` now and the note would otherwise call you by your own name.
## 5. Every new text (Anita sees this before the switch)
Shared games: friends build in one game, one person at a time. These go in a note at the top centre of the map, or where the table says. {name} is filled in by the game. Last column: when the game has no name to show, or when it's you on another device.

| When | Text | Without a name / you, elsewhere |
|---|---|---|
| Buttons | Take over · Ask for a turn · Hand over · Keep building · Load newest | |
| In the window Share with friends | Everyone you share with sees each other's names. | |
| The owner presses Take over | Take over from {name}? They have 40 seconds to save. | Take over from someone else? They have 40 seconds to save. |
| Someone asks while you build | {name} wants to build. | Someone else wants to build. |
| You asked | You asked {name} for a turn. | You asked for a turn. |
| The owner takes over from you | {name} is taking over. Saving your changes. | Someone else is taking over. Saving your changes. / You're taking over on another device. Saving your changes. |
| You hand over | Saving your changes | |
| The other person's last save is on its way | Waiting for {name} to save | Waiting for someone else to save / Waiting for your other device to save |
| Nobody has the turn (replaces "You're watching. Ask for a turn to build.") | Nobody is building. | |
| You have the turn elsewhere | You're building in another tab or on another device. | |
| You press a button, but another tab has the game | This game is open in another tab. | |
| There is a newer version than the one you see | {name} saved a new version. | Someone else saved a new version. / You saved a new version on another device. |
| You built on another device before this one could save | | You built on another device before your changes here were saved. You're in your own copy now, with these changes. |
| Signed out while building | You're signed out. If someone else builds before you're back, your changes go into your own copy. | |
| While watching: signed out; no connection | You're signed out. / Can't reach the server. | |
| Signed in with another account | You're signed in to another account. | |
| A friend plays with mods | You can't build here with mods on. | |

Reused as they are: the other lines of `T-5138-texts.txt` under "While someone else has the turn" and "When something goes wrong", Sign in, Cancel, the newer version line. One word per thing: **version** is a saved state of a game (**backup** for an earlier one in Saved games, as today), **copy** a separate game, **turn** only in asking for one. Each is one message with `{name}`, never joined from parts, with a `context.json` note; other languages wait for the release batch.
## 6. Landings and proof
**1** (75 min, Opus): the function and its test, the note, every button but Load newest, the lock at a press, signed out, another account, the name in refusals and the saves panel, the top bar's banner, the window's sentence. **2** (45 min, Sonnet): Load newest and the second row; own copy, taken off, no answer and failed saves moved from A5's plain notices into the note. Each is safe alone: without a shared record there is no turn, so no note.
- **Test**: every row of section 2 with a name, without, and with `me`, having had the turn and not; and every `shown` value with every `wanted`, each also with a failed save, so none is without an answer, no failure hides a button and no button offers what the rule would refuse.
- **One run, two browsers**, A5's local server and accounts: b opens while a builds; b asks, a keeps building, b cancels, asks again, a hands over, b builds. a takes over through the prompt; b reads the warning and its last station is in a's map. a on a second device. b in two tabs: the second is told the game is open in another tab, and builds once the first is closed. b signs out, then in as someone else. Screenshots at desktop width and 375 px: watching with two rows, being asked, the prompt, signed out, being asked with Schedule open. `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`. No new standing check, no changelog item until the switch.
VERDICT: simplest
## Production files
- `trainworld/app/src/game/turnNote.ts#*`, `trainworld/app/src/game/turnNote.test.ts#*`, `trainworld/app/src/ui/TurnNote.tsx#*`
- `trainworld/app/src/main.ts`, `trainworld/app/src/ui/TopBar.tsx#SaveNotice`, `trainworld/app/src/ui/WithFriends.tsx#ShareWith`
- `trainworld/app/src/game/turnCheck.ts#*`, `trainworld/app/src/game/issues.ts#TEXT`
- `trainworld/app/src/workers/protocolState.ts`, `trainworld/app/src/workers/cloud.ts#SharedPlayer`
- `trainworld/app/src/workers/clockFollowUpOrder.ts#CLOCK_MSG_CLASS#MAP_CHANGE`
- `trainworld/app/src/workers/clock.worker.ts#handleMessage`, `trainworld/app/src/workers/slots.ts`, `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/ui/SavesPanel.tsx#Saves#SlotActions`, `trainworld/app/src/ui/Friends.tsx#Confirm`
- `trainworld/app/src/ui/style-main.css`, `trainworld/app/src/ui/style-screens.css`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-windows.md`, `trainworld/docs/code-map.md`
## Later landings' files
- 2: `app/src/game/turnNote.ts` and its test, `ui/TurnNote.tsx`, `workers/slots.ts`, `workers/clock.worker.ts`, `en.json`, `context.json`, `docs/ui-windows.md`
