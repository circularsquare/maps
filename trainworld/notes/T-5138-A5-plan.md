# T-5138 A5 plan: taking turns, in the game
2027-01-01, by reading maps master `26b69b04e` and `tw-shared-maps` `1171fe8` plus its uncommitted lists step. Nothing built or run. Off until Anita says: the server's switch stays off until A5 to A7 are in a release.
**Invariant: a page changes a shared map only while it has the turn, on the newest version. A change that isn't on the server when the turn is gone becomes a game of that player's own, at once, before anything replaces it.**
One worker variable (`saves.turn`) says what the turn is to this page; the edit gate, autosave, upload and the page's texts all read it. Nothing simpler holds: the turn alone lets a page save over a version it never loaded, the version number alone lets edits pile up with nowhere to go.
**Three calls that differ from earlier papers** (each easy to turn round)
1. After losing the turn with unsent changes, the player stays in their own copy, told so; the shared map is opened again from Saved games. A2's plan had them see the other's version at once. Staying needs no reload (minutes on a big map) and the work never leaves the screen.
2. Without a connection a player may go on building, also right after opening. An owner alone with the map on a train can play; the worst case is an own copy.
3. A4's plan says A5 takes the condition out of `sharingOn`. It stays until the last of A5 to A7 lands: without A6 nobody can ask for a turn, without A7 a friend's own copy could rank.
## 1. The states
`mine`: build. `coming`: the first answer, the 40 s or the newest version is on its way; no building. `asked`: watching, and `want` goes every 5 s. `watching`: no building. `unsure`: this page had the turn, or has just opened the map, and the server doesn't answer; build, with a notice.
**Same** = the server's `rev` is the memory's, or its `upload` is the id this page sent last (then the memory takes that `rev`). **Unsent** = a player's change the server hasn't confirmed; the clock alone isn't one.

| Event | From | To | Uploaded | Kept on this computer |
|---|---|---|---|---|
| Map opened | - | `coming`, a plain check | nothing | slot as it was |
| My ordinary game turns out to be shared (in the list, after sharing it here, or a save answered `elsewhere`) | - | `coming`, a check; the slot gets its shared record, unsent if today's rules call it changed here | nothing | slot |
| First check not answered in 20 s | coming | `unsure` if the slot opened, else the slot's own failure | nothing | slot |
| Answer `free`, and same or nothing unsent: the map just opened, or this page had the turn and is visible or has something unsent | coming, mine, unsure | `coming`, sends `want` | nothing | slot |
| Answer `taken`, never had the turn | coming | `watching` (opening takes no turn from anyone, one's own other device included) | nothing | slot |
| Answer `yours`, same | any | `mine` | unsent changes | slot |
| Answer `yours`, not same, nothing unsent | any | `coming`, load the newest, then `mine` | nothing | the slot's old bytes as its `pull` backup |
| Answer `yours`, not same, unsent | any | own copy; `done` | the own copy, as a new game | both |
| Answer `taken`, or `free` and not covered above | mine, unsure | nothing unsent: `watching`. Unsent: own copy | the own copy | both |
| Answer `coming` / `asked` | coming, asked | the same | nothing | slot |
| Player asks (A6's button) | watching | `coming` or `asked`, as the answer says | nothing | slot |
| Player stops asking | asked | `watching`, sends `done` | nothing | slot |
| Hand over: pressed; `wanted.now`; or someone asks and the last change is 10 minutes old | mine | gate shut at once, then `watching` once the save is in | everything, clock included, with `done` in that save; nothing new: `done` in a check | slot |
| That save gets no answer | mine, gate shut | tries again until a check says whose turn it is; then the rows above | | slot, unsent |
| That save is refused as too big, full, daily, newer or damaged | mine | asked nicely: gate opens, `mine`, the reason as today. `wanted.now`: as `taken` when the 40 s end | nothing | slot |
| Save answered `elsewhere` | mine, unsure | as `taken` | | |
| Save answered `moved`, own `upload` / another | mine | takes the number and sends again / as `yours`, not same | | |
| Save answered `marked` (friend) | mine | own copy; `done` | own copy | both |
| 3 minutes without an answer; signed out; 404 without a code, or 503 (switch off, store broken) | mine | `unsure` | nothing | slot, unsent |
| The same | coming, asked, watching | no change | nothing | slot |
| Back online, woken, tab visible, signed in again | any | a check at once; the rows above | as they say | |
| `gone`, `off`, `banned`: a friend | any | unsent: own copy. Else `watching` until they leave; the slot is deleted | own copy | own copy only |
| `gone`: the owner (no longer shared, or deleted) | any | an ordinary game: same version: `claim`; not same and unsent: own copy; else the account's newest. Deleted: today's path | as today | slot |
| Another tab has the slot | - | `watching`, never sends `want` or `done` | nothing | the other tab's |
| Other account signs in | any | `watching` | nothing | slot, under the first account |
| Tab hidden | mine | `mine` | unsent changes (today's flush) | slot |
| Page closed or reloaded | mine | nothing unsent: `done` by a request that outlives the page. Unsent: no `done`, the turn stays ours | what gets through | slot, unsent; the next start sends it |
| Track model stopped (panic) | mine | what the slot holds goes up, then `done` | slot | slot |

- Any check answer asked for before the last change of state is dropped (a counter), so a late `yours` can't reopen a turn just given back.
- `yours` with the same version after watching goes on from the memory, its watched clock included: it happens only if the last holder vanished with nothing saved.
- A friend's page never asks when it runs mods, when the map's `level` is above `SAVE_LEVEL`, or when the channel isn't this build's: its saves would be refused.
## 2. Every way to lose or overwrite work
| How | The rule that stops it |
|---|---|
| `upload` answers `moved` by sending again on the new number (`cloud.ts` 379) | On a shared map only an answer carrying this page's own `upload` id moves the number. The id is written beside the slot before sending and stays until a save is confirmed, so any lost attempt is known |
| `upNow`, `settleSlot`, `openOnAccount` compare edit times and use `force` | A slot with a shared record never enters them: `upload`, `claim`, `splitOff` and `takeInto` refuse one, whoever calls |
| The first refused save passes without a word (`slots.ts` 422 to 441, `cloud.ts` 467) | For shared maps every refusal is an event of the table. For today's games `openOnAccount` gives way on `elsewhere` too |
| Owner's tab from before the update | The server refuses its save. Its work is in its slot, or on screen with today's leave question. Nothing more can be done to a page already out, so A5 should be out one release before the switch |
| That old tab writes old bytes into a slot whose record says "version 10"; a new page would send them as built on 10 | Bytes and record carry the same random write id. Bytes without it have an unknown base: they count as unsent and not same |
| Sharing stopped: an owner's other device compares edit times with a friend's version and forces | `editedThere` is true whenever the numbers differ and the account's version has `by`, or its writer is `friend` or `shared` |
| The turn given back before the last save is in | `done` travels in the save. Alone only with nothing unsent |
| The tab closes, crashes or sleeps during the last save | The slot is written before the save is sent, with unsent and the turn id in its record. The next start settles it |
| A load replaces a slot with unsent changes | One function makes the own copy (new slot and the old record in one transaction). Only then may the slot be written. If storage refuses, the slot stays and the gate stays shut |
| An autosave under way finishes after the newest was loaded | `writeSlot` checks the write id inside its transaction, as it checks `seenEdit` now |
| Save by hand in a second tab steals the slot (T-1251) | No stealing on a shared map: that tab watches |
| Two tabs open a friend's map at once and make two slots | The slot is found by its map id, or made, under a browser lock named after the map. An unreadable slot is left alone and another made |
| An edit already queued or waiting for a download at hand-over | The gate is asked as each edit is taken up and again after its downloads; waiting for one ends when the gate shuts. What was accepted before is in the last save, which runs in the same queue |
| Deleting a friend's slot sends `DELETE /games/<id>`; an older build adopts the slot as its own game | A friend's record is `local: true` with no `acct`, its tie only in `shared`. Today's code and older builds leave such a slot alone |
| A station's name or a charge's split arrives after the last save | The save waits for names still owed, at most 1 s (they take 10 to 250 ms). The split is money history only: accepted |
| Edits, then sign-out | The record keeps the account. Nobody else's sign-in sends it |
| Upload too late for the 40 s on a slow line | Own copy. Accepted; A8 measures it on the big save |
## 3. Refusing edits, in one place
- **A table beside `CLOCK_MSG_CLASS`** in `clockFollowUpOrder.ts`, complete by typecheck: `change` or `free`. `change`: `edit` (undo, redo, fares, loans and the automatic crossovers are edits), `drawings`, `shop`, `sandbox`, `flipSide`, `lineShape`, `newHeadway`. `free`: all else.
- **Asked once, in `dispatch`** right after `await ready`, before a follow-up is touched, and in `handleEdit` after its downloads. Refused: `failAnswer` with the issue `NotYourTurn`, and for `drawings`, `lineShape`, `newHeadway` the worker's own value again, by the messages a load sends, as the page has already drawn the change. Two edits that go round `dispatch`'s `edit` ask as well: `finalizeBeforeSave` (crossovers on leaving or hiding) and the panic replay, which only repeats edits accepted before.
- **The player's own view stays free**: hidden lines, list order, currency, home, schematic cities, the guide card. A4's outline had currency among the edits; refusing it would leave the control and the game out of step, and nothing a watcher holds is saved. `markEdited` does nothing while the gate is shut, so these raise no "leave page?". A friend's save keeps the currency it found.
- **Autosave** is stopped by a new `writeBlock` reason, `watching`, among `NOT_MINE`. So Save, leaving and the saves panel follow. It isn't the gate itself: while handing over, edits are refused and the slot is still written. Make a copy and Download work.
- **Goes on**: map, trains, clock, money on screen, panels, questions, ghosts and prices, trip calculation. Undo history starts again when a version is loaded, and stays when the turn comes back on the same version.
## 4. Checking in
- The page's main thread sends it (`game/turnCheck.ts`), since long edits block the clock worker; it hands the answer to the worker, which alone holds the table. Timer: 20 s, 5 s while `coming` or `asked`. An answer not there when the next is due is given up.
- A hidden tab's timers can slow to once a minute, inside the 3 minutes. It can then miss the 40 s, but its changes went up when it was hidden.
- **Measured in landing 3, before the rest of it is built**: the longest gap between checks on the big save while it loads, calculates trips and makes its slowest edit, and hidden for 10 minutes. If any gap reaches the server's 3 minutes, the timer moves to a small worker of its own.
## 5. A game that isn't shared
No request, timer or storage write is added. The lists come inside `GET /games`, which is asked when it is now; the timer starts only on the worker's `turn` message, sent only for a slot with a shared record or a game in `shared.mine`. Each message costs one look at `saves.turn`, each save one look at a field already read. Two rules change for everyone, neither in everyday play: giving way on `elsewhere` in `openOnAccount`, and `editedThere` for a version by `friend` or `shared`, which no unshared game has.
**Shown by**: one scripted run (open, edit, autosave, save by hand, hide, reload) on the tree and on master against the same server with the switch on and nothing shared: same requests by method and path, same count of storage writes. `t988-cloud.mjs` with master's result. `edit-work.mjs --saves typical`: no extra work.
## 6. Landings
| | What | Safe alone because | Size |
|---|---|---|---|
| 1 | The gate: table, `saves.turn`, `writeBlock`, `markEdited`, the one text | nothing sets `saves.turn` but the test | 60 min |
| 2 | The table of section 1 as a pure function with its test; the shared record, write id and own copy in `saveFile.ts`; the four calls (check, save, load, own copy) in `cloud.ts`; `editedThere` | nothing calls the new parts | 75 min |
| 3 | The map in hand: measuring first, then checking in, opening (with Open on a friend's row), uploading, handing over, loading the newest, going over to the own copy | needs a shared record, which only the local test server can give (`sharingOn`) | 90 min |
| 4 | All other slots and endings: start menu and `settle`, leaving and closing, `gone`, stop sharing, sign-out, deleted account, second tab, rename (owner with the turn only), delete | the same | 80 min |

1 and 2 don't need A4 and can go side by side with it; 3 needs A4 and 2. The strongest builder for 3 and 4, each with a second review by another model that looks for an order of events that loses an edit. 1 and 2: Opus. Left to others: who is building, Take over, Ask, Hand over, Load it and their texts (A6); no scores, achievements or ranking from a friend's page or copy (A7).
**Readers**. `markEdited`: `clock.worker.ts` 634, 658, 798, 952, 956, 970, 974, 980, 987, 1002, 1008, 1017, 1035, 1189, 1196. `writeBlock`: `slots.ts` 197, 215, 231, 609, 716. `parkedOn`: `clock.worker.ts` 682, 684, 685, 688, 858, 869. `finalizeBeforeSave`: 442, 1104. `upload`: `slots.ts` 354, 358, 422, 434, 441, 793; `cloud.ts` 409, 462, 464, 466, 467. `claim`: `slots.ts` 429, 471. `splitOff`: 353, 441; `cloud.ts` 468. `writeFetched`: `slots.ts` 464, `cloud.ts` 208, `accountGames.ts` 162. `editedThere`: `slots.ts` 353, 358, 441; `cloud.ts` 467. Owners stay `slots.ts` (game in hand) and `cloud.ts` (other slots).
**Edit time**: one comparison per message, no scan. **Derived state**: the page's copy of the turn, sent whole by the worker at each change. **Goals, track rules**: none touched, no rows. **Deletes**: none; an unshared game still needs today's path.
## 7. Proof
- **Landing 1**: the real clock worker in Node, as `groundOrder.test.ts` sets it up. With the gate shut, one message of every `change` kind and an undo leave the save's bytes as they were, each `edit` is answered once (folded stop clicks too), and `edited` stays false. An edit waiting for its ground is refused when the gate shuts. Gate open: the same messages change the save. Plus one screenshot of the refusal on the map.
- **Landing 2**: every row of section 1, and every pair of state and event, so none is without an answer. Then random orders of two players, the server's rules and lost answers played against the pure function: each edit ends in the newest version or in an own copy, and no save is sent on a version its sender hasn't loaded. Put the blind `moved` back and the test must fail.
- **Landings 3 and 4**: two browser profiles and a local server as `T-5138-A4-plan.md` section 6 has it, accounts `map-a` (owner) and `map-b`. Each edit places a station with its own name; after every scene all names must be in the newest version or an own copy: (1) a builds, b opens and is refused; b asks, a hands over, b has a's last station before its first edit. (2) a takes the turn while b's save is held back past 40 s; and while it is not. (3) The answer to b's save is cut off: no copy, b goes on. (4) b is offline 4 minutes; once nobody builds meanwhile, once a does. (5) b's tab is closed with nothing unsent, and killed with a change unsent. (6) a takes b off mid-turn; a stops sharing; b signs out. (7) b has a second tab. a has a tab built from the commit before landing 1. (8) The server restarts, then runs without the switch, then with it. The script stays in the builder's scratch folder; A8 decides whether it becomes a standing check.
## 8. Texts A5 can't do without (drafts; A6 may reword, she sees them before the switch)
| Where | Text |
|---|---|
| A build refused; Save refused | {name} is building. You're watching. / without a name: Someone else is building. You're watching. |
| The same, nobody building | You're watching. Ask for a turn to build. |
| Refused while the newest loads | Loading the newest version |
| No answer for 3 minutes | No connection to this shared game. If someone else builds before you're back, your changes become a game of your own. |
| Own copy made | {name} built here before your changes were saved. You're in your own copy now, with your changes. |
| Taken off (friend); with changes | This game isn't shared with you anymore. / Your changes are in your own copy. |

Landing 1 adds only "Someone else is building. You're watching." **What the player will see**: nothing, in all four. No changelog item until the switch goes on. **Not asked for**: nothing beyond the texts.
VERDICT: simplest

## Production files
- `trainworld/app/src/workers/clockFollowUpOrder.ts#CLOCK_MSG_CLASS`
- `trainworld/app/src/workers/clock.worker.ts#dispatch#parkedOn#failAnswer#finalizeBeforeSave#handleEdit`
- `trainworld/app/src/workers/slots.ts#saves#markEdited#writeBlock#WriteBlock#NOT_MINE#BLOCK_REASON`
- `trainworld/app/src/workers/editGate.test.ts#*`
- `trainworld/app/src/game/issues.ts#*`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/architecture.md`
## Later landings' files
- 2: `app/src/workers/turn.ts` and `turn.test.ts` (new), `saveFile.ts` (`SyncRecord`, `StoredSave`, `writeSlot`, own copy), `cloud.ts` (the calls, guards, `editedThere`), `cloud.test.ts`
- 3: `app/src/game/turnCheck.ts` (new), `workers/slots.ts`, `clock.worker.ts`, `clockClient.ts`, `protocolEdits.ts`, `protocolState.ts`, `clockFollowUpOrder.ts`, `game/accountGames.ts`, `game/withFriends.ts`, `ui/SavesPanel.tsx`, `ui/StartMenu.tsx`, `en.json`, `docs/architecture.md`, `docs/code-map.md`
- 4: `workers/cloud.ts`, `slots.ts`, `game/accountGames.ts`, `game/account.ts`, `game/turnCheck.ts`, `ui/SavesPanel.tsx`, `en.json`, `docs/architecture.md`
