# T-5138 A5 plan: taking turns, in the game

**Calls after landing 1's review (01-01; artifacts/trainworld/review/t8646-T-8646-final-20270101034456795962-opus.md):**
- `markEdited` does nothing only while `watching`. While `handing` the slot is still written, so a station's name that comes in then counts as unsaved and is saved and sent with the last write.
- The gate is asked twice in `dispatch`: on arrival, and again right before the message is handled, since a panic's repair can run in between.
- A panic's replay isn't gated: it only lays edits that were taken before.
- A row missing from the list of shared games does not mean "taken off": only the answer `gone` does.
- Landings 2 and 3: `cloudFlush`, its retry and `openOnAccount` don't read `saves.turn`; guard them before anything sets a turn. A refused side switch must not empty the page's list of sites (SideSwitch.tsx).
2027-01-01, by reading maps master `26b69b04e` and `tw-shared-maps` `1171fe8` plus its uncommitted lists step. Nothing built or run. `T-5138-A5-check.md` is worked in. **Release order**: a release with A5 to A7 in and `sharingOn` open, the server's switch still off; the switch one release later, on Anita's word.
**Invariant: a page changes a shared map only while it has the turn, on the newest version. A change that isn't on the server when the turn is gone becomes a game of that player's own, at once, before anything replaces it.**
One worker variable (`saves.turn`) says what the turn is to this page; the edit gate, autosave, upload and the page's texts all read it. Nothing simpler holds: the turn alone lets a page save over a version it never loaded, the version number alone lets edits pile up with nowhere to go.
**Three calls that differ from earlier papers** (each easy to turn round)
1. After losing the turn with unsent changes, the player stays in their own copy, told so; the shared map is opened again from Saved games. A2's plan had them see the other's version at once. Staying needs no reload (minutes on a big map) and the work never leaves the screen.
2. Without a connection a player may go on building, also right after opening. An owner alone with the map on a train can play; the worst case is an own copy.
3. A4's plan says A5 takes the condition out of `sharingOn`. It stays until the last of A5 to A7 lands, and opens in that release: without A6 nobody can ask for a turn, without A7 a friend's own copy could rank.
## 1. The rule
The page keeps facts, and each answer is decided from them alone, never from what the page was doing before. Turn, same and unsent stand in the slot's record too, so a page that reloads decides the same.
- **Turn**: an id the page picks, written in the slot's record before the first `want` goes out with it. The server grants with that id, and every check carries it, so a lost answer needs nothing: the next one says `yours`. A turn given back, or lost, is followed by a new id. (The server's part is asked for; it makes its own id at `06d075e`.)
- **Same**: the server's `rev` is the one the memory is built on, or its `upload` is one of this page's own. Each save sent keeps its id with the time of the last edit in its bytes, until a save is confirmed. A match moves the number and confirms the edits up to that time, no later ones.
- **Unsent**: a player's change not confirmed, in the memory or the slot. **Ahead**: only the clock is further than the server's copy.
- **Wanting**: `no`, `if free` (opening a map, or building in it) or `asked` (the player pressed).

| | The first that fits an answer | Then | Build |
|---|---|---|---|
| 1 | Unsent, and not same or someone else has the turn (`taken`, `coming`, `asked`) | own copy, wanting `no`, `done` (nobody checks for that map here afterwards). Copied is the side with the change: the slot's bytes if its write id isn't the memory's (a second tab that just got the lock), and those are then opened; else the memory | in the own copy |
| 2 | `yours`, wanting `no` | give it back: the last save with `done`, if unsent or ahead and same; else `done` alone. One save at a time: later answers start no second | no |
| 3 | `yours`, and not same, or another tab wrote the slot since (its write id isn't the memory's) | load the newest, from the slot if it has it. One load at a time: later answers start no second | no |
| 4 | `yours` | open the gate, send what is unsent; `asked` becomes `if free`, or a page that later loses the turn asleep would ask again with nobody pressing | yes |
| 5 | `free`, and wanting or unsent | send `want` | no |
| 6 | Someone else has the turn, wanting `asked` | `want` again in 5 s | no |
| 7 | Anything else | watch; `if free` becomes `no` (if the turn still comes, 2 gives it back) | no |
| 8 | No answer for 20 s (also: signed out, 404 without a code, 503) | go on asking; nothing is given up | yes, unless wanting is `no`, the last answer said someone else has the turn, or the page isn't same as things stand now (a load may have ended since that answer) |

The five names are what the page shows, worked out from this: `mine` 4, `coming` 3, 5 and the server's `coming`, `asked` 6, `watching` 2 and 7, `unsure` 8 (the notice comes at once after opening, else after 3 minutes). A page with the turn goes on building while a check is out. An answer asked for before a fact changed (a save confirmed, a turn given or given back) is dropped and the request made again.

| What happens | What it does | Uploaded | Kept here |
|---|---|---|---|
| Map opened; my open game turns out to be shared | `if free`, a check. It takes the turn from nobody, my other device included | by the rule | slot |
| Ask, or stop asking; back online, woken, visible, signed in | `asked`, or `no` with `done`; a check at once | | slot |
| Hand over pressed; `wanted.now`; someone asks and the last change is 10 minutes old | `no`. In the queue: temporary crossovers finished (the page sends the line with each answer), gate shut, names waited for, slot written, the last save with `done` | all, clock too | slot |
| Leaving to the menu | the same; the page waits up to 5 s, as for a delete. What didn't get through, the start menu settles by the rule, wanting `no` | all, clock too | slot |
| `stay` after a leave | takes the slot's lock again, gate shut, `if free`, a check | | slot |
| With the turn | edits go up as today: 2 minutes apart, and at once when the tab is hidden. Clock-only progress every 10 minutes, and on hiding if the last save is over 2 minutes old, as closing leaves no time for it (6 MB an hour on the big save, 36 at the server's limit of 6 MB a save) | all, clock too | slot |
| Page closed or reloaded | the same save, with `done`. `done` alone, by a request that outlives the page, only as section 2 allows | what gets through | slot, turn id |
| Save answered `elsewhere` or `moved` | decides nothing: a check at once, then the rule | | slot |
| Last save can't be sent (full, too big, daily, newer, damaged) or the slot can't be written | pressed or idle: `if free` again, with the reason, not tried again until asked anew. `wanted.now`: tried until the 40 s end, then the rule | | slot, or the screen |
| The newest doesn't load (download, damaged, newer level, memory) | `no`, with the reason, so 2 gives the turn back. The slot isn't touched before the load is whole. With no map left to show, the start menu (`failOpen`) does it | | old slot |
| Track model stopped | `no`; the slot's bytes are the last save | slot | slot |

**Not covered by the rule, as no answer tells them**
- **This tab hasn't the slot's lock** (a second tab; an old tab took it): `no`, plain checks only, no `want` or `done`, since the server sees one device. Unsent in the memory: own copy first. Ask tries the lock; once had, the slot's record gives the facts and 3 loads its bytes.
- **`gone`, `off`, `banned`**: unsent: own copy. Then a friend watches until they leave, and the slot goes. The owner has an ordinary game: same: `claim`; not same: the account's newest; deleted: today's path.
- **`marked`** (a friend): own copy, `no`, `done`. **Another account signs in**: slot written under the first account, then watching. **A friend's page** is always `no` with mods on, a `level` above `SAVE_LEVEL` or another channel: its saves would be refused.
## 2. Every way to lose or overwrite work
| How | The rule that stops it |
|---|---|
| `upload` answers `moved` by sending again on the new number (`cloud.ts` 379) | On a shared map only an answer carrying this page's own `upload` id moves the number. Each id is written beside the slot before sending, with its bytes' last edit time, so a lost answer confirms those edits and no later one |
| `upNow`, `settleSlot`, `openOnAccount` compare edit times and use `force` | A slot with a shared record never enters them: `upload`, `claim`, `splitOff` and `takeInto` refuse one, whoever calls |
| The first refused save passes without a word (`slots.ts` 422 to 441, `cloud.ts` 467) | On a shared map every refusal leads to a check and the rule. `openOnAccount` goes there on `elsewhere` only if the account's list says the game is shared; any other game keeps today's path, which takes the game back at the next save |
| Owner's tab from before the update | The server refuses its save. Its work is in its slot, or on screen with today's leave question. Nothing more can be done to a page already out, hence the release order at the top |
| That old tab writes old bytes into a slot whose record says "version 10"; a new page would send them as built on 10 | Bytes and record carry the same random write id. Bytes without it have an unknown base: they count as unsent and not same |
| Sharing stopped: an owner's other device compares edit times with a friend's version and forces | `editedThere` is true whenever the numbers differ and the account's version has `by`, or its writer is `friend` or `shared` |
| The turn given back before the last save is in | `done` travels in the save. Alone only when the server has exactly the slot's bytes, or the page isn't on the newest version and has nothing unsent |
| The tab closes, crashes or sleeps during the last save | The slot is written before the save is sent, with unsent and the turn id in its record. The next start settles it |
| A load replaces a slot with unsent changes | One function makes the own copy, inside the game's message queue, so no edit falls between its bytes and the move to its slot (new slot and old record in one transaction). Only then may the slot be written. If storage refuses, the slot stays and the gate stays shut |
| An autosave under way finishes after the newest was loaded | On shared slots only, `writeSlot` stamps the write id and checks it inside its transaction, as it checks `seenEdit` now |
| Save by hand in a second tab steals the slot (T-1251) | No stealing on a shared map: that tab watches |
| Watching starts with edits only on screen, and watching stops autosave | They are written first: to the slot, or to an own copy without its lock |
| Two tabs open a friend's map at once and make two slots | The slot is found by its map id, or made, under a browser lock named after the map. An unreadable slot is left alone and another made |
| An edit already queued or waiting for a download at hand-over | The gate is asked as each edit is taken up and again after its downloads; that wait is let go at hand-over. What was accepted before is in the last save, which runs in the same queue |
| Deleting a friend's slot sends `DELETE /games/<id>`; an older build adopts the slot as its own game | A friend's record is `local: true` with no `acct`, its tie only in `shared`. Today's code and older builds leave such a slot alone |
| A station's name or a charge's split arrives after the last save | The save waits for names still owed, at most 1 s (they take 10 to 250 ms). The split is money history only: accepted |
| Edits, then sign-out | The record keeps the account. Nobody else's sign-in sends it |
| Upload too late for the 40 s on a slow line | Own copy. Accepted; A8 measures it on the big save |
## 3. Refusing edits, in one place
- **A table beside `CLOCK_MSG_CLASS`** in `clockFollowUpOrder.ts`, complete by typecheck: `change` or `free`. `change`: `edit` (undo, redo, fares, loans and the automatic crossovers are edits), `drawings`, `shop`, `sandbox`, `flipSide`, `lineShape`, `newHeadway`. `leave` is a `change` when it carries `inactive` (the cities picker). `free`: all else.
- **Asked once, in `dispatch`** right after `await ready`, before a follow-up is touched, in `handleEdit` after its downloads, and in `leaveNow`, which an early leave reaches without `dispatch`. Hand-over lets go of an edit waiting for its download, and nothing of it stays running. `letGo` is a promise made for that edit and dropped with it, raced inside what `parkedOn` is given: `parkedOn(Promise.race([download, letGo]))`. Raced outside, `parked` stays above 0 until the download ends, and `leave` and a new hour skip the queue meanwhile. The edit's `withMasks` stops too, as a ghost's does by `seq`, or it runs its preview later, between other messages, and sets `masksComplete` for someone else's ghost. `parkedOn` and the ghosts don't change. Refused: `failAnswer` with the issue `NotYourTurn`, and for `drawings`, `lineShape`, `newHeadway` the worker's own value again, by the messages a load sends, as the page has already drawn the change; the page's own `finalizeLineCrossovers` without a word; a `leave` by `left` with the text as its error. Two edits that go round `dispatch`'s `edit` ask as well: `finalizeBeforeSave` (crossovers on leaving or hiding) and the panic replay, which only repeats edits accepted before.
- **The player's own view stays free**: hidden lines, list order, currency, home, schematic cities, the guide card. A4's outline had currency among the edits; refusing it would leave the control and the game out of step, and nothing a watcher holds is saved. `markEdited` does nothing while the gate is shut, so these raise no "leave page?". A friend's save keeps the currency it found.
- **Autosave** is stopped by a new `writeBlock` reason, `watching`, among `NOT_MINE`. So Save, leaving and the saves panel follow. It isn't the gate itself: while handing over, edits are refused and the slot is still written. Make a copy and Download work.
- **Goes on**: map, trains, clock, money on screen, panels, questions, ghosts and prices, trip calculation. Undo history starts again when a version is loaded, and stays when the turn comes back on the same version.
## 4. Checking in
- The page's main thread sends it (`game/turnCheck.ts`), since long edits block the clock worker; it hands the answer to the worker, which alone holds the table. Timer: 20 s, 5 s while `coming` or `asked`. One request at a time, waited for up to 20 s: a slow line would otherwise never take the turn. A hidden tab's timers can slow to once a minute, inside the 3 minutes. It can then miss the 40 s, but its edits went up when it was hidden.
- **Measured in landing 3, before the rest of it is built**: the longest gap between checks on the big save while it loads, calculates trips and makes its slowest edit, and hidden for 10 minutes. If any gap reaches the server's 3 minutes, the timer moves to a small worker of its own.
## 5. A game that isn't shared
No request, timer or storage write is added. The lists come inside `GET /games`, which is asked when it is now; the timer starts only on the worker's `turn` message, sent only for a slot with a shared record or a game in `shared.mine`. Each message costs one look at `saves.turn`, each save one look at a field already read. One rule changes for everyone: `editedThere` for a version by `friend` or `shared`, which only a game once shared has. Write ids are stamped and compared on shared slots only.
**Shown by**: one scripted run (open, edit, autosave, save by hand, hide, reload) on the tree and on master against the same server with the switch on and nothing shared: same requests by method and path, same count of storage writes. `t988-cloud.mjs` with master's result. `edit-work.mjs --saves typical`: no extra work.
## 6. Landings
| | What | Safe alone because | Size |
|---|---|---|---|
| 1 | The gate: table, `saves.turn`, `writeBlock`, `markEdited`, the one text | nothing sets `saves.turn` but the test | 60 min |
| 2 | The rule of section 1 as a pure function with its test; the shared record, write id and own copy in `saveFile.ts`; the four calls (check, save, load, own copy) in `cloud.ts`; `editedThere` | nothing calls the new parts; `editedThere` and `writeSlot` are live, and change nothing without a shared record or a friend's version | 75 min |
| 3 | The map in hand: measuring first, then checking in, opening (with Open on a friend's row), uploading, handing over, loading the newest, going over to the own copy | needs a shared record, which only the local test server can give (`sharingOn`). Needs the server to grant with the page's id | 90 min |
| 4 | All other slots and endings: start menu and `settle`, leaving and closing, `gone`, stop sharing, sign-out, deleted account, second tab, rename (owner with the turn only), delete | the same | 80 min |

1 and 2 don't need A4 and can go side by side with it; 3 needs A4 and 2. The strongest builder for 3 and 4, each with a second review by another model that looks for an order of events that loses an edit. 1 and 2: Opus. Left to others: who is building, Take over, Ask, Hand over, Load it and their texts (A6); no scores, achievements or ranking from a friend's page or copy, and the owner's own save finished before going back (A7).
**Readers**. `markEdited`: `clock.worker.ts` 634, 658, 798, 952, 956, 970, 974, 980, 987, 1002, 1008, 1017, 1035, 1189, 1196. `writeBlock`: `slots.ts` 197, 215, 231, 609, 716. `finalizeBeforeSave`: `clock.worker.ts` 442, 1104. `leave`: 151, 444. `upload`: `slots.ts` 354, 358, 422, 434, 441, 793; `cloud.ts` 409, 462, 464, 466, 467. `claim`: `slots.ts` 429, 471. `splitOff`: 353, 441; `cloud.ts` 468. `writeFetched`: `slots.ts` 464, `cloud.ts` 208, `accountGames.ts` 162. `editedThere`: `slots.ts` 353, 358, 441; `cloud.ts` 467. Owners stay `slots.ts` (game in hand) and `cloud.ts` (other slots).
**Edit time**: one comparison per message, no scan. **Derived state**: the page's copy of the turn, sent whole by the worker at each change. **Goals, track rules**: none touched, no rows. **Deletes**: none; an unshared game still needs today's path.
## 7. Proof
- **Landing 1**: the real clock worker in Node, as `groundOrder.test.ts` sets it up. With the gate shut, one message of every `change` kind and an undo leave the save's bytes as they were, each `edit` is answered once (folded stop clicks too), and `edited` stays false. An edit waiting for its ground or its masks is refused when it is let go: the next message is then taken in the queue's order, and when the download ends no preview of it runs. `leave` with `inactive` is refused, early too. Gate open: the same messages change the save. Plus one screenshot of the refusal on the map.
- **Landing 2**: every combination of facts and answer, so none is without a decision, and the twelve orders of the first check by name (`T-5138-A5-check.md` at commit `ea846c41e`). Then random orders of two players, the server's rules and lost answers played against the pure function: each edit ends in the newest version or in an own copy, and no save is sent on a version its sender hasn't loaded. Put the blind `moved` back and the test must fail.
- **Landings 3 and 4**: two browser profiles and a local server as `T-5138-A4-plan.md` section 6 has it, accounts `map-a` (owner) and `map-b`. Each edit places a station with its own name; after every scene all names must be in the newest version or an own copy: (1) a builds, b opens and is refused; b asks, a hands over, b has a's last station before its first edit. (2) a takes the turn while b's save is held back past 40 s; and while it is not. (3) The answer to b's save is cut off: no copy, b goes on. (4) b is offline 4 minutes; once nobody builds meanwhile, once a does. (5) b's tab is closed with nothing unsent, and killed with a change unsent: then nobody, a building, or a gone again. a runs the clock an hour without an edit, closes or goes to the menu, and b has that hour. (6) a takes b off mid-turn; a stops sharing; b signs out. (7) b has a second tab. a has a tab built from the commit before landing 1. (8) The server restarts, then runs without the switch, then with it. The script stays in the builder's scratch folder; A8 decides whether it becomes a standing check.
## 8. Texts A5 can't do without (drafts; A6 may reword, she sees them before the switch)
**Final wording: notes/T-5138-texts.txt** (text check 01-01); the table below says where each goes. For A6: when your own other device has the turn, {name} would be your own name; and a player who signed out isn't "Can't reach the server".

| Where | Text |
|---|---|
| A build refused; Save refused | {name} is building. You're watching. / without a name: Someone else is building. You're watching. |
| The same, nobody building | You're watching. Ask for a turn to build. |
| Refused while the newest loads | Loading the newest version |
| No answer | No connection to this shared game. If someone else builds before you're back, your changes become a game of your own. |
| Own copy made | {name} built here before your changes were saved. You're in your own copy now, with your changes. |
| Taken off (friend); with changes | This game isn't shared with you anymore. / Your changes are in your own copy. |

Landing 1 adds only "Someone else is building. You're watching." **What the player will see**: nothing, in all four. No changelog item until the switch goes on. **Not asked for**: nothing beyond the texts.
VERDICT: simplest
## Production files
- `trainworld/app/src/workers/clockFollowUpOrder.ts#CLOCK_MSG_CLASS`
- `trainworld/app/src/workers/clock.worker.ts#dispatch#failAnswer#finalizeBeforeSave#handleEdit#masksFor`
- `trainworld/app/src/workers/clockGround.ts#withMasks`
- `trainworld/app/src/workers/slots.ts#saves#markEdited#writeBlock#WriteBlock#NOT_MINE#BLOCK_REASON#leaveNow`
- `trainworld/app/src/workers/editGate.test.ts#*`
- `trainworld/app/src/game/issues.ts#*`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/architecture.md`
## Later landings' files
- 2: `app/src/workers/turn.ts` and `turn.test.ts` (new), `saveFile.ts` (`SyncRecord`, `StoredSave`, `writeSlot`, own copy), `cloud.ts` (the calls, guards, `editedThere`), `cloud.test.ts`
- 3: `app/src/game/turnCheck.ts` (new), `workers/slots.ts`, `saveFile.ts` (`slotOfMap`) and `saveFile.test.ts`, `clock.worker.ts`, `clockClient.ts`, `protocolEdits.ts`, `protocolState.ts`, `clockFollowUpOrder.ts`, `game/accountGames.ts`, `game/withFriends.ts` and `withFriends.test.ts` (new), `ui/SavesPanel.tsx`, `ui/StartMenu.tsx`, `en.json`, `docs/architecture.md`, `docs/code-map.md`
- 4: `workers/cloud.ts`, `slots.ts`, `game/accountGames.ts`, `game/account.ts`, `game/turnCheck.ts`, `ui/SavesPanel.tsx`, `en.json`, `docs/architecture.md`

**From T-8650's second review:** when A5 touches `changeShared` (accountGames.ts), run the changes one after another on a chain, as `queuePictures` does, in place of the request count: then an older answer is never dropped while a newer request fails.

**Landing 3, found by reading t8650 beside turnrule (01-01): the owner would lose the sharing button.** `gameIds` (`game/withFriends.ts`) asks `tiedTo`, which turnrule makes false for a slot with a `shared` record. Once landing 3 gives the owner's slot one, its card has no game id: the sharing button goes, Stop sharing and the list of friends with it, and the delete question loses its line about friends. It has to ask `tieOf` (`workers/versions.ts`) and compare its `acct` with the account signed in. Right for the others too: a friend's slot has no `acct`, so no button.
**Test**: `game/withFriends.test.ts` (new, bundled as `accountGames.test.ts` is): `gameIds` gives the game's id for the owner's slot with and without `shared`, and nothing for a friend's slot or another account's. In scene 1 of the two-browser run: after a has built, a's card still says "Shared with" b, and its window has Stop sharing.

**Two functions that A7 builds on (01-01).** Each is the one place for its rule, so later parts call it and write none of their own.
- **`slotOfMap(map, acct)`, landing 3, `workers/saveFile.ts`**: the slot of a shared map in this browser for one account, by `shared.map` and `shared.acct`, never by the record's `id`. Open on a friend's row finds the slot with it, under the browser lock named after the map (section 2). Test: two accounts with one map get a slot each, and Open twice gives the same slot. A7 uses it in `moveBetaSlot`.
- **`giveBack`, landing 3, `workers/slots.ts`**: gate shut, names waited for, slot written, the last save with `done`, or `done` alone with nothing to send. Landing 3 makes it for Hand over, `wanted.now` and the 10 minutes. Landing 4 uses it for leaving to the menu and closing, where the page waits up to 5 s and the start menu's rule settles the rest. A7 calls it from Make a copy and before another game opens in the running page.
