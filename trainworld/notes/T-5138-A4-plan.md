# T-5138 A4 plan: sharing a game with friends, the game's side

2027-01-01, by reading maps master `d834bfd34` and `tw-shared-maps` `80e31b0` plus its uncommitted landing 2. `T-5138-A4-check.md` is worked in. Nothing built or run. Off until Anita says: the server's switch stays off until A4 to A8 are in. **Starts after T-8643**, which empties `accountList` on sign-out or a change of account and drops the old account's late answer.

**Invariant: who shares what with me is one list, `accountList.shared`. It arrives with the account's games and is replaced whole by each answer.** Window, rows, dot and delete question all read it. A list of its own would need its own request and could disagree with the games beside it. A5 also needs to know a game is shared *before* it settles or uploads it, and both threads already get the games through `listGames`.

**First, a small server landing (about 15 min, whoever has the A2 branch; not in A4's tree).** Today only `GET /trainworld/shared` has the lists, so every page with friends on would have to ask it.
- `handleGamesList` adds `shared: {mine, withMe}` (`sharedView`, after `gamesMu` is released), asked only if `sharedWork()`, and left out when both lists are empty after filtering, so an ex-friend still on a list gets today's bytes too. New: with nothing near the caller, `sharedView` returns before it calls `sharedWorld`.
- `friendsBadge` in `/trainworld/me` adds `shared`, the newest `at` of the maps where `sharedWith(m, me)`, left out when there is none: a loop over `shared.read()` with the `friendWorld` it already makes, after the off and banned return. Never `sharedView`, which reads every owner's index from disk. Tests: someone who shares nothing, and an ex-friend still on a list, get today's bytes from both.
## 1. What each person sees
"Nothing" means no button, heading, dot or request. In A4 a row has **no Open**: that needs the turn and comes with A5.

| Who | Own game's card in Saved games | Shared with me (Saved games, start menu) | Dot |
|---|---|---|---|
| Owner, friends on | New icon (a person and a plus) on a game that is on the account, pink once shared, hover "Shared with Bob and Cleo". It opens the window: two lines on what friends get, friends with ticks (5 at most, then the rest are disabled), Share or Save, and Stop sharing once shared | their friends' games | for those |
| Owner, friends off, none yet, or banned | The window holds the `Friends` component as it is (turn on, find by name, the ban line), plus Stop sharing if shared | nothing | none |
| Friend | as an owner, for their own games | name, "From Alice", day, cities, lines, cash, Leave. No picture: the server has no route for it | until they open Saved games or the start menu |
| Blocked, unfriended or taken off (either side) | that person is gone from ticks and hover | the row is gone at the next list, with no notice | none |
| Signed out | nothing: no game is on an account | nothing | none |
| Switch off | nothing | nothing | none |
| No connection | from the start: nothing (no config). Later: the last list stays; the window, Share, Save and Leave say the server seems to be down, and ticks made are kept | same | as last known |
| Phone | the same window in the same `Modal`. Six controls on the playing card: check at 375 px that they wrap | rows full width, Leave at the right | the disk button is in the phone's dock too |

- **The window asks for the games again when it opens**, and ticks, Share and Save wait for that answer (`refreshAccountGames` says whether it came). Save sends the whole list, so an old one would put back a friend who left.
- **It can't share** a game that isn't in `accountList.games`: it gives the slot's own reason (`whySentence`, too big or damaged) or "Save this game first." If another version on the card is the shared one, the window is about that one.
- **Unticking someone asks first** (her 12-01: kicking has a prompt), one question for all of them at Save. Stop sharing and Leave ask too, with `Confirm` from `Friends.tsx`. When everyone has left, the game stays shared until the owner stops it: hover and window say so.
- **The delete question** of a shared game gets one more line. "Open on another device" is not shown for a shared game, nor when `writer` is `friend` or `shared`: it would be untrue.

**Names of friends of friends.** In A4 a friend only ever sees the owner's name, so nothing waits on her answer. The server already sends an empty name for a stranger; A6 prints "another player" for it. **A yes changes**: `turnPerson` on the server gives every name on the map, `withMe` rows get `people`, the row could read "From Alice, with Cleo", and the window tells the owner that everyone sees each other's names. About 20 lines.
## 2. New text (all new unless marked; keys `withFriends.*`)
**Final wording: notes/T-5138-texts.txt** (text check 01-01); the table below says where each goes. In the window, `Shared with {names}` shows only when the ticked list isn't there.

| Where | Text |
|---|---|
| Icon's hover, window title | Share with friends |
| Hover once shared, and in the window; if everyone left | Shared with {names}; Shared with nobody right now |
| Window, two lines | Friends can build in this game, one person at a time. / They get all of it, with your drawings and money history, and can keep a copy. |
| Window, only if this game updates itself on Community | This game updates on Community once a day, with your friends' work in it. |
| Under the ticks; the button, first time | Up to 5 friends; Share |
| Untick, then Save | Remove {names} from this game? They can't open it anymore. / Remove / Cancel (reused) |
| Stop | Stop sharing this game? Your friends can't open it anymore. / Stop sharing (reused) / Cancel (reused) |
| Heading; on a row; its button | Shared with me; From {name}; Leave |
| Leave | Leave "{game}"? {name} has to share it again before you can open it. / Leave / Cancel (reused) |
| Dot's hover, second line under "Saved games" | New shared game |
| Delete question, added line | The friends you share it with lose it too. |
| Refused: not a friend now; a friend is on 20 games | Someone here isn't your friend anymore. Check the list and try again.; One of these friends can't be added right now. |

Reused as they are: Save, Stop sharing, Cancel, Loading…, Save this game first., No name, and the Friends, server down and too many tries texts. She reviews them before the switch, not before landing. "Share network" (public) stays as it is. New keys get a `context.json` note; other languages wait for the release batch.
## 3. The list: where, when, cost
- `cloud.ts AccountList` gains `shared?`. `listGames` passes it on, so the clock worker has it too. `accountGames.ts` keeps its one signal. Rows show only this build's channel (`isOtherChannelGame` on `facts.channel`).
- **No release with A4 alone may share.** `sharingOn` is false in the build until A5, except against the local test server (`?acct=local`); A5 takes that condition out. The config has one answer for every page, so a page with only A4 would share games it then can't save.
- `game/withFriends.ts` (new): `sharingOn` (the line above, and config `trainworldShared` true; false means down, and counts as off), `sharedAs(ids)`, `shareWith(game, people)`, `leaveShared(map)`, the seen mark and the dot. An answer to PUT or DELETE replaces `shared`. A list asked for before that answer arrives late and keeps the newer `shared` (a counter, as `friends.ts` has).
- A row's facts come from another player's page: each is used only if it has its own type, or an altered page could break the panel. `SlotThumb` must not be used: without a picture it says "Nothing built". `SlotTitle` shows no cloud for these rows, or it would offer to add them to my account.
- **The dot** counts only rows that are shown, so a game of another channel never gives one: a shown row's `at` is later than the one kept in localStorage per account. `/me`'s time draws nothing. If it is later than both the kept one and the list's newest, the page asks for the games once for that time, and the rows decide. An open panel with a fresh list keeps the newest `at` of all its rows, hidden ones too; a row keeps its dot until the panel closes. `friends.ts` writes `friendsState` whole and must keep `shared`.
- **Cost**: sharing nothing, no extra request on load or when a panel opens, and today's bytes. The list comes with the games (start menu, Saved games opened), the time with `/me` (load, sign-in, hourly, Community opened). Someone with a new shared game: 1 for the games. The window: 2 (games, friends). Share, Save, Stop, Leave: 1 each.
**Readers** of what moves. `accountList`: `SavesPanel.tsx` 166, 481, 619; `AccountPanel.tsx` 175, 183; `community.ts` 200; `accountGames.ts` 44, 50, 57, 62, 109, 147, 163, 178. `friendsState`: `account.ts` 289, 336, 343, 742, 753; `friends.ts` 41, 66; `Community.tsx` 394, 426. Owners stay `accountGames.ts` and `account.ts`. **Edit time**: nothing. **Derived state**: none but the seen mark. **Goals, track rules**: none touched. **Deletes**: none; nothing is replaced.
## 4. The server against the design
1. No `/take`, `/release` or `/copies`: `check` has `want` and `done`, and turn copies sit in the game's `backups` with `tier: "turn"`. No `/picture`. New refusals: `marked`, `not-owner`, `no-rev`.
2. The lists don't say whose turn it is, and a friend isn't told who else is on the map. `check` names one holder (`who`); the design's `here` list isn't there (its section 6 wanted it for building at once). A friend can be on 20 maps (`cant-add`).
3. **While shared, the owner's own `PUT /games/<id>` is always `elsewhere`**, so today's game stops saving it, in the browser too, and says another device has it. So the switch can't go on before A5, nor A4 alone be released able to share (section 3).
4. `GET .../backups/<k>` takes 0 to 3 only, but turn copies come after those, so a page can list them and not open them. For A7: widen the route, or show them with Go back alone.
## 5. What A5 needs
- **The turn lives** in the clock worker's `saves` (turn id, the `rev` in memory, unanswered `upload` ids) and, for a reload, in the slot's `SyncRecord` (map id, turn id, a random id for each write). `cloud.ts` picks the `/shared/<map>/` routes in one place. Open on a row makes an ordinary slot. An owner's slot learns it is shared from `accountList.shared`. The first refusal after opening can pass without a word today (`openOnAccount`, `settleSlot`); and owners' tabs from before A5 stop saving on the day of the switch: accept or handle it.
- **Edits are refused** at the top of `clock.worker.ts handleMessage`, by a table over every `ToClock` kind that the typecheck keeps complete: edit, view or save. `markEdited` is called in 15 places there, so no check per tool. Settings, money, currency and undo count as edits.
- **The check-in** runs every 20 s off the clock worker, which long edits block. Measure on the big save and in a hidden tab: 3 minutes of silence gives the turn away.
- **Ways to lose work**: (1) today's `upload` answers `moved` by taking the new number and sending again, and `upNow` and `settleSlot` use `force` and compare edit times: on a shared map that writes over a friend's version. (2) The turn is given up before the last upload is in, or a tab closes during it. (3) `gone`, a newer version or a second tab replaces a slot that still holds unsent changes: they must become an own copy first. Deleting a friend's slot must also never send `DELETE /games/<id>`. Strongest builder and a second review, as the design says.
## 6. Proof, without an account of hers
- **Server**: built from the branch's commit with `go build -o <scratch>/shonei.exe .`, run in an empty scratch folder on 127.0.0.1:8083 as `T-3850-plan.md` "The local server" has it, plus `SHONEI_SHARED_MAPS=1` and `SHONEI_COMMUNITY_NO_WAIT=dev:map-a,dev:map-b,dev:map-c`. The orchestrator hosts it if the builder's sandbox can't. Made-up dev accounts only; the page is opened with `?acct=local`. A scratch script signs the three in, names them, turns friends on and makes map-b and map-c friends of map-a, not of each other. map-a uploads the typical save.
- **One run, two browser profiles**: (1) a shares a game it isn't playing with b and c; b reloads: the dock has the dot after one request for the games, and the row after opening Saved games. A game marked as another channel's gives neither. (2) b leaves; a, whose page still has the old list, opens the window: c alone, and Save doesn't put b back. (3) a unticks c and saves: the question comes, then the game is no longer shared, since an empty list stops it. (4) Shared with b again, then b is blocked: no row and no tick. (5) Server stopped: Share gives the server down text and keeps the ticks. (6) Server without the switch, page reloaded: nothing anywhere.
- **Requests counted** in each step from the page's own log: map-c before it is on any list, and step 6, make no `/trainworld/shared` request and as many `/me` and `/games` as master. Screenshots: the window and the row, at desktop width and 375 px.
- **Commands**: `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`, and `t988-cloud.mjs` once, since `cloud.ts` changes (it starts its own server on 8083, so stop this one first). No new standing check. No changelog item until the switch goes on.
**What the player will see**: nothing. **Not asked for** (left out; the orchestrator brings them to her with the texts): a line in "Remove friend" and "Turn off friends" saying shared games end too; a picture on a friend's row; a notice when you are taken off a game.
**Size**: about the Friends game half (313 lines, `bd6f6af65`), one landing, 60 to 75 minutes, Sonnet: the calls are made here. If it must be cut: first the list, window and delete line, then the rows, Leave and the dot.
VERDICT: simplest

## Production files
- `trainworld/app/src/game/withFriends.ts#*`
- `trainworld/app/src/ui/WithFriends.tsx#*`
- `trainworld/app/src/workers/cloud.ts#AccountList#listGames`
- `trainworld/app/src/game/accountGames.ts#refreshAccountGames#elsewhereAt`
- `trainworld/app/src/game/account.ts#AccountConfig#FriendsState`
- `trainworld/app/src/game/friends.ts#friendError#call`
- `trainworld/app/src/ui/Friends.tsx#Confirm`
- `trainworld/app/src/ui/SavesPanel.tsx#SlotTitle#SlotActions#AccountActions#DeleteAsk#VersionDeleteAsk#Saves#SavesPanel`
- `trainworld/app/src/ui/StartMenu.tsx#*`
- `trainworld/app/src/ui/Dock.tsx#Dock`
- `trainworld/app/src/map/icons.tsx#Icon`
- `trainworld/app/src/ui/community.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-windows.md`
- `trainworld/docs/code-map.md`
