# T-5138 A4 plan: sharing a game with friends, the game's side

2027-01-01, by reading maps `1d10ac5fe` and `tw-shared-maps` `2b16623`. The task is T-8650; both checks (`T-5138-A4-check.md`, `T-5138-A4-check2.md`) are worked in. Nothing built or run. The server's switch stays off until Anita says. T-8643 is in: `accountList` empties when the account changes.

**Invariant: who shares what with me is one list, `accountList.shared`. It arrives with the account's games and is replaced whole by each answer.** Window, rows, dot and delete question all read it. A list of its own would need its own request and could disagree with the games beside it. A5 also needs to know a game is shared *before* it settles or uploads it, and both threads already get the games through `listGames`.

**The server's part is built** (`06d075e`): `GET /trainworld/games` has `shared: {mine, withMe}`, and `friends` in `/trainworld/me` has `shared`, the newest `at` of a game shared with me. Both are left out when there is nothing, so someone who shares nothing gets today's bytes.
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

- **The window asks for the games when it opens**, and ticks, Share and Save wait for that answer. Save sends the whole list, so an old one would put back a friend who left. Today that wait would last until every picture is in, so **`refreshAccountGames` ends when the list is in** and says whether it came; the pictures follow on their own, one run after another, so none is fetched twice. A request still under way when the window opens is shared, not asked again: its list is at most that one request older than the window, and someone who leaves in that moment is the same case as someone who leaves while the window is open.
- **It can't share** a game that isn't in `accountList.games`: it gives the slot's own reason (`whySentence`, too big or damaged) or "Save this game first." If another version on the card is the shared one, the window is about that one.
- **Unticking someone asks first** (her 12-01: kicking has a prompt), one question for all of them at Save. Stop sharing and Leave ask too, with `Confirm` from `Friends.tsx`. When everyone has left, the game stays shared until the owner stops it: hover and window say so.
- **The delete question** of a shared game gets one more line. "Open on another device" is not shown for a shared game, nor when `writer` is `friend` or `shared`: it would be untrue.

**Names of friends of friends.** In A4 a friend only ever sees the owner's name, so nothing waits on her answer. The server already sends an empty name for a stranger; A6 and A5 have texts for that. **A yes changes**: `turnPerson` on the server gives every name on the map, `withMe` rows get `people`, the row could read "From Alice, with Cleo", and the window tells the owner that everyone sees each other's names. About 20 lines.
## 2. New text: where each goes (keys `withFriends.*`)
**The wording is in `notes/T-5138-texts.txt` and nowhere else**; the middle column is its line there. In the window, `with` shows only when the ticked list isn't there.

| Key | Line in the texts file | Where |
|---|---|---|
| `title` | Icon's hover and the window's title | both |
| `with`, `nobody` | Once it is shared; If everyone left | icon's hover, window |
| `about`, `aboutCopy` | In the window, its two sentences | top of the window |
| `daily` | Only if it's on Community daily | under them, if `dailyOn` for this game's share |
| `limit`, `share` | Under the list; Button, the first time | window (later the button is Save, reused) |
| `removeQuestion`, `remove` | Taking someone off | asked at Save |
| `stopQuestion` | Stopping | asked at Stop sharing |
| `heading`, `from`, `leave` | Heading; On the game's row | Saved games, start menu |
| `leaveQuestion` | Leaving, with {game} only | asked at Leave |
| `dot` | Dot's hover | second line of the dock button's hover; the row's dot |
| `deleteToo` | Deleting a shared game | under both delete questions |
| `notFriend`, `cantAdd` | Someone picked isn't a friend now; already on 20 games | window, for the codes `gone` and `cant-add` |

Reused as they are: Save, Stop sharing, Cancel, Loading…, Save this game first., No name, and the Friends, server down and too many tries texts. She reviews them before the switch, not before landing. "Share network" (public) stays as it is. New keys get a `context.json` note; other languages wait for the release batch.
## 3. The list: where, when, cost
- `cloud.ts AccountList` gains `shared?`. `listGames` passes it on, so the clock worker has it too. `accountGames.ts` keeps its one signal. Rows show only this build's channel (`isOtherChannelGame` on `facts.channel`).
- **No release with A4 alone may share.** `sharingOn` is false in the build, except against the local test server (`?acct=local`), until the last of A5 to A7 lands and takes that condition out (`T-5138-A5-plan.md`). The config has one answer for every page, so a page with only A4 would share games it then can't save.
- `game/withFriends.ts` (new): `sharingOn` (the line above, and config `trainworldShared` true; false means down, and counts as off), `sharedAs(ids)`, `shareWith(game, people)`, `leaveShared(map)`, the seen mark and the dot. An answer to PUT or DELETE replaces `shared`. A list asked for before that answer arrives late and keeps the newer `shared` (a counter, as `friends.ts` has).
- A row's facts come from another player's page: each is used only if it has its own type, or an altered page could break the panel. `SlotThumb` must not be used: without a picture it says "Nothing built". `SlotTitle` shows no cloud for these rows, or it would offer to add them to my account.
- **The dot** counts only rows that are shown, so a game of another channel never gives one: a shown row's `at` is later than the one kept in localStorage per account. `/me`'s time draws nothing. If it is later than both the kept one and the list's newest, the page asks for the games once for that time, and the rows decide. An open panel with a fresh list keeps the newest `at` of all its rows, hidden ones too; a row keeps its dot until the panel closes. `friends.ts` writes `friendsState` whole and must keep `shared`.
- **Cost**: sharing nothing, no extra request on load or when a panel opens, and today's bytes. The list comes with the games (start menu, Saved games opened), the time with `/me` (load, sign-in, hourly, Community opened). Someone with a new shared game: 1 for the games. The window: 2 (games, friends). Share, Save, Stop, Leave: 1 each.
**Readers** of what moves. `accountList`: `SavesPanel.tsx` 166, 481, 619; `AccountPanel.tsx` 175, 183; `community.ts` 215; `accountGames.ts` 44, 49, 57, 62, 106, 110, 152, 159, 175, 189, 190. `friendsState`: `account.ts` 342, 349, 414, 760; `friends.ts` 41, 66; `Community.tsx` 388, 420. `refreshAccountGames`: `SavesPanel.tsx` 388, 681; `AccountPanel.tsx` 184; `accountGames.ts` 191, 203, 290; none waits for its end. Owners stay `accountGames.ts` and `account.ts`. **Edit time**: nothing. **Derived state**: none but the seen mark. **Goals, track rules**: none touched. **Deletes**: none; nothing is replaced.
## 4. The server against the design
1. No `/take`, `/release` or `/copies`: `check` has `want` and `done`, and turn copies sit in the game's `backups` with `tier: "turn"`. No `/picture`. The page picks the turn's id. New refusals: `marked`, `not-owner`, `no-rev`, `turn-used`.
2. The lists don't say whose turn it is, and a friend isn't told who else is on the map. `check` names one holder (`who`); the design's `here` list isn't there (its section 6 wanted it for building at once). A friend can be on 20 maps (`cant-add`).
3. **While shared, the owner's own `PUT /games/<id>` is always `elsewhere`**, so today's game stops saving it, in the browser too, and says another device has it. So the switch can't go on before A5, nor A4 alone be released able to share (section 3).
4. Turn copies: `GET .../backups/<k>` takes 0 to 9 now, but the game's `fetchBackup` still asks for 0 to 3 only, so it lists them and can't open them. For A7.
## 5. What A5 needs
`T-5138-A5-plan.md` has it, and replaces the outline that stood here. To keep in mind there: **a missing row doesn't mean "taken off"; only `gone` from the server does.** The list also loses rows when the server can't read its file or the owner's games, and a page open across a server restart isn't told. In A4 that only hides rows.
## 6. Proof, without an account of hers
- **Server**: built from the branch's commit with `go build -o <scratch>/shonei.exe .`, run in an empty scratch folder on 127.0.0.1:8083 as `T-3850-plan.md` "The local server" has it, plus `SHONEI_SHARED_MAPS=1` and `SHONEI_COMMUNITY_NO_WAIT=dev:map-a,dev:map-b,dev:map-c`. The orchestrator hosts it if the builder's sandbox can't. Made-up dev accounts only; the page is opened with `?acct=local`. A scratch script signs the three in, names them, turns friends on and makes map-b and map-c friends of map-a, not of each other. map-a uploads the typical save.
- **One run, two browser profiles**: (1) a shares a game it isn't playing with b and c; b reloads: the dock has the dot after one request for the games, and the row after opening Saved games. A game marked as another channel's gives neither. (2) b leaves; a, whose page still has the old list, opens the window: c alone, and Save doesn't put b back. (3) a unticks c and saves: the question comes, then the game is no longer shared, since an empty list stops it. (4) Shared with b again, then b is blocked: no row and no tick. (5) Server stopped: Share gives the server down text and keeps the ticks. (6) Server without the switch, page reloaded: nothing anywhere.
- **Requests counted** in each step from the page's own log: map-c before it is on any list, and step 6, make no `/trainworld/shared` request and as many `/me` and `/games` as master. Screenshots: the window and the row, at desktop width and 375 px.
- **Commands**: `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`, `npm run test:ts --prefix trainworld/app src/game/accountGames.test.ts` (one more case: a second call asks again while a picture is still coming), and `t988-cloud.mjs` once, since `cloud.ts` changes (it starts its own server on 8083, so stop this one first). No new standing check. No changelog item until the switch goes on.
**What the player will see**: nothing. **Not asked for** (left out; the orchestrator brings them to her with the texts): a line in "Remove friend" and "Turn off friends" saying shared games end too; a picture on a friend's row; a notice when you are taken off a game.
**Size**: about the Friends game half (313 lines, `bd6f6af65`), one landing, 60 to 75 minutes, Sonnet: the calls are made here. If it must be cut: first the list, window and delete line, then the rows, Leave and the dot.
**Files**: the list for the launch is in `T-8650-plan.md`, its only copy.
