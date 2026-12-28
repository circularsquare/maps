# T-3850: friends. Build plan

**Call made mid-build, 12-28 13:06 (orchestrator, to t3850):** About the plan's local try: your sandbox can't start the server, so I host it. It runs on http://127.0.0.1:8083 with friends on (committed code fc8ce53), dev sign-in, friend-a and friend-b without the 60 minutes, and the inbox key local-inbox-word. Never stop it. For step 6 (the flag off) ask me with a question when you reach it, and I restart it without friends. If you can't host the inbox page on 6198 yourself, ask in the same way. Read notes/T-8173.md too: it lists where the server does more than the plan says.

**Call made mid-build, 12-28 13:13 (orchestrator, answering t3850's question 1):** Done: your tree's inbox page is on http://localhost:6198/ (open http://localhost:6198/?server=http://127.0.0.1:8083/ with the key local-inbox-word). Friends stays on at 8083 until your step 6 question. Question: "Please host the inbox page from my worktree trainworld/tools/feedback-inbox at localhost:6198 for step 5. The sandbox cannot keep a server alive across calls. Keep friends enabled on 8083 until my separate step 6 question."

**Call made mid-build, 12-28 13:19 (orchestrator, answering t3850's question 2):** Hand back now with Fate: left: the game run. I resume you at once, and the runner then opens a fresh game on your present code, on a new port it tells you. 8083 (friends on) and 6198 stay up. A slot from Saved games is fine for the run. Question: "The hosted Vite on 6123 still serves old account.ts without friendsState after navigating to acct=local. Friends tab setup timed out before testing the feature. Please restart Vite for my tree as CLAUDE.md describes, keep 8083 friends on, and confirm how to continue the one game run. I would use play.mjs reload and open a writable slot from Saved games."

**Call made mid-build, 12-28 13:20 (orchestrator, to t3850):** A fresh game on your present code should now be open for you, on the port this run gives you. First check that the page's account.ts has friendsState; if it hasn't, hand back at once and say so. Then do the plan's local run, steps 1 to 5, against 8083 (friends on; inbox page on http://localhost:6198/?server=http://127.0.0.1:8083/, key local-inbox-word), open the game with acct=local, and ask me with a question when you reach step 6: I restart the server without friends then. Take the pictures the plan names and give their full paths.

**Call made mid-build, 12-28 13:29 (orchestrator, answering t3850's question 1):** Done: 8083 runs again on the same data, now with the feedback inbox on as well as friends. Retry step 5, then ask me for step 6 (friends off). Sign-ins should still hold; if not, sign in again. Question: "Steps 1-4 passed. Step 5 setup is blocked. On localhost:6198 the Community pending request returned 1 reported person waiting, but GET trainworld/inbox/threads?full=1 returned 404 so the app stays locked with the inbox is off on this server (no admin key set). Can you enable the feedback threads inbox on 8083 as well as friends, preserving data? I would retry step 5 after that and ask again for step 6. The key works for pending."

**Call made mid-build, 12-28 13:30 (orchestrator, answering t3850's question 2):** 8083 runs with friends off and Community on, same data. Reload now and finish step 6. Then the landing gates, and report. Question: "Ready for step 6. Step 5 passed after enabling feedback, including Hide name and Keep. Please restart 8083 with friends off and Community still on, preserving data, and tell me when to reload."

**Call made mid-build, 12-28 13:36 (orchestrator, to t3850):** Review findings in C:\Users\anita\projects\maps\artifacts\trainworld\review\t3850-T-3850-final-20261228133356182692-neon.md. Check each finding against the code, fix the real ones and name the others.

**Call made mid-build, 12-28 13:37 (orchestrator, to t3850):** The local server runs again on 8083 with friends and the inbox on, same data, for one short look after the three fixes: opening a friend's network and closing it again comes back to the Friends tab with everything still there, and a search result stays while requests refresh. Then report.

**Call made mid-build, 12-28 13:40 (orchestrator, answering t3850's question 1):** Hand back as before, with Fate: left: the short look. I resume you at once with a fresh game. 8083 (friends and inbox on) and 6198 stay up. Question: "All three fixes are in my tree. Vite on 6199 still serves the previous Friends.tsx with !setting?.name instead of the null guard, verified via the hosted page. Please refresh Vite for the short look, or advise if I should hand back for a fresh game as before. Can you also keep 6198 available to unhide the test name if needed?"

**Call made mid-build, 12-28 13:42 (orchestrator, to t3850):** A fresh game on your present code should now be open, on the port this run gives you. Check first that the served Friends.tsx has the null guard; if not, hand back at once. Then the short look: opening a friend's network and closing it comes back to the Friends tab with everything still there, and a search result stays while requests refresh. 8083 has friends and the inbox on, 6198 the inbox page (key local-inbox-word). Then report with Fate: done.

**Simpler than the last plan, and planned here:**
1. Each person has at most one word about another person: `yes`, `no` or `block`. Two yeses are a friendship and a lone yes is a request, so there are no separate lists to keep in step, and asking and accepting are the same call.
2. The automatic mute at 3 reports is gone. Requests carry no text, are limited to 10 a day, and anyone can block. Three people together could have muted someone they know.
3. The Friends tab is one more view of Community's own browser, so the cards and the opened network need no changes. The request dot needs no route of its own: the count rides on `/trainworld/me`.

Checked on 2026-12-28 by reading shonei-server at `efc018b` and today's game code. Nothing was built or run. A second model's six faults (`notes/T-3850-check4.md`) were checked against the server's code the same day: all six hold, and one rule, "What someone is to me", settles the first five. Find each place by its function name; line numbers are where it was that day.

## Settled by Anita

- Friends is off until a player turns it on. Search is by whole display name, only among people who have it on.
- No friend codes, and no Add friend button on shared networks.
- Reporting is quiet: the reported person is never told.
- The server deploy waits for her word.
- Private messages are decided after friends is out. Their old plan (landings 2a and 2b, limits, texts) is in `git show d3f3341c2:trainworld/notes/T-3850-plan.md`.

**The one rule:** only people who turned friends on can be found or asked. Everyone else gives the same answer as a name that doesn't exist.

## Landings

| | What | Minutes | Goes live |
|---|---|---|---|
| 1a | Server, `C:\Users\anita\projects\shonei-server` (Go) | 50 | on Anita's yes to the deploy |
| 1b | Game, `trainworld/app`, and Anita's inbox page | 55 | with the next game update, after 1a |

- 1a is its own task, T-8173, for a builder allowed to write in shonei-server: `brief.py` refuses shonei-server paths in a trainworld task. The task's text and files are under "T-8173, ready to paste".
- 1b is built after 1a's code is in shonei-server, since it is tried against it. It doesn't need the deploy.
- 1b changes `en.json` and `context.json`, so it takes its turn with other tasks that do, and needs a translation batch before the publish.

## The model

- `says[a][b]` is `{w: "yes" | "no" | "block", at}`. A block also keeps `name`, the person's name at that moment, so the Blocked list never shows a later name.
- **Friends:** both say yes. This never expires.
- **Request:** a lone yes less than 30 days old, and the other person has no live word about the asker.
- **Ask or accept (PUT):** first drop the other's lone yes if it is over 30 days old, then set my yes. If the other's yes is there, we are friends. My earlier `no` is replaced, so a mistaken decline can be undone by search.
- **Decline (DELETE when they asked me):** store my `no`, live for 30 days. Their yes stays, so they still see "Asked". If they ask again while my `no` is live, nothing shows to me until it ends.
- **Remove friend (DELETE when we are friends):** drop both yeses.
- **Block:** set my `block`, drop their yes about me. Their `no` or `block` about me stays. **Unblock** drops my block only.
- **Turn off:** drop every yes by me and about me. My blocks and nos stay, and so do other people's about me, so switching off and on gets around nothing.
- One function ends a friendship, `part(a, b)`, used by remove, block, turn off, and account deletion. T-5138 (shared editing) needs that one and `relation` below; build nothing else for it.
- **Id:** a random 12-character id (`noriRandom(12)`) made at the first turn-on and kept until the account is deleted, because other people's Unblock needs it. The account id is never sent to a player.

**What someone is to me: one function, `relation(me, them)`.** Every list, count, limit and route uses it, and nothing else decides who can be seen. The first line that fits wins:

| Relation | When |
|---|---|
| `none` | they are me, or their account is gone |
| `blocked` | my word about them is `block` |
| `none` | they are banned from Community |
| `friend` | we both say yes |
| `none` | either of us has friends off, their word about me is `block`, or their name is empty, refused by `isProfane` or hidden (`names.hides`) |
| `request` | their yes is live and I have no live word about them |
| `asked` | my yes is live |
| `stranger` | everyone else: can be found and asked |

| Used by | Relations it takes | Any other relation |
|---|---|---|
| find | `stranger`, `asked`, `request`, `friend` with the name typed; a hidden or refused name never matches | left out |
| the view's four lists | `request`, `asked`, `friend`, `blocked`, one list each | left out |
| `requests` in `/trainworld/me` | `request` | not counted |
| `view=friends` | `friend` | left out |
| ask or accept, `PUT <id>` | `stranger`, `request`; `asked` and `friend` change nothing | `gone` |
| decline or remove, `DELETE <id>` | `request` (stores my `no`), `friend` (`part`) | `gone` |
| `PUT <id>/block` | `stranger`, `asked`, `request`, `friend`; `blocked` changes nothing | `gone` |
| `DELETE <id>/block` | `blocked` | `gone` |
| report | `request`, `friend` | `gone` |
| every limit on friends, requests, asks and blocks | the same relation, counted from the side whose limit it is | not counted |

What follows from it:
- A banned friend answers `gone` everywhere, exactly like one who blocked me, turned friends off or deleted their account. The two yeses stay, so they come back if the ban is lifted.
- The Blocked list ignores bans on purpose: a person vanishing from it would give the ban away.
- A friend whose name is hidden or refused stays a friend, shown as `player` with no flag, and can still be removed, blocked or reported.
- A limit counts exactly what its owner's list shows, so reaching one says nothing about anyone hidden. Someone unbanned can put a list over its limit; it stays over until it shrinks.
- An account deleted while an older server ran shows nowhere, though its id is still in the file.
- Names, flags and shared-network counts are always read live.

## Interface

All player routes need the noritetsu bearer token (`authed`), sit inside `noriCORS`, and answer 404 when the flag is off. Bodies go through `decodeNoriBody` (4 KB). Errors that the game tells apart use `writeTwCode`: `{"error": "...", "code": "..."}` plus the extra fields listed. `<id>` matches `^[a-z2-9]{12}$`; anything else is 404 `gone`.

**Flag.** `SHONEI_FRIENDS=1` in the environment, read once at start in `initTwFriends`, and only with `SHONEI_COMMUNITY=1` (not `preview`). `GET /noritetsu/config` then has `"trainworldFriends": true`, unless the store is broken. Otherwise the field is false.

**Person:** `{"id", "name", "flag"?, "shares", "reported"?}`. `shares` is the number of that person's visible networks. `reported: true` when my report on them is still open.

**View**, the answer of every successful call except find:

```
{"on": true,
 "requests": [person],   newest first
 "asked":    [person],   newest first
 "friends":  [person],   by name
 "blocked":  [{"id", "name"}]}   by name
```
With friends off: `{"on": false}` and nothing else.

| Method and path | Body | Success | Codes |
|---|---|---|---|
| `GET /trainworld/friends` | | view | `banned`, `broken` |
| `PUT /trainworld/friends` | `{"on": bool}` | view | on: `need-name`, `bad-name`, `too-new`, `banned`, `broken`. Off: `banned`, `broken` |
| `GET /trainworld/friends/find?q=` | | `{"people": [person]}`, at most 20, by name then id | `off`, `banned`, `broken` |
| `PUT /trainworld/friends/<id>` | none | view (ask or accept) | `off`, `banned`, `bad-name`, `gone`, `ask-daily`, `ask-waiting`, `friends-full`, `cant-add`, `broken` |
| `DELETE /trainworld/friends/<id>` | | view (decline or remove) | `off`, `banned`, `gone`, `broken` |
| `PUT /trainworld/friends/<id>/block` | none | view | `off`, `banned`, `gone`, `blocks-full`, `broken` |
| `DELETE /trainworld/friends/<id>/block` | | view | `off`, `banned`, `gone`, `broken` |
| `POST /trainworld/friends/<id>/report` | `{"reason": "offensive" \| "bothering" \| "other"}` | view; a second report while one is open changes nothing | `off`, `banned`, `gone`, `bad-reason`, `broken` |
| `GET /trainworld/community/list?view=friends&offset=` | | the same answer as `view=newest`, 12 per page | 401 signed out, 409 `off`, 400 when the flag is off |

| Code | Status | When |
|---|---|---|
| `need-name` | 400 | no display name |
| `bad-name` | 400 | my own name is refused by the filter or hidden by the moderator |
| `bad-reason` | 400 | the reason isn't one of the three |
| `too-new` | 403 | under 60 minutes played (`accountPlayedEnough`); extra `played`, in seconds |
| `banned` | 403 | Community ban on the caller |
| `gone` | 404 | no such id, or a relation this route doesn't take. The same bytes in every case |
| `off` | 409 | the caller hasn't turned friends on |
| `ask-daily` | 429 | 10 new asks today (UTC) |
| `ask-waiting` | 409 | I have 20 `asked` |
| `friends-full` | 409 | I have 100 `friend` |
| `cant-add` | 409 | they have 100 `friend`; or, when this is a new ask, 50 `request` |
| `blocks-full` | 409 | I have 500 `blocked` |
| `broken` | 503 | the file couldn't be read at start, or this change couldn't be saved |

Rules for these:
- **Order of checks for `PUT <id>`:** `off`, `banned`, `bad-name`, `gone`, nothing to change (answers the view), `friends-full`, `cant-add`, then for a new ask only `ask-waiting`, `ask-daily`. It is an accept when their yes is live, also after my own `no`, and a new ask otherwise.
- Someone they declined doesn't count in their 50 requests. This gives no decline away: a person still waiting stops at "nothing to change" before the count is read.
- The day's ask count is kept in memory, like the day's shares in `twCommunity.days`. A restart forgets it.
- **Find:** `twSearchFold(q)` must equal the whole folded name. Under 1 or over 40 characters gives an empty list. It reads the names in one pass, like `ownersNamed`.
- `PUT {"on": true}` when on, and `false` when off, change nothing and answer the view.

**`GET /trainworld/me`** also answers `"friends": {"on": bool, "requests": n}` beside `board` when the flag is on and the store works. `n` counts `request`. A banned caller gets `on: false, requests: 0`.

**Limits per IP address** (`newIPLimiter`; its 429 has no code):

| Calls | Rate | Burst |
|---|---|---|
| `GET /trainworld/friends` | 60 a minute | 30 |
| find | 20 a minute | 10 |
| all PUT and DELETE | 60 an hour | 20 |
| report | 20 an hour | 5 |

The `friends` view of the list uses the list's existing limiter.

**Anita's inbox** (her key, inside `serveCommunityInbox`; with the friends flag off, `people` is left out and the `person` routes answer 404):
- `GET .../pending` adds `"people": n`, the number of people the next call lists.
- `GET .../reported` adds `"people": [{"id", "account", "name", "hidden", "reports": [{"reason", "at", "name"}]}]`, latest report first: everyone with an open report whose account still exists and isn't banned. `name` in a report is the person's name when it was made. Who reported is never sent.
- `POST /trainworld/inbox/community/person/<id>/keep` clears the reports. `.../ban` does what Ban on a share does, then clears the reports. Both 204; 404 for anyone not in that list.
- Hide name uses the present `POST /trainworld/inbox/names/hide {"account", "name"}`.
- One mail per reported person until Anita decides: `mailFeedback` on the first open report only, `Kind: "community"`, link `twInboxLink + "community"`, message `Reported player: <name> (<reason>)`.
- `GET /trainworld/inbox/names` rows get `"friends": true` for someone with friends on.

## Landing 1a: server

**New file `trainworld_friends.go`**
- `twFriends` holds the store, its mutex, `broken`, the flag, the day counts. `twServer` gets `friends *twFriends`. `initTwFriends` is called in `initTrainworld` right after `initTwCommunity()` (381). The file is loaded whether or not the flag is on, so an account deleted while friends is switched off is still removed from it. The flag decides only the routes, the `/me` field and the config field.
- The handlers, `relation`, `part`, `registerTwFriendsRoutes` (called at the end of `registerTwCommunityRoutes`, 2441).

**Changes in present files**

| File | Change |
|---|---|
| `trainworld.go` `twServer` (327), `initTrainworld` (373), lock order comment (50-53) | the new store, last in the lock order |
| `trainworld.go` `deleteAccount` (586) | call `friends.deleteAccount` beside `community` and `names` |
| `trainworld.go` `handleMe` (693) | the `friends` field |
| `trainworld.go` `twRoutes` (1098) | the new paths, with id `abcdefgh2345`, and the two `person` inbox paths |
| `trainworld_community.go` `handleCommunityList` (1785) | `view=friends`: copy the set of `friend` accounts first, then `selectLocked` with view newest and `match` = owner in the set. City, seed and search are ignored |
| `trainworld_community.go` `handleInboxAct` (2325) | move the ban into `banAccount(acct) error`, used by both kinds of Ban |
| `trainworld_community.go` `handleCommunityPending` (2237), `handleCommunityReported` (2256), `serveCommunityInbox` (2363) | people |
| `trainworld_names.go` `namesInUse` (237), `twInboxNameRow` | include anyone with friends on or with an open report, else Anita couldn't hide their name |
| `noritetsu.go` `handleConfig` (719) | `trainworldFriends`, beside the other flags (760-768) |
| `noritetsu.go` | `accountGone(id) bool`, taking `s.mu` like `loginsOf` (174). False when the accounts store is broken (323, 330), so an unreadable accounts file never makes everyone look deleted |
| `docs/trainworld-api.md` | a Friends section after Community (556); additions to the inbox (779), names (798) and store (879) sections |
| `CLAUDE.md` | one Friends bullet beside the Community ones (291-309) |
| `deploy/README.md` | `SHONEI_FRIENDS` |

**Storage**
- One new file, `<TRAINWORLD_DIR>/community/friends.json`, beside `mod.json` and `names.json`:

```
{"v": 1, "people": {"<account>": {"id": "...", "on": true,
   "says": {"<account>": {"w": "yes", "at": 0, "name"?: "..."}},
   "reports": [{"by": "<account>", "reason": "...", "name": "...", "at": 0}]}}}
```
- **Who writes it:** only `trainworld_friends.go`. `removeStrays` (793) looks only in the drawings, saves and previews folders, so it leaves the file alone.
- **Writing:** the whole file at each change, with `writeFileSynced`, under the store's mutex. Change copies of the people touched and swap them in only after the write succeeds, so a failed write changes nothing and answers `broken`. The expected size is well under a few MB.
- **Damaged file:** the store is marked broken, every route answers 503, the config flag is false, and the file is never overwritten. A missing file is an empty store.
- **Lock:** `friends.mu` is taken last and nothing else is called while holding it. Read names, bans, playtime and share counts before or after it, never inside. `relation` is a plain function over the words and a small table of facts (gone, banned, name, hidden). To answer: copy the words of the people involved, release, read their facts, then decide. To change something: the same, then take the lock again, decide once more on the words as they are now with those facts, and write. A missing fact counts as gone.
- **Community's own store broken** (`community.on()` false): the bans are unknown, so friends answers `broken` too, and the config flag is false.
- **A request while an account is being deleted:** after each write, release the lock and check `accountGone` for both people. If one is gone, call `friends.deleteAccount` for it. `handleAccountDelete` (992) removes the account before it calls the stores, so one of the two always cleans up.
- **Deleting an account** removes the person's entry (id, words, reports about them), every other person's word about them, including blocks, and the reports they made. If that write fails, the removal stays in memory, is logged, and goes out with the next write.
- **Expiry:** a lone yes and a `no` after 30 days, a report after 90 days. Ignored when read, dropped when the file is loaded and at each write.
- **Finding who has a word about me** goes through all people with one map lookup each. That is fast enough for tens of thousands, so there is no second index.
- **An older server** never reads or writes the file, so a rollback only hides the feature and it all returns with the newer server. An account deleted during a rollback stays in the file, and `relation` and the inbox leave it out. The file itself isn't cleaned automatically: a lost accounts file would then wipe everyone's friends.
- **Backup:** `deploy/shonei-backup.sh` takes the whole folder, so the file is in it with no change.

**Checks for 1a** (from `C:\Users\anita\projects\shonei-server`, in Git Bash, Go at `C:\Program Files\Go\bin`):

```
gofmt -l .
go vet ./...
go test ./...
```
`gofmt` must print nothing. The last full test run on record took 35 s.

Tests, in `trainworld_friends_test.go` with the helpers `ctFixture`, `ctPlayer`, `ctPlayed`, `ctShare`, `ctAdmin` from `trainworld_community_test.go`:
1. The relation table, row by row, as one table test. Then every route that takes an `<id>`: the same bytes for no such id, off, blocked me, banned, and deleted, each also when they were my friend before. Find: the same empty answer for those and for a hidden name.
2. Two people ask at once: one friendship, no request left.
3. Off and on again keeps a block and a decline, and ends friendships and requests.
4. An ask that races an account deletion leaves nothing (run it with the deletion between the write and the check).
5. A damaged file: 503, and the file's bytes don't change. A failed write changes nothing in memory.
6. Times: a yes at 31 days is gone, a friendship at 31 days isn't, a report at 91 days is gone.
7. Each limit in the table of codes. With them: someone with 50 requests can still be the one I accept, banned people and declined requests don't count, and a friend with a hidden name can be removed.
8. `view=friends`: only friends' visible networks, paged, 401 signed out.
9. Report, one mail, Keep, Ban, and a friends-only name that can be hidden from the Names inbox.
10. Account deletion, with the flag on and off: the account id is nowhere in the file. An id left in the file whose account doesn't exist shows in no list, no count and no inbox row.
11. Flag off, and flag on with Community in preview: 404 and no config flag.

`TestTwEveryRouteIsRateLimited` (`trainworld_test.go:379`): add the calls, and its `len(twRoutes)+8` becomes `+11`, since `friends`, `friends/<id>` and `friends/<id>/block` have two methods each. This change of an expected number is approved here. `cors_test.go` picks up the new paths from `twRoutes` by itself.

**Deploy, only on Anita's yes:** put `SHONEI_FRIENDS=1` in `/opt/shonei/shonei.env`, then `deploy/deploy.ps1`. The flag can go on with the deploy: older games ignore it. Emergency stop: take the line out and restart; open pages then get a plain error, and the data stays.

## Landing 1b: game

**`game/account.ts`**
- `AccountConfig` gets `trainworldFriends?: boolean`.
- New exported signal `friendsState: {on: boolean; requests: number} | null`. `loadBoardSetting` (331) sets it from the same `/me` answer. It goes null wherever `boardSetting` does (285 and 737).
- **How often the game asks:** `/me` is already read at load and at sign-in, which costs nothing new. Besides that: when Community opens, and once an hour while the page is visible. Both only when `friendsState.on`. The hourly timer starts in `startAccount` (678) and calls `loadBoardSetting`. A request waits 30 days, so more often gains nothing. `startFeedbackWatch` stays as it is.

**`game/friends.ts` (new)**
- Types `Person`, `FriendsView`. Signal `friendsView`. `friendsOn()` = `communityOn()` and `trainworldFriends`.
- One call function: does the request, puts the answered view in `friendsView`, and updates `friendsState`. The game never merges anything itself.
- `loadFriends`, `turnOn`, `turnOff`, `findPeople`, `ask`, `drop`, `block`, `unblock`, `report`.
- Errors: its own codes first, then `plain(e, "friends")`:

| Answer | Text |
|---|---|
| `gone` or `cant-add` when asking or accepting | `This person can't be added right now.` |
| `gone` from any other call | no text: load the view again; they are no longer in it |
| `ask-daily`, `ask-waiting`, `friends-full` | their own texts, below |
| `blocks-full` | `Too many tries. Try again later.` (reused; nobody meets it in normal play) |
| `off` | no text: load the view again, which shows the switched-off panel (turned off on another device) |
| 404 without a code | `Community is down right now. Try again later.` (reused) |

**`game/community.ts`**
- `ShareView` gets `"friends"`.
- Export `plain` and widen `act` to `"share" | "like" | "report" | "friends"`: `too-new` with `friends` gives the new text.
- `fetchShares` needs no change: the server ignores city and seed for this view.

**`ui/Community.tsx`**
- `Browse` (284): `friends` goes last in `views` when `friendsOn()`, its label with the dot. It is `paged`. The place picker and the search box are hidden for it, as for `bookmarked`.
- In that view `<Friends />` comes first. Everything under it (the heading `Shared by friends`, the cards, the loading, empty and error lines, the pager) shows only when signed in, switched on and with at least one friend. Otherwise none of it is drawn and the list isn't fetched; without that, `rows` stays null and the page says it is loading for good. It is fetched again when the set of friends changes. Its empty text is `Your friends haven't shared a network yet`.
- `Card` stays as it is. `Detail` (its `ReportAsk` at 275) only passes the title and reasons. Neither is exported.
- `ReportAsk` (380): export it, with `title: string` and `reasons: [R, string][]` as props, its first reason picked. `Detail` passes today's title and reasons, so nothing changes there.
- `CommunityButton` (399): the dot, and while it shows the hover is `New friend request`. All four callers get it: `Leaderboard.tsx`, `SavesPanel.tsx`, `SettingsTab.tsx`, `StartMenu.tsx`. Reuse `.fb-dot`; it sits at the corner of its parent, so the button needs `position: relative`, as `.fb-open` has.
- `Community` (365): on opening, `loadBoardSetting()` when `friendsState.on`.

**`ui/Friends.tsx` (new)**, the people part. From the top:
1. **Signed out:** `Sign in to add friends` and the reused `Sign in` button, which opens the account panel (`accountOpen`).
2. **Banned:** only the reused ban text.
3. **Off:** the two sentences and `Turn on friends`. When `boardSetting` has no name or says `nameHidden`, a name field above the button, the same as in `ShareAsk` (424-452): `Name to show`, 24 characters. With `nameHidden`, the reused line about a hidden name goes above it. The button then calls `setDisplayName` first and `turnOn` second. A `need-name` answer shows the field and no error; `bad-name` shows the field and the reused `Please pick a different name.`
4. **On:**
   - the search field (`FindInput`), sent on Enter and 600 ms after typing stops; results under it
   - `Requests`: people who asked me, with `Accept`, `Decline`, `Block`, `Report`; then people I asked, with `Asked`. Left out when both are empty
   - `Your friends`: `Remove friend`, `Block`, `Report`; or `No friends yet`
   - `Blocked`: `Unblock`. Left out when empty
   - `Turn off friends` at the foot
- A person's row: `Named` from `ui/Flag.tsx` (name and flag), the count of shared networks when it isn't 0, then the buttons. A found person has `Add friend`, or `Asked`, or `Accept` if they asked me, or no button if already a friend. That comes from `friendsView`.
- `Reported` replaces `Report` when `reported` is set.
- The questions before Turn off, Remove and Block use the `confirmation` dialog look through one small component in this file (`useModalDialog`, as `ReportAsk` does). The game's own confirmation (`ToolNotes.tsx`) belongs to the open game and isn't there on the start menu.
- Styles go in `ui/community.css`, on the present classes where they fit.

**Inbox page** (`trainworld/tools/feedback-inbox/index.html`)
- `loadPending` (507): with `people = p.people || 0`, the tab's number, the page title's number and whether the line above shows all go by shares plus people. The line is made of the parts that aren't 0, joined with ` · `: today's sentence for shares, still counting only shares, then `1 reported person waiting` or `2 reported people waiting`. Older servers send no `people`, and nothing changes.
- `loadShares` (714): reported people come first, then shares. New `personRow` next to `shareRow`: name, the tag `hidden name`, the reasons counted like a share's, `reported as "<old name>"` when a report's name differs, and the account.
- Buttons `Keep`, `Hide name` (only when there is a name that isn't hidden), `Ban`. Ban asks first, like a share's: `Hide everything of theirs and stop them sharing or using friends?` with `Ban account` and `Not now`.
- `nameRow` (577): `friends` joins the list of where a name is used.

**Version pairs**

| Case | What happens |
|---|---|
| Older game, newer server | ignores the flag; requests wait up to 30 days |
| Newer game, older server or flag off | no Friends tab, no dot, no calls |
| Beta build | no Community, so no friends |

## Texts

Reused strings keep their exact wording. Where a reused key's note in `context.json` says "shared network" only (`community.report`, `community.reported`, the report dialog's), widen the note. New keys go under `friends.*`, each with a note.

**New, in the game**
- Tab: `Friends`
- Headings: `Requests`, `Your friends`, `Shared by friends`, `Blocked`
- Signed out: `Sign in to add friends`
- Off: `Friends can see each other's shared networks here. People with friends on can find you by your name and see your flag.`
- Buttons: `Turn on friends`, `Turn off friends`, `Add friend`, `Accept`, `Decline`, `Remove friend`, `Block`, `Unblock`
- After asking: `Asked`
- Search field: `Find by name`, its hover `Type the whole name`, no result `Nobody found`
- Count: `{count, plural, one {# shared network} other {# shared networks}}`
- Empty: `No friends yet`, `Your friends haven't shared a network yet`
- Turning off: `Turn off friends? Your friends list and requests will be deleted.` with `Turn off`, `Keep on`
- Removing: `Remove {name} from your friends?` with `Remove friend`, `Cancel`
- Blocking: `Block {name}? They can't find you or send you requests.` with `Block`, `Cancel`
- Reporting: `Report {name}?` with `Offensive name`, `Bothering me`
- Dot hover: `New friend request`
- `You can turn on friends after playing with an account for 60 minutes.{known, select, yes { You've played {time}.} other {}}`
- `That's 10 requests today. Try again tomorrow.`
- `You have 20 requests waiting. Try again when one is answered.`
- `You have 100 friends. Remove one first.`
- `This person can't be added right now.`

**Changed, in the game** (`accountPanel.deleteQuestion`)
- old: `Delete your account? Its games, its leaderboard entries and its noritetsu rides go too. Games in this browser stay.`
- new: `Delete your account? Its games, its leaderboard entries, its friends and its noritetsu rides go too. Games in this browser stay.`

**Reused, unchanged:** `Sign in`, `Name to show`, `Report`, `Reported`, `Something else`, `Send report`, the report dialog's `Cancel`, `Please pick a different name.`, `Your name was hidden from others by a moderator. You can pick another.`, `This account can't use Community.`, `Community is down right now. Try again later.`, `Too many tries. Try again later.`

**Privacy page** (`app/public/privacy.html`; set Last updated to the day of the publish)
- "With an account" list, a new item after the Community one (it ends about line 92): `If you turn on friends: your friends, requests, blocks and reports.`
- "What other people can see", a new paragraph after the one on shared games (it ends at 106): `Friends is off until you turn it on. While it is on, other players with friends on can find you by your whole display name and see your flag and how many networks you share. No other player sees your friends list or who you blocked. The person you report is not told.`
- "How long things are kept", after the sentence on feedback: `A friend request goes after 30 days without an answer. A report about a player goes when Anita has looked at it, or after 90 days.`
- "Deleting your data": `Turning friends off deletes your friends list and requests. Your blocks stay, for when you turn it on again.` In the account list (159-160), `friends, requests, blocks` after `feedback`.

**Terms page** (`app/public/terms.html`, Community section, after "send made-up scores."; Last updated too): `Do not harass people, pretend to be someone else, or ask other players for personal details.`

"Whole display name" and not "exact", because upper case and accents don't have to match.

**Changelog** (area community): `you can add friends in Community and see the networks they share`

**Inbox page**, read only by Anita: the wording under "Inbox page" above.

## Trying it together, for 1b

Budget row: App logic. That is the typecheck and one game run, here with one screenshot of the Friends tab.

```
npm run check --prefix trainworld/app
node trainworld/checks/i18n.mjs
```
Then whatever gates the brief lists.

**The local server.** From `C:\Users\anita\projects\shonei-server`, with `<dir>` a new empty folder in your scratch folder (this writes nothing in the repository):

```
go build -o <dir>/shonei.exe .
```
Copy `traders.json` into `<dir>`. First see that nothing answers on `http://127.0.0.1:8083/noritetsu/config`. If something does, it is another agent's: stop and say so, never close it. Start `shonei.exe` with `<dir>` as its working folder, hidden and in the background, with:

```
SHONEI_SECRET=local-check  SHONEI_DEV=1  SHONEI_ADDR=127.0.0.1:8083
SHONEI_COMMUNITY=1  SHONEI_FRIENDS=1
SHONEI_COMMUNITY_NO_WAIT=dev:friend-a,dev:friend-b
SHONEI_FEEDBACK_ADMIN_KEY=<any made-up word>
```
All its files land in `<dir>`. With no mail settings it sends no mail. `NO_WAIT` skips the 60 minutes for the two test accounts. `checks/t988-cloud.mjs` (48-66) does the same start and is the pattern to copy. Stop only the process you started.

**The run.** Your own Vite on the port in your brief (6100-6199, which the server allows), opened through `checks/play.mjs start ... --query 'acct=local'`. The account panel shows a test sign-in field against such a server.
1. Sign in as `friend-a`, open Community, Friends: the switched-off panel has a name field. Give a name and turn on. Build a small line and share the network.
2. Sign out, sign in as `friend-b`, turn on with another name. Find `friend-a`'s name in other capitals, press Add friend: it says Asked.
3. Back as `friend-a`: the dot is on the Community button and the tab. Accept.
4. As `friend-b`: the friend and their network are listed, and the card opens. **Screenshot here.** Report, then Block: friend and network are gone.
5. The inbox page of your tree: `venv/Scripts/python.exe -m http.server 6198 --bind 127.0.0.1 --directory trainworld/tools/feedback-inbox`, then `http://localhost:6198/?server=http://127.0.0.1:8083/` with the made-up key. The person is listed; Hide name and Keep work. Stop that small server after.
6. Restart `shonei.exe` without `SHONEI_FRIENDS` and reload the game: no Friends tab, no dot, no call to `/trainworld/friends`.

No new standing check in either landing. What could quietly break is on the server, and `go test` runs before every deploy there.

**Order at release:** server deploy, then the translation batch and the game publish.

## T-8173, ready to paste

- T-8173 [P3] {L:community} Friends, the server part
  - Context: Landing 1a of notes/T-3850-plan.md, read from the top through "Landing 1a: server". In C:\Users\anita\projects\shonei-server (Go), so the builder must be one allowed to write there; `brief.py` refuses it. The game part (T-3850, landing 1b) is tried against this code. The deploy waits for Anita's yes.
  - Goal: With `SHONEI_FRIENDS=1`, two accounts can turn friends on, find each other by whole name, ask, accept, and list each other's shared networks. Someone who is off, banned, deleted or has blocked you answers the same as someone who doesn't exist. With the flag off nothing changes for players. `go test ./...` passes.

T-3850 then gets `{after:T-8173}` and keeps landing 1b.

**Production files of T-8173**, from `C:\Users\anita\projects\shonei-server` (a bold line and not a heading, because the launch tool reads every heading with those words):
- `trainworld_friends.go` (new)
- `trainworld_friends_test.go` (new)
- `trainworld.go`: `twServer`, `initTrainworld`, `deleteAccount`, `handleMe`, `twRoutes`, the lock order comment
- `trainworld_community.go`: `handleCommunityList`, `handleInboxAct`, `banAccount` (new), `handleCommunityPending`, `handleCommunityReported`, `serveCommunityInbox`, `registerTwCommunityRoutes`
- `trainworld_names.go`: `twInboxNameRow`, `namesInUse`
- `noritetsu.go`: `handleConfig`, `accountGone` (new)
- `trainworld_test.go`: `TestTwEveryRouteIsRateLimited`
- `docs/trainworld-api.md`, `CLAUDE.md`, `deploy/README.md`

## Production files

- `trainworld/app/src/game/friends.ts` (new)
- `trainworld/app/src/game/account.ts#AccountConfig`
- `trainworld/app/src/game/account.ts#loadBoardSetting`
- `trainworld/app/src/game/account.ts#tokenGone`
- `trainworld/app/src/game/account.ts#startAccount`
- `trainworld/app/src/game/community.ts#ShareView`
- `trainworld/app/src/game/community.ts#plain`
- `trainworld/app/src/ui/Friends.tsx` (new)
- `trainworld/app/src/ui/Community.tsx#Browse`
- `trainworld/app/src/ui/Community.tsx#Community`
- `trainworld/app/src/ui/Community.tsx#Detail`
- `trainworld/app/src/ui/Community.tsx#ReportAsk`
- `trainworld/app/src/ui/Community.tsx#CommunityButton`
- `trainworld/app/src/ui/community.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/app/public/privacy.html`
- `trainworld/app/public/terms.html`
- `trainworld/tools/feedback-inbox/index.html`
- `trainworld/docs/ui-windows.md`
- `trainworld/docs/code-map.md`

VERDICT: simplest
