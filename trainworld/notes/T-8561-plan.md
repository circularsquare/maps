# T-8561 plan: shared maps, server part one: who may open a map

Written 12-31 from the code: shonei-server at `f485e5e`, the game's master, design `notes/T-5138-design.md` (task A1 of its table).
Nothing was run. Anita, 12-31: "shared maps: yes we can start now switched off". Every server deploy waits for her own yes.
All code is in `C:\Users\anita\projects\shonei-server` (Go). No game code, no player text, no changelog item, no wiki page.

**The rule:** you can open a map only while its owner is your friend and has you on that map's list. Exceptions: none.

## 1. What is in this part

1. In: the owner puts up to 5 friends on a map's list or takes them off, each side lists its shared maps, a friend can leave, a friend can
   download the newest save. Four requests, one small file on the server, one function that decides access.
2. Not in: turns, a friend saving, check-ins, who is building, turn copies, going back, the map's picture, the "new" dot, anything in the game.
3. So nobody but the owner can write to a map, through the save route that exists today, which this part doesn't touch.
4. It stands alone: "let a friend look at my private map" is complete, and `go test` tries it with made-up players, no game and no live server.
5. Later parts need from it: the map id, `access` (it knows nothing of turns), a record with room for `turn` and `by`, and the list's rows.

Smaller was considered: without the download there is nothing for the access rule to guard, so nothing worth testing.

## 2. The design against the server's code today

| Design says | Today | So |
|---|---|---|
| Removing a friend (`part`) also takes them off the map lists | Can't be done there: `part` runs under `friends.mu`, the last lock, "nothing is called while holding it" | No hook. A place on a list counts only if it is **newer than the friendship** (section 3). Same result, nothing to keep in step |
| Hooks in game delete and account delete end access | Access already ends without them: a deleted game isn't in the owner's index, a deleted account is `none` in `relation` | The two hooks only tidy the file. If one is missed, nobody gets in |
| Every row shows "people, whose turn" to everyone | Two friends of the owner may have blocked each other. Showing names would tell them about each other | A friend sees only the owner's name. **Part two must settle** what a watcher sees when the builder is someone they blocked: I'd show "player", as hidden names do |
| `GET .../save` "as `handleGameGet`" | That function takes the account from the caller's own token | A new 15-line read beside it. The live route stays as it is |
| "The check already parses the header", so refuse a save with `modded` | It reads the outer shape only, on purpose (T-5840: a save format change needs no server change) | For A3: have the page send `modded` and the mode in the upload's meta. Not in this part |
| A modded friend takes the map off the boards | Still true. Since `a862be8` (T-8264) a modded game keeps its figures, unlisted | No change |
| Turn copies cost at most 5 x 6 MB, on the owner's account | The biggest account already holds 189 of 256 MB (12-27) | For A3: turn copies must give way before the player's own save is refused, and `bytes`, `files` and `trainworld_expire.go` must count them |
| After "Friends deployed" | Friends is committed (`fc8ce53`), not deployed | Fine for building and testing. Friends must be on before this can be switched on |
| Limits: 6 MB a save, 256 MB and 50 games an account, 2 GB a day, 40 GB in all | Correct. The API doc still says 8 GB and 128 MB, the server's CLAUDE.md 4 MB, 128 MB and 16 GB | Corrected in the same edit |

## 3. How it works

**Stored**: `trainworld/community/shared.json`, written whole at each change (temp file, sync, rename), like `friends.json`:
`{"v": 1, "maps": {"<map id>": {"owner": "<account>", "game": "<game id>", "people": {"<account>": <added at>}}}}`.
About 250 bytes a map. No names, no save bytes, no copies. The map id is `noriRandom(12)`; game ids are unique only within one account.

**Kept for** as long as it is shared. The record goes when the owner empties the list, deletes the game, or deletes the account. A person's entry
goes when the owner unticks them, they leave, or they delete their account. An ex-friend's entry stays, without effect, until the owner's next
change to that map. The nightly encrypted backup takes the file with the rest of the folder (7 days, as the privacy page says).

**Access**, one function: `access(me, map)` answers `owner`, `friend` or `none`.
- `owner`: the map's owner is me.
- `friend`: I am on its list, `relation(me, owner)` is `friend`, and my "added at" is not older than the friendship.
- The friendship's age is the later of the two yeses' times: a new `friendsSince(a, b)` beside `word` in `trainworld_friends.go`. Those times
  are set once, and ending a friendship deletes both, so becoming friends again never brings a map back.
- Everything else is `none`: unfriended, blocked either way, owner banned, owner's account gone, friends turned off, taken off, left.
- `none`, a deleted game, an unknown id and a malformed id all give the same bytes: 404 `gone`.
- The list, the limits and the download all go through it.

**Requests**, all signed in, all behind `friendCaller(needOn)`: 401, then 503 `broken`, 409 `off`, 403 `banned`, as Friends answers.

| Request | Who | Does | Limit per address |
|---|---|---|---|
| `GET /trainworld/shared` | anyone with friends on | `{mine: [{map, game, people: [{id, name, flag, at}]}], withMe: [{map, name, facts, rev, savedAt, saveBytes, level, at, owner: {id, name, flag}}]}` | 60/min, 30 at once |
| `PUT /trainworld/shared` `{game, people: [friend ids]}` | the game's owner | sets the whole list; empty stops sharing. Answers the GET's body | 60/hour, 20 at once |
| `DELETE /trainworld/shared/<map>/me` | a friend on the map | leave. Answers the GET's body. For the owner: `gone` | with PUT |
| `GET /trainworld/shared/<map>/save` | owner, friend | the newest save's bytes, `X-Rev` and `X-Saved-At` (`writeTwSave`) | 20/min, 10 at once |

- `id` is the Friends id, never the account id. `mine` lists only people who have access now, and leaves out a map nobody can open.
- `withMe` is newest save first and leaves out maps whose game is gone. A map name the filter refuses is sent empty.
- `PUT`: a game id that isn't in the caller's own index is 404 `no-game`. Someone who isn't a friend now is 404 `gone`, and nothing changes. A person who
  already has access keeps their date; anyone else gets now. Twice the same id counts once.
- Body at most 4 KB. The server never reads `facts` or the save. **The game must treat both as a stranger's**, as with a Community copy.

**Limits**: 5 people a map (`people-full`), 20 maps shared with one person (`cant-add`, Friends' word; they free one by leaving), 20,000 maps in
all (507 `server-full`, about 5 MB of file and a little more memory). No limit for the owner: the 50 games an account may have is one.

**Locks**: `shared.mu` comes last, like `friends.mu`, and nothing is called while holding it. Published records are never changed, a change
builds the next map and publishes it once it is on disk, so readers take the map and let go. Friends' store has the same shape. I copy the
pattern (about 60 lines) and don't make one shared helper, since Friends is reviewed and waiting to go live. The builder's report names the copy.

**Derived state**: none. Names, revs and access are read fresh at each call.

## 4. What it costs on the server's plan

Plan: 2 vCPU, 2 GB memory, 1 TB of traffic out a month, uploads free, a 50 GB volume for games. Measured 12-27: traffic heading for 410 GB a
month, games 25.9 GB (alert at 34.4, stop at 42.9), memory 0.94 GB. Save sizes from the design: typical 111 KB, big 1 MB, 6 MB at most.

| Per active map | Typical | Big | At the 6 MB limit |
|---|---|---|---|
| This part, stored | 250 bytes | same | same |
| This part, traffic a month (**guess**: 2 friends, each opens it once a day) | 7 MB | 60 MB | 380 MB |
| Maps until traffic reaches our 500 GB warning line | 13,000 | 1,500 | 240 |
| All of step A, traffic a month (**guesses**: 3 people an hour a day, 10 loads a day, 800 bytes a check-in) | 46 MB | 310 MB | 1.9 GB |
| All of step A, stored (5 turn copies) | 0.6 MB | 5 MB | 31 MB |

No extra bill until traffic passes 1 TB. The first thing to run short is traffic, and only if big maps are common: about 290 big maps in full
use reach the warning line. Nobody knows yet how many people will share. Switched off: nothing.

## 5. What can go wrong

**General rule: the server keeps one newest save per map, takes writes from one place, and never merges.** In this part that place is the owner.

| Case | What happens |
|---|---|
| Two people edit at once | A friend's page has nowhere to send edits: there is no write request, and a friend's save under the same game id lands in their own account, as today. The owner on two devices: today's `elsewhere` and `moved` |
| The owner changes the list on two devices | The last list wins whole; both answers show the list as it is |
| Older game version | The row carries `level`, the save level of the build that sent it. The game compares before downloading and says to reload; its loader refuses a newer save anyway. Writing: today's `newer` |
| Connection lost | Nothing is held open. A list change is on disk before it is answered, and sending it again gives the same result |
| Someone not invited | 404 `gone`, the same bytes as a map that never existed |
| Friend removed while looking | Their next request is `gone`. What they already downloaded can't be taken back |
| Map grows past 6 MB | The owner's save is refused `too-big`, as today. Friends keep getting the last one that fit, and `savedAt` shows its age |
| Deploy in the middle | The server is away for some seconds, every page asks again, everything is on disk. This part keeps nothing in memory but request limits |
| `shared.json` can't be read | These four requests answer 503 and the file is never overwritten. Saves, Friends and Community go on |
| Account deleted while a list is being written | After the write, anyone gone is taken out again, as `settleFriends` does |

## 6. The switch

- `SHONEI_SHARED_MAPS=1` in `/opt/shonei/shonei.env`, read at start. It also needs Friends on (`friendsOn`), which needs Community on.
- Off (the default): all four requests answer 404, `/noritetsu/config` is **byte for byte what it is today** (`trainworldShared` is added only when
  on), `/trainworld/me` is unchanged, no file is made, the two delete hooks find nothing and write nothing. The only differences: one more
  line in the start log, and the four addresses' 404 is JSON. No released game calls them.
- The file is read with the switch off too, so an account deleted meanwhile still goes out of it.
- **A tester** runs the server on this PC with `SHONEI_SECRET=local SHONEI_DEV=1 SHONEI_COMMUNITY=1 SHONEI_FRIENDS=1 SHONEI_SHARED_MAPS=1`,
  `TRAINWORLD_DIR` and `NORITETSU_DIR` in a scratch folder, and two dev sign-ins on `SHONEI_COMMUNITY_NO_WAIT`, as T-3850 did. The go tests need none of that.
- No list of testers for the live server: until a game with the buttons is out, switching it on there shows nobody anything.

## 7. Steps

One builder (Opus: access rules, where a wrong answer is quiet). Friends' server part was about 1,090 lines; this is about a third.

0. `git status` in shonei-server is clean, and `go test ./...` passes there before any edit. Write down its count and time (498 tests at `fc8ce53`).
1. `friendsSince`; the store in `trainworld_shared.go`: load, unreadable means refuse, change, `deleteGame`, `deleteAccount`. Both deletes do nothing on a nil store.
2. `access`, the view, the four handlers, the routes.
3. The lines outside the new file: the `shared` field, `initTwShared` after `initTwFriends`, the account hook beside `s.friends.deleteAccount`, the game
   hook beside `s.community.deleteGame` at the end of `handleGameDelete`, the config field, `twRoutes`, the lock order comment.
4. Tests, then docs: "Shared maps" in `docs/trainworld-api.md` with the table above, a short paragraph in `CLAUDE.md`, the switch in
   `deploy/README.md` after Friends', and the old limits corrected (section 2's last row).
5. The whole suite once with the switch on: for that run only, `newTwServer` attaches a switched-on store. Undo it and run again.
6. A second model reads the diff for one question: can anyone without access tell that a map exists, or read it?

**Tests**, `trainworld_shared_test.go`, on `frFixture`, `frJoin`, `frBefriend` and `putGame` as they are:
- `TestSharedAccessTable`: each way to have no access (unknown id, malformed id, stranger, friend not on the list, taken off, left, unfriended, friends again,
  blocked by either, owner banned, owner deleted, game deleted, owner turned friends off and on) gives the same bytes on download and leave, and no row in
  the list. Owner and listed friend get the exact bytes `/games/<id>` gives the owner. A banned caller gets 403.
- `TestSharedWholeWay`: share, both lists, leave, share again, stop, over a restart. No account id in any answer, and no other friend's name in a friend's.
- `TestSharedPutRefusals`: not my game, not my friend, 6 people, the 21st map for one person, the total. Nothing is written on a refusal.
- `TestSharedFriendCannotWrite`: PUT on the map's save is 405; a friend's PUT, claim and delete under the same game id leave the owner's files alone.
- `TestSharedOff`: switch off, Friends off, Community in preview: 404 four times, config's bytes the same as with no shared store, deletes still clean the file.
- `TestSharedFiles`: unreadable is 503 and never overwritten; a failed write changes nothing; account deletion takes out owner and person, also
  when it races a change.
- Existing: `twRoutes` gets three paths, `TestTwEveryRouteIsRateLimited` four calls (so its `+11` becomes `+12`). No other expected result changes.

**Done command** (PowerShell, no network, no deploy, one at a time):
```
go -C C:\Users\anita\projects\shonei-server vet ./...
go -C C:\Users\anita\projects\shonei-server test ./...
```
Both pass, and `gofmt -l` on the changed files prints nothing.

**Stop and report** if an existing test needs another change than the one named, if a live route's code has to change beyond the hook lines, or if access
can't be decided without taking `gamesMu` and `friends.mu` together.

**Production files**, all in `C:\Users\anita\projects\shonei-server`. This is a bold line and not a heading because `tasks.py launch` refuses
a plan whose block names shonei-server; start the builder by hand, as for T-8173, with a brief that allows writing there:
- `trainworld_shared.go` (new)
- `trainworld_shared_test.go` (new)
- `trainworld_friends.go`: `friendsSince` (new)
- `trainworld.go`: `twServer`, `initTrainworld`, `deleteAccount`, `twRoutes`, `registerTrainworldRoutes`, the lock order comment
- `trainworld_games.go`: `handleGameDelete`, one line
- `noritetsu.go`: `handleConfig`
- `trainworld_test.go`: `TestTwEveryRouteIsRateLimited`
- `docs/trainworld-api.md`, `CLAUDE.md`, `deploy/README.md`

In the maps repo: nothing but this note. Readers of what changes: `deleteAccount` is called by noritetsu's account delete, `handleGameDelete` by its route,
`twRoutes` by the CORS and rate limit tests. No route or field a released game reads changes.

## 8. Commit, deploy, take back

- **Commit**: one commit in shonei-server, separate from the maps repo, explicit paths, one sentence with (T-8561). By the orchestrator after the review.
- **A trap**: `deploy.ps1` builds whatever is in the folder, committed or not. While this is half-built, a deploy for 0.6 would ship it. So start
  it when no deploy is due that day, and look at `git status` there before any deploy.
- **What a deploy carries**: everything committed. Four earlier commits are not pushed (Friends, the 6 MB saves, modded scores, 2 GB a day). I did not check
  which of them the live server already runs.
- **Deploy**: `.\deploy\deploy.ps1` from that repo, on Anita's yes, never overnight. Nothing goes into `shonei.env`. Afterwards the start log says
  `[shared] 0 maps on file, on=false, broken=false`, and `/noritetsu/config` compared with a copy saved before the deploy shows no `trainworldShared`.
- **Take back**: once it is on, remove the line from `shonei.env` and restart; the lists stay on disk and come back with it. The code itself: `git revert` the
  commit and deploy. An older server ignores the file. An account deleted meanwhile would stay in it as a bare id that opens nothing.
- **Before it is ever switched on**: Friends is live, the game's part is out, and `privacy.html` and `terms.html` have their lines (A8).

## 9. For Anita

1. **Should this part go out, switched off, in the same server deploy as Friends for 0.6?** Nothing changes for players either way. I'd say yes if it is
   built and reviewed before that deploy, otherwise it waits for the next parts. I wouldn't stop the server just for this.

Not a question now, comes with the share window's text (A4): a friend gets the whole save, with the map drawings and money history that Community copies
leave out, and can keep a copy for good.

Decided here, easy to change: 20 maps shared with one person, 20,000 in all, friends don't see who else is on a map, no picture yet.

## After the check (orchestrator, 12-31; overrides the above)

Notes/T-8561-check.md passed it with fixes; all six are taken:
- The limit of 20 maps per friend is asked only for people an edit adds, so an owner can still edit a list with a friend at the limit.
- `friendsSince` counts whole seconds; the access test moves the clock before befriending again.
- `mine` leaves out a map whose game is gone, as `withMe` does.
- The switch is read before the method: off, every method answers 404. On, `PUT .../save` answers 405 before looking the map up.
- The suite's second run with the switch on turns it on only where friends are attached (`frFixture`); say so in the test.
- The builder's launch by hand allows `go` and `gofmt` in shonei-server.
Built after the server deploy for 0.6, never in its folder before it. The check couldn't read shonei-server itself (it used the copy at fc8ce53): the
builder compares the named functions with the code first.
