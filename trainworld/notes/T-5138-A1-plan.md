# T-5138 A1 plan: who may open a shared map (T-8561)

Written 12-31 against shonei-server `a4b2ee0` and maps master `cb898d80c`. Read only: nothing was built, run or sent. It keeps the model of
`T-8561-plan.md` and the six fixes of `T-8561-check.md`, and replaces both for the builder. New here: section 1's last six rows, the owner's
access without Friends, two cuts, and where the work lives. The turn is `T-5138-A2-plan.md`.

**Invariant: you can open a map only if you own it, or its owner is your friend now and put you on its list since you became friends.**
One function answers it, and every route, list and limit goes through it.
Nothing simpler works: without the list, every friend sees every map; without the date, ending a friendship and starting it again would reopen old maps.

## 1. The design against today's code

| Design says | Today | So |
|---|---|---|
| Ending a friendship (`part`) takes people off the lists | `part` runs under `friends.mu`, the last lock, "nothing is called while holding it" | No hook. A place on a list counts only if it is not older than the friendship |
| Build after Friends is deployed | `fc8ce53` is committed, not deployed | Build and test now, on a branch (section 5) |
| A row shows "people, whose turn" | Two friends of one owner may be strangers, or have blocked each other | A friend's row names only the owner. A2 settles the builder's name |
| `GET .../save` "as `handleGameGet`" | It takes the account from the caller's own token | A short read beside it; the live route stays |
| "The check already parses the header" for `modded` | It reads `game`, `format`, `clock`, `level`, on purpose | A3: the page sends `modded` and the mode in `meta` |
| Everything needs Friends on | An owner who turns friends off, or is banned from Community, must still save their own map once A2 closes the old save route | The owner is decided before Friends is looked at |
| The old `claim` answers `elsewhere` and old tabs stop autosaving | `cloud.ts` `claim` reads every 409 as "moved" and says nothing to the player | A2 leaves `claim` alone and refuses only the old `PUT`, which old tabs do handle |
| No account ids are sent | `GET /trainworld/games` sends `twGameMeta` whole, so any field added there goes to the owner | A2's "who saved" is a Friends id, never an account id |
| Existing conflict rules carry over | `editedThere` compares edit times stamped by two computers' clocks. Fine for one person, but between two people a slow clock hides real work | A2 goes by version numbers only, and gives A5 the rule |
| (not known then) Daily updates of shared networks | Server `6c9e89f`, game `98cf83c49`. Only the browser with the tick sends one, for its own account's game | No clash. A friend's work goes public under the owner's name with the next update. A4's dialog says so |
| (not known then) Save levels | `storeGameLocked` refuses an older build's save (`newer`), whoever sends it | Kept for friends. The row carries `level`, so the page can say "reload" before downloading |
| Limits | 6 MB a save (4 MB for Community), 2 GB of uploads a day. The API doc still says 8 GB in all | Correct the doc in this landing |

## 2. How it works

**Stored** in `trainworld/community/shared.json`, whole at each change, as `friends.json`:
`{"v":1,"maps":{"<map id>":{"owner":"<account>","game":"<game id>","people":{"<account>":<added at>}}}}`. The map id is `noriRandom(12)`.
It is loaded with the switch off too, so an account deleted meanwhile still goes out of it. An unreadable file answers 503 on these routes and
is never overwritten; everyone's ordinary saves go on.

**`sharedAccess(me, map)`** answers `owner`, `friend` or `none`:
- `owner`: the record's owner is me. Friends off, a ban from Community or an unreadable `friends.json` don't matter.
- `friend`: I am on the list, `relation` says `friend` in **both** directions, and my "added at" is not older than `friendsSince(me, owner)`, the
  later of the two yeses. Those times are set once, and `part` deletes them.
- It builds a `twFriendWorld` from the facts of the two accounts only, as `handleFriendsFind` does, never everyone's circle.
- It is asked before `gamesMu` is taken, because it asks noritetsu for the account and noritetsu's lock comes first.

**What happens when**
- **Game deleted**: `handleGameDelete` takes the record out just before it writes the index. A crash between leaves a game that isn't shared. A friend's next request is `gone`. A restored game has a new id and is not shared.
- **Account deleted**: `deleteAccount` removes maps they own and their place on others' lists. Access has already ended, since `relation` gives `none`.
- **Ended friendship, block, ban, friends turned off**: access ends at the next request, with no code here. The entry stays without effect until the owner's next change to that list.
- **Deleted during a request**: after each write, anyone `accountGone` is taken out again, as `settleFriends` does.

| Request | Who | Does | Limit per address |
|---|---|---|---|
| `GET /trainworld/shared` | signed in | `{mine: [{map, game, people: [{id, name, at}]}], withMe: [{map, name, facts, rev, savedAt, saveBytes, level, at, owner: {id, name}}]}` | 60/min, 30 at once |
| `PUT /trainworld/shared` `{game, people: [friend ids]}` | the game's owner | sets the whole list; an empty one stops sharing and works with Friends off. Answers as GET | 60/hour, 20 at once |
| `DELETE /trainworld/shared/<map>/me` | a friend on it | leave. Answers as GET. The owner gets `gone` | with PUT |
| `GET /trainworld/shared/<map>/save` | owner, friend | the newest save (`writeTwSave`) | 20/min, 10 at once |

- Codes: 401; 404 `gone`; 404 `no-game` (not in my own index); 409 `people-full` (over 5); 409 `cant-add` (a newly added person already has 20 maps; people already on the list are not counted again); 503 `broken`.
- For anyone but the owner, 503 `broken`, 409 `off` and 403 `banned` come **before** the map is looked up, so they are the same for a real and an invented id.
- The switch is read before the method: off, every method is 404. On, a wrong method is 405 before the map is looked up.
- `mine` lists only people who have access now. Both lists leave out a map whose game is gone. A person who has access keeps their date.

**Locks**: list changes hold `gamesMu`, then `shared.mu`, a last lock like `friends.mu`; the two are never nested. Account deletion takes `shared.mu` alone.
**Derived state**: none. Names, versions and access are read fresh. **Edit time**: nothing runs on an edit. **Goals and track rules**: none touched, 0 rows.

## 3. Left out, and what it costs

| Left out | Cost |
|---|---|
| The map's picture for friends | An unopened map's card has no picture |
| A total cap on shared maps (was 20,000) | None expected: 50 games an account, and turning on friends takes an hour of play. The start log prints the count |
| Flags in the rows | The page has them from its Friends list |
| Telling someone a map was shared with them | They see it when they open Saved games |
| Friends seeing who else is on the map | They learn it only from each other |
| One shared helper for the two JSON stores | About 60 lines copied from `trainworld_friends.go`. Friends is reviewed and waiting to go live, so it stays as it is |

## 4. Privacy

- **The owner** learns nothing new: whom they added, and that someone left (they are no longer listed).
- **A friend** learns the map's name, its card facts (cities, cash, lines, day), when it was last saved, and the whole save with drawings and money history, which Community copies leave out. They can keep it for good. A4's dialog says so.
- **Never sent**: account ids, device ids, the owner's own game id, backups, space used, who else is on the map.
- **A stranger** gets the same status and the same bytes for a real map, a deleted one, an invented id and a malformed id. Answer time can differ by a fraction of a millisecond; ids are 12 random characters behind a request limit, so I would not pad it.
- `facts` and the save come from another player: the page treats both as a stranger's, as with a Community copy.

## 5. Where the work lives until 0.6's server deploy

`deploy.ps1` builds whatever is in the folder it runs from, committed or not. So a branch checked out in the usual folder would go live too.
- A branch `tw-shared-maps` from `a4b2ee0`, in its own folder **`C:/Users/anita/projects/shonei-server-shared`**. It has to sit beside `maps`: the tests read `../maps/trainworld`.
- **Agents are refused `git worktree add`, and `agent-tree.mjs` handles only the maps repo.** So Anita runs this once, and `worktree remove` at the end:
  `git -C C:/Users/anita/projects/shonei-server worktree add -b tw-shared-maps C:/Users/anita/projects/shonei-server-shared main`
- A1, A2 and A3 are commits on that branch. Nobody runs `deploy.ps1` from that folder.
- **True at the merge to main**: 0.6's server deploy has gone out and its commit is written in its note; no hotfix of it is waiting; main is merged into the branch and the whole suite passes there; the review found nothing open; `SHONEI_SHARED_MAPS` is not in `shonei.env`.
- After the merge every server deploy carries this code switched off, and each deploy is Anita's yes. Switching on waits for A3 to A8.

## What the player will see

Nothing. The switch is off, no released game calls these addresses, and `/noritetsu/config` keeps today's bytes (`trainworldShared` is added only when on). No strings, no changelog item, no wiki page.

## Tests, `trainworld_shared_test.go` (new), on `frFixture`, `frJoin`, `frBefriend`, `putGame`

1. `TestSharedAccessTable`: unknown id, malformed id, stranger, friend not listed, taken off, left, unfriended, friends again (clock moved first), blocked by either, owner banned, owner deleted, game deleted, owner's friends off and on. Each gives the same bytes on download and leave, and no row. Owner and listed friend get the owner's exact save bytes.
2. `TestSharedOwnerWithoutFriends`: friends off, banned, `friends.json` unreadable. The owner still downloads and can stop sharing; a friend gets the same answer for the real id and an invented one.
3. `TestSharedWholeWay`: share, both lists, leave, share again, stop, over a restart. No account id, device id or other friend's name in any answer.
4. `TestSharedPutRefusals`: not my game, not my friend, 6 people, a 21st map for someone new; editing a list with someone at 20 works. A refusal writes nothing.
5. `TestSharedFriendCannotWrite`: `PUT` on the map's save is 405; a friend's `PUT`, `claim` and `DELETE` under the owner's game id leave the owner's files alone.
6. `TestSharedOff`: the switch off, Friends off, Community in preview. All 404, config unchanged, both deletes still clean the file.
7. `TestSharedFiles`: unreadable is 503 and never overwritten while ordinary saves go on; a failed write changes nothing; account deletion takes out owner and person, also when it races a change.

Expected results that change: only `TestTwEveryRouteIsRateLimited`, 3 paths in `twRoutes`, 4 calls, `+11` to `+12`. An existing test that needs more than that: stop and report.

## Done when

In the branch's folder: `go vet ./...` and `go test ./...` pass (note the count on the untouched branch first), `gofmt -l .` prints nothing, and
a second model has read the diff for one question: can anyone without access read a map, or tell that it exists?

## Deletes

None. `T-8561-plan.md` and `T-8561-check.md` go to notes/archive when this is built.

## Server files

All under `C:/Users/anita/projects/shonei-server-shared/` (`tasks.py` refuses these under the next heading):
- `trainworld_shared.go` (new): `twSharedMap`, `twShared`, `initTwShared`, `newTwShared`, `change`, `deleteGame`, `deleteAccount`, `sharedOn`, `sharedAccess`, `sharedView`, `settleShared`, `handleSharedGet`, `handleSharedPut`, `handleSharedLeave`, `handleSharedSave`, `registerTwSharedRoutes`
- `trainworld_shared_test.go` (new)
- `trainworld_friends.go`: `friendsSince` (new), `friendCaller` (its checks after sign-in become a function both use)
- `trainworld_games.go`: `handleGameDelete`, one line
- `trainworld.go`: `twServer`, `initTrainworld`, `deleteAccount`, `twRoutes`, `registerTrainworldRoutes`, the lock order comment
- `noritetsu.go`: `handleConfig`
- `trainworld_test.go`: `TestTwEveryRouteIsRateLimited`
- `docs/trainworld-api.md`, `CLAUDE.md`, `deploy/README.md`

## Production files

None in the maps repo, so the builder is started by hand, with writing in that folder, `go` and `gofmt` allowed.

## Time and builder

About 20 minutes for an Opus agent (a wrong access rule is quiet), then 10 for the review. Basis: Friends' server part, three times this size, is logged at 17 minutes.

VERDICT: simplest

## After the check (orchestrator, 12-31; overrides the text above)

From `T-5138-A-check.md`:
- **Locks:** never settle, look up a name or build an answer while holding `gamesMu`: `accountGone` and `friendFacts` take `nori.mu`, and an account delete holds that while it
  waits for `gamesMu`, so everyone's sign-in would hang. No `defer gamesMu.Unlock()` in `handleSharedPut`, `handleSharedLeave`, `settleShared` or `sharedView`: unlock, then
  settle and answer. The facts for the 20-map check are read before the lock.
- Both delete hooks do nothing on a nil store (as T-8561 step 1 said).
- The friend's row leaves out `facts.origin`: it is often the owner's own game id.
- `friendCaller` changes outside the switch, so the Friends tests must pass unchanged.
- **Done when, added:** the whole suite also passes once with the switch on, attached in `frFixture`.
