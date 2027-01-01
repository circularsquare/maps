# Second check of T-5138-A4-plan.md, 2027-01-01, by reading only
Against maps `1d10ac5fe` (T-8643) and shonei-server-shared `2b16623`.

**The first check's points**
- Signing out or changing account: mended. `accountList` is emptied when `accountId` changes and a late answer is dropped (`accountGames.ts:104-114` and the effect after `settleNow`); `api()` drops late answers to Share and Leave too.
- `/me` made cheaper: mended (`trainworld_friends.go` `friendsBadge`, `trainworld_shared.go:368`). Same bytes for who shares nothing: mended (`:400`).
- A4 released without A5: mended, `sharingOn` is false in the build until A5. Dot for a game of another channel: mended, only shown rows count.
- **Save puts back someone who left: not quite.** The window opens from Saved games, which has just called `refreshAccountGames` itself. While that runs, a second call gets the same promise (`accountGames.ts:107`), and it ends only
  after the pictures of every game not in this browser are in, one by one (`:111`). So the window asks nothing new, its ticks can wait many seconds the first time, and its list can be older than the window.
  Fix: `listing` ends once the list is in, and the pictures follow outside it. If a list request is under way when the window opens, ask again after it. It is a few lines and nothing else waits on that promise.

**The lists as the server sends them: right.** Both lists come whenever one has a row, and the key is missing otherwise. `sharingOn` needs the config's `trainworldShared` to be true, so a missing key is read as "nothing shared" only then.
`shared.json` is found unreadable only at a server start, so a page open across one can lose its rows while its config still says true. In A4 that only hides them, and the server takes the owner's saves as if unshared. A5 must not take a missing row as "taken off": only `gone` says so.

**Out of date, to change before a builder reads it**
- The server step is built (`06d075e`), so that part can go. Section 4 point 4: `backups/<k>` takes 0 to 9 now; only the game's `fetchBackup` still asks for 0 to 3. Section 4 point 1 lacks `turn-used`, section 5 that the page picks the turn's id.
- The table in section 2 still has old wording in six places (what friends get, Community, Stop, Leave, delete, the friend on 20 games). Leave the keys and places, take the texts out: one copy, in `T-5138-texts.txt`. Leave's question has no {name} now.

Otherwise it is the simplest: one list with the games, one signal, nothing that A5 throws away.
VERDICT: wrong: the window's fresh list is the one Saved games already asked for, and it waits for all the pictures; end `listing` when the list is in
