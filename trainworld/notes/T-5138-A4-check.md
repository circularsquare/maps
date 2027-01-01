# Check of T-5138-A4-plan.md, 2027-01-01, by reading only
Server files: shonei-server-shared at `80e31b0` plus its uncommitted landing 2. Game files: `trainworld/app/src`.

**1. Server step: holds, with one change.**
- Same bytes: yes, if the key is left out whenever both lists are empty after filtering (an ex-friend still on a list has to get today's bytes too). Ask `sharedWork()` first (`trainworld_shared.go:422`): it covers the switch, a missing store and a broken one.
- "Returns before it looks up anyone" is new work: today `sharedView` calls `sharedWorld` with nothing near (`trainworld_shared.go:368-385`).
- Locks: fine. `handleGamesList` has let go of `gamesMu` by then (`trainworld_games.go:873-875`), and `handleMe` of `s.mu` before the badge. `sharedView` must never move inside either. I found no response cache on the two routes.
- **`/me` should not call `sharedView`**: that reads the games index of every owner (up to 20) from disk under `gamesMu`, only for a time. `friendsBadge` already has my circle in `friendWorld` (`trainworld_friends.go:611`). Loop over `shared.read()`, keep the maps where `sharedWith(m, me)`, take the newest `m.People[me]`. Keep it after the off and banned return.

**2. The switch before A5: right.** `trainworld_games.go:1140` refuses the owner's save, also with `force`; the page then gives way (`slots.ts:361`, `:372`) and autosave stops here too. The first refusal after opening can pass silently (`slots.ts:436`, `:441`, `cloud.ts:467`); A5's list should name it.
- Before the switch nobody can get there: with it off every shared route is 404 (`trainworld_shared.go:691`), by hand too, and `isShared` is false.
- The way in is later: A4 goes out in one release, A5 comes in another (or in a beta first), and the switch goes on while pages with only A4 are in use. The config has one answer for all pages. So A4 and A5 go out in the same release, or `sharingOn` stays false in the build until A5. Owners' old open tabs still stop saving on the day, which A5 has to accept or handle.

**3. Who sees what: one leak, in the game.**
- **Signing out or changing account doesn't empty the list.** `tokenGone` (`account.ts:286`) and the other-tab listener (`:748`) leave `accountList` as it is; it goes only at the next refresh (`accountGames.ts:105`), and stays if the server can't be reached. A refresh under way for the old account is reused and written for the new one (`:106-109`). The next person on that browser would see friends' names, their games and the dot. The fault is there today for one's own games. Fix: empty `accountList` when the account changes and drop an answer asked for by another account, as `friends.ts:28` and `account.ts:336-339` do.
- The server side is right: both directions of friendship, blocks and bans are asked each time (`:270-279`), a hidden name goes out as the placeholder, `origin` is removed, and a friend gets only the owner's name.
- Small: `/me` counts games of another channel, whose rows are hidden, so the dot can point at nothing until the list is opened. And Save sends the whole list: someone who left while the window was open is put back. Ask for the list again when the window opens.

**4. Simpler: only the `/me` loop above.** A5 throws nothing away: the list, window, rows and dot stay, and Open is added to the row. One list with the games is the right shape.

VERDICT: wrong: signing out or changing account leaves the last account's shared list on the page (point 3); the rest holds, with `/me` made cheaper and A4 not released without A5
