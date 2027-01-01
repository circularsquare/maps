# T-5138: building one map with friends. Design

**Anita, 01-01: everyone building on a shared map sees each other's names**, friends of each other or not. Server (tw-shared-maps) and app show the name where they now leave it out for someone who isn't your friend. Never ask this again.

2026-12-30. Planning only; nothing built or run. "Checked" means read in code or docs today; "supposed" is marked. Decided by Anita: 12-01, not live, the owner wins and can kick with a prompt, others are warned (recorded only in TASKS.md); 12-21, keep taking turns, drop live multiplayer (sweep list, item 22); 12-30, "yeah taking turns fine for first version."

## 1. In plain words

**Is it easy?** Taking turns is fairly easy: most of it exists, because the cloud save already copes with one player on two devices. Building at the same time is not easy. It is several times the work, and city zones don't work as the thing to merge.

| Step | What players get | Size |
|---|---|---|
| A. Taking turns (first version) | The owner shares a map with friends. One person builds, the others watch, the turn is passed on. | 8 tasks, about twice the Friends feature |
| B. Both at once, merged at each save | Two people build in the same map. Each sees the other's work when it saves. | About 7 more, two of them hard |
| C. Live | You see each other's track as it is laid. | About 5 on top of B, and a connection kept open |

**What Friends does today**: nothing a player can see. It is built, and switched off until its server part is deployed. Once on, a player with 60 minutes played opts in, finds someone by whole name, asks, and after a yes the two see each other's *public* networks in one list. No messages, no private sharing, no editing. Today's nearest thing to building together is public: share to Community, the other opens a copy, and the two maps part ways.

**Two cautions**
- People asking for multiplayer probably picture B or C. A should be called taking turns wherever it is announced.
- "One of the most requested": the feedback board has 2 reports under "Multiplayer and shared building" (notes/board-requests.json). I did not count Discord.

## 2. What A can use (checked)

| Exists | Where | Use in A |
|---|---|---|
| Friends, blocks, bans, one function for what two people are to each other, one that ends a friendship | `trainworld_friends.go` `relation`, `part` | who may open a map |
| Each account game has a version number and one writing device; any other device's save is refused (`elsewhere`), as is one built on an old version (`moved`) | `trainworld_games.go` `storeGameLocked`, `handleGameClaim` | the turn |
| The device that lost the game stops autosaving and says so; its unsent changes become a separate version, nothing is lost | `slots.ts` `giveWay`, `openOnAccount`; `cloud.ts` `splitOff` | losing the turn |
| A newer account copy replaces the open one in place, only once it has loaded | `openOnAccount` | receiving the turn |
| Backups: one recent (30 min), one a day old, one a week old, and the last copy that passed the check | `backupsAfter` | going back |
| Limits: 6 MiB a save, 50 games and 256 MB an account, 2 GB uploaded a day, 40 GB in all (the API doc still says 8 GB) | `trainworld_games.go` | enough. The typical test save is 111 KB, the big one 1 MB |

What does not fit yet:
- A game belongs to one account and every route looks only in the caller's own.
- Opening a game takes it from the other device **without asking**.
- A device that lost the game can go on editing, and the edits go nowhere useful.
- The clock's own progress goes up only with the next player change, so passing a turn must upload first.

## 3. Step A in detail

### What each person sees (wording is a draft; the builder lists the final strings for her)

| Moment | Owner | Friend |
|---|---|---|
| Sharing | Saved games, the map's card, **Share with friends**: a list of friends with a tick each, 5 at most | The map appears under **Shared with me**, "Tokyo, from Alice". A dot marks a new one. **Leave** takes it off |
| Opening, nobody building | It opens and it is your turn, nothing to press. A shared map played alone feels like any other | The same |
| Opening, someone building | "Bob is building. You are watching." and **Take over** | "Alice is building. You are watching." and **Ask for a turn** |
| Watching | Pan, inspect, open panels, let trains run. A build click is refused with the same line. "Bob saved 2 min ago" and **Load it**, never by itself, since a big map takes minutes to load | The same |
| Being asked | "Bob would like a turn" and **Hand over** or **Keep building** | The same |
| Losing the turn | "Bob is taking over. Saving your changes", then watching | The same |

### How a turn passes: one rule

A turn belongs to a person on a device. A page with the map open checks in every 20 s; that is also how it hears news. Pressing Take over or Ask always sends the same call, `take`, and the server answers with one of three:

1. **Yours**: nobody holds the turn, or its holder has not checked in for 3 minutes (closed, asleep, offline).
2. **Coming** (at most 40 s): the taker is the owner, or the same person on another device, or the holder has changed nothing for 10 minutes. The holder's page hears it at its next check, uploads everything, clock included, and lets go. If it does not answer in 40 s the turn passes anyway.
3. **Asked**: anyone else. The holder sees the request and decides.

Handing over uploads first, then lets go. The new holder's page loads the newest version before the first edit. Closing the page lets go on a best effort; the 3 minutes cover the rest.
**A page that comes back with changes it never sent**: if the map has not moved on and nobody holds the turn, they go up as usual. Otherwise they become that person's own separate copy, as with two devices today, and a notice says so.

### What the owner can always do

Take the turn. See who has it and who made each saved version. Go back to an earlier copy. Remove a friend, even mid-turn. Stop sharing. Delete the map. Only the owner can do any of these except having the turn.

### What a friend may not do

Rename the game, invite or remove others, go back to an earlier copy, share it to Community, turn on sandbox, or build in a modded page (the modded mark never leaves a save, so one modded friend would take the owner's map off the leaderboards for good). Everything inside the map is allowed: spend, borrow, set fares, delete lines. The server sees only whole save files, so "Bob may build but not delete" could only be asked of Bob's page, not enforced. Earlier copies are the real protection. A friend can always **Make a copy**. That can't be prevented; the copy never ranks, as a Community copy never does.

### Clock, money, scores

- One clock, one purse, both in the save. Time runs only while the person whose turn it is has the map open. Nothing happens while everyone is away. A watcher's clock moves the trains on their screen and is thrown away.
- Points and profit count for the owner only (question 1); a friend's page sends no scores for the map. The map's achievements stay with the map and count for the owner's account only.
- The save also holds a few view settings (currency, hidden lines, home view). On a shared map a friend's page leaves the currency as it found it; the others travel with the map.

### Earlier copies

When a save comes from a different person than the version before it, that earlier version is kept as a **turn copy**: the last 5, with who and when, beside the usual three backups. So a friend who wrecks the map in an hour alone can't push out the copy from before their turn. **Go back to this copy** (owner) makes it the newest version under the same map, and the wrecked one is kept as a turn copy. Worst case 5 x 6 MB on the owner's account, 0.5 to 5 MB for the two test saves.

### Friends removed, and privacy

- Access is asked fresh at every call: on the map's list **and** friends right now (`relation` = `friend`). So unfriending, blocking, a ban, turning friends off and deleting an account all end it with no code of their own. `part` also takes the person off the lists, so becoming friends again does not bring access back.
- If it was their turn, the turn ends and the next save is refused. Their browser drops its copy, unless it holds unsent changes, which become their own copy. This is what happens today to a game deleted on another device.
- A friend gets the whole save, including map drawings and money history, which Community copies leave out. The share dialog says drawings are included. No account ids are sent, only friend ids and display names. `privacy.html` and `terms.html` each need a line.

### Server calls

New file `trainworld_shared.go`; store `community/shared.json`, written like `friends.json`; flag `SHONEI_SHARED_MAPS`, needs friends on. `map id` is a new random id, not the game id: game ids are made by pages and unique only within an account. Record: `{owner, game, people: {account: since}, turn: {n, account, device, since}, wanted, by}`. Last check-in and last change live in memory.

| Call | Who | What |
|---|---|---|
| `GET /trainworld/shared` | anyone signed in | my shared maps and those shared with me: name, facts, version, people, whose turn |
| `PUT /trainworld/shared` `{game, people}` | owner | share, or change the list; an empty list stops sharing |
| `DELETE /trainworld/shared/<map>/me` | friend | leave |
| `GET .../<map>/save`, `/picture` | owner, friend | the newest version, as `handleGameGet` |
| `POST .../<map>/check` `{device, n, edited}` | whoever has it open | the check-in. Answers `{rev, savedAt, by, here: [...], turn, wanted}`, a few hundred bytes from memory |
| `POST .../<map>/take`, `/release` `{device, n}` | owner, friend | the rule above; release is also Hand over |
| `PUT .../<map>/save` | the turn's holder | today's multipart body plus turn number `n`. Goes through `storeGameLocked` |
| `GET .../<map>/copies`, `POST .../<map>/back` `{rev}` | owner | turn copies and going back |

- **One function decides access**: `mapAccess(me, map)` gives owner, friend or none; none is 404, the same bytes as an unknown id.
- `n` goes up with each new holder. A save with an old `n` is `409 elsewhere`, and **no `force` gets past it** on a shared map.
- **The owner's older open tabs** use the old `/games/` routes. While a game is shared, `claim` and `PUT` there obey the turn too and answer `elsewhere`, which those builds already handle by stopping autosave. Without this an old tab would take turns silently.
- `storeGameLocked` takes the account for both storage and daily upload. Split it: space counts for the owner, uploads for the sender.
- A save from a friend whose header has `modded` or a new `mode` is refused. The check already parses the header.
- `PUT /score/<game>` is refused for a game the caller only has through sharing.
- Load: one small check every 20 s per open shared map (100 people is 5 a second, from memory), plus the same uploads as solo play.

### In the game

- **Watching is the existing "given way" state plus one thing**: edits refused at the clock worker's one entry for edits (`handleMessage`), settings and money edits included, so no tool can slip past. No second kind of read-only game.
- A shared map is an ordinary slot. `SyncRecord` gains the map id and turn number; `cloud.ts` picks the routes from it in one place. `settleSlot` and `openOnAccount` ask for the turn where they claim today.
- Undo history starts again when a turn begins, as on any load (checked: a save holds no undo).
- The map must be on the owner's account and under 6 MiB; else the dialog says why it can't be shared.

### Tasks, in order (S, M, L; Friends' server half and game half were about an M each)

| # | Task | Size | After |
|---|---|---|---|
| A1 | Server: shared maps, people, `mapAccess`, list, leave, reads; hooks in `part`, game delete, account delete; tests | M | Friends deployed |
| A2 | Server: turns (`check`, `take`, `release`), saving with `n`, old routes obey the turn, `by`; tests of every row of the rule | M | A1 |
| A3 | Server: turn copies, going back, modded, sandbox and score refusals; API doc | S | A2 |
| A4 | Game: Share with friends, Shared with me, Leave, the dot | M | A1 |
| A5 | Game: the turn in the clock worker and cloud save: check-in, watching refuses edits, upload before letting go, load the newest, unsent changes become a copy | L | A2, A4 |
| A6 | Game: who is building, Take over, Ask, Hand over, Load it, on desktop and phone | M | A5 |
| A7 | Game: earlier copies with who and when, going back; no scores or achievements from a friend's page; a friend's copy marked so it never ranks (today's mark needs a Community share id) | S | A3, A5 |
| A8 | Two browsers against a local server, each row of the rule and each way a turn can break; privacy, terms, wiki, `ui-windows.md`, `architecture.md` | S | all |

A5 is where a mistake loses someone's work: give it the strongest builder and a second review. One server deploy (A1 to A3, flag off), then the game, then the flag. Each is Anita's yes.

### What can go wrong

- A turn passes before the last upload arrives: the 40 s wait, then the separate copy. Test with the network cut.
- Someone leaves the map open and walks off: the 10 minutes.
- Server restart: whose turn it is is on disk; every holder counts as just checked in.
- One friend has a newer game version than the other: the older page is refused (`newer`, exists today) and must say "reload to get the update".
- A big map takes minutes to calculate trips after each hand-over. A real annoyance that A can't remove.

## 4. Step B, and why zones are the wrong unit (checked unless marked)

- **Track, lines and stations are not kept by zone.** The save is one network. A line can cross many zones, track crosses zone edges, and zones are often small (England has 50). I did not count how many lines of the two test saves cross an edge.
- **Work in one place moves things elsewhere.** Trains sharing track are timed together, so a new line in Osaka can change a line reaching Tokyo.
- **Numbers clash.** New track and stations take the lowest free number, so both people make piece 5000, and every save renumbers everything. Two saves can't be compared piece by piece today.
- **Whole-game things**: cash, clock, loan, trains owned, history, fares, default headways, achievements, line groups.

**Send the clicks and replay them?** Better than merging files, and the game does it after a crash. But only 12 of 129 kinds of edit can be replayed there, at most 40 at a time, and one that fails loses all those after it.
**Same clicks, same result on two computers?** Not safe to rely on. The trip figures are built to match exactly for any number of workers. But a code comment says train rates on full track depend on the order things happened (`world.rs`, `LineRates`); which cities are worked out finely depends on each computer's memory and view, so income can differ; edits need water and street data loaded; the clocks differ. Whether the track model always walks its tables in the same order I did not check.

**The way I would go**: send **what changed**, whole: "piece X is now this", "line Y now has these stops". The track model already works in such records underneath (`Op` in `world.rs`, "replace an object whole"), and Copy to another game already puts a chosen part of one network into another through the normal checks. One person's save is the shared truth, the next save puts its changes on top of it, and nobody's computer has to agree with another's. Supposed: that a whole session's changes pass the checks in one go.

- **A conflict** is then the same piece, station, line or setting changed by both, or a change that no longer fits (a line over deleted track). Compare what the player set (stops, trains, timetable), never what the game worked out, or every retimed line is a false conflict.
- **Zones are for showing it**: conflicts listed by city, "keep Bob's" or "use mine" for each city. That is close to what Anita described.
- **Time and money**: the first save's clock and income count; the second brings only its changes and their cost. Else the same day pays twice.
- **Tasks**: permanent numbers in the save (hard); working out and applying changes (hard); a rule for each of the header's fields; money and clock; taking changes into an open game and what undo may still undo; the conflict window; server and two-browser tests.

## 5. Step C

B's change records sent as they are made, through an open connection (the server already has the library, for shonei). One player's page keeps the clock and money for all; the server only passes messages on and never runs the game. Added: the connection and catching up after a drop, one clock and speed, undoing an edit that lost a race, seeing others' cursors, passing on the clock when that player leaves. The rail game in `research/rail-game-study.md` tried a fully shared simulation, dropped it, and shares only the plan.

## 6. What A must do so B and C stay open

1. Access, map ids and the people list know nothing of turns. B removes the turn check and keeps `baseRev`, which already refuses a stale save.
2. `here` in the check-in answer is a list, not one holder.
3. Every version records who made it.
4. Turn and people live on the server, never in the save file.
5. Nothing in A is stored by zone.

Permanent numbers are a save change and can wait for B. Nothing of B should be built now.

## 7. Questions only Anita can answer

**Answered 12-30:** taking turns for the first version ("fine for first version"); the leaderboard score counts for the owner only ("sure"); whoever has the turn may do everything in the map ("yeah"); built right after 0.6 ("yeah").


1. **Whose leaderboard score is a shared map?** Pick: the owner's only, like any of their games. The other choice is that a map drops off the boards once a friend has built in it, which is stricter about five people building one map.
2. **May a friend do everything inside the map, including spending all the money and deleting lines?** Pick: yes, with the owner able to go back to the copy from before any of the last 5 turns.

Decided here, easy to change: 5 friends a map, 10 minutes idle, 40 s to save, 3 minutes without a sign, 5 turn copies.
**First**: Friends deployed and switched on with its release, since A is built on it. Then A1.
