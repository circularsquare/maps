# T-8565 A new game shows another game's old versions: diagnosis (2026-12-31)

Read only: code, docs, git, and her save files in Downloads. One run of the grouping function alone (`assignOrigins`, made-up
ids), no game run, no server request. `versions.ts` is the same in v0.5.2.1 (56ff0943c) and on master.

## Cause

`assignOrigins` (app/src/workers/versions.ts:53-67) gives a save with no `origin` a game by its **name**. A name ending in
" at 9:16 PM" or " copy" loses the ending and joins the save named exactly that, one with an origin first. It never asks
whether that save is old enough to be the parent. So a new "Tokyo" takes in every old "Tokyo at <time>" on the account.

What happened, in order:
1. Until the build that went live 2026-11-03 (T-2037; code d58da5547, 11-02 15:57), a sync conflict or an opened backup made a
   separate game named "Tokyo at <save time>" (`forkName`, cloud.ts then), with no origin. T-2030 ("Idle tab won Anita's
   Tokyo", 11-02) is that conflict on her game. Her three old rows are from 10-30 13:41, 11-02 14:30 and 11-02 21:16: all before 11-03.
2. They are only on the account (the plain cloud in a row is drawn only for `kind: "account"`). `stampAll` writes an origin
   only into slots in the browser, so account games never get one and the name rule runs again at every listing.
3. While her main game was called "Tokyo" they sat on its card. It was renamed "asianita" (below), and the name came free.
4. On 12-29 she started a new game. `newGameName` looks at this browser's slots only, so it was named "Tokyo", not "Tokyo 2",
   and the three moved onto its card.

The function run on that story: before the rename all three get the big game's origin; after it they form a card of their own;
with a new "Tokyo" present all three get the new game's origin. With the three named plainly "Tokyo" they do not join.

**Is Anita right ("cuz theyre both named tokyo")?** Yes in substance. Two games both named exactly "Tokyo" stay apart, though: it
takes old saves named "Tokyo at <time>" with no origin. City is never used, only the name.

**How sure: about 95%.** The other ways are ruled out:
- A new game always gets a random origin (`heldNew`, slots.ts:165) and a new slot key (clock.worker.ts:336-341).
- The account's facts change only with an upload. These three were last saved 10-30 to 11-02, so they cannot hold an origin made on 12-29.
- Not seen: the three games' stored names and missing origin on the account. That is the 5%.

## Her files (Downloads)

| File | Day | lineage.origin | Says |
|---|---|---|---|
| trainsworld-tokyo-day-23.save (12-31) | 23 | ea3rfhn5z5x6 | v0.5.2.1, started new: ledger begins day 2, only Tokyo open, $4.32B |
| trainsworld-tokyo-day-396.save (12-31) | 396 | 8mau24unjhjc | stars tyo 9495735, seo 19441193 |
| trainsworld-tokyo-day-414.save (11-03) | 414 | none | same two star times |
| trainsworld-tokyo-day-551.save (11-13) | 551 | none | same two, five more |
| trainsworld-asianita-day-557.save (11-17), -678 (12-25) | 557, 678 | none; 8u4nyznz8pbh | same again |

- **Her big Tokyo is "asianita".** Star times are game seconds, so equal ones mean one game. The three old rows are side copies of it.
- `lineage.origin` in the file is not the card's origin. A file from before it existed gets a random one when opened, so
  8mau24unjhjc was made this morning and says nothing about Nov 2. The card's `origin`, the edit time and the account id are never
  in a file. No start date is either; day 23's start is dated by its first backup (12-29 14:57, day 1, 0 stations).
- The day 396 file is save level 136, so she opened it in v0.5.2.1 before downloading (a row has no download button).

**Did she delete everything in one game and start over? No (about 99%).** Deleting never turns the clock back, there is no reset in a
game, and the two files share no history. The first save (track, no station yet) is an ordinary new game's.

## Ways a game can get another's identity or bytes

Same in v0.5.2.1 and on master. "New" = random new origin.

| Way in | Origin | Slot |
|---|---|---|
| New game (menu, in a game, real network) | new | new key |
| `?new=1` | new | none, never written |
| Open a file | new | new key |
| A backup here or on the account, last good copy | the card's or backup's | new key |
| Save and Open on another version | the slot's own; an account game's from its facts, else by the name rule, **then stamped** | its own, or new key |
| Make a copy | the parent's, on purpose | new key |
| Community view, then Save | new | new key |
| Delete everything by hand | unchanged, the clock goes on | same |

- **Can only show together:** the name rule. In `groupVersions` (both panels) nothing is stored. In `stampAll` it is: opening
  such an old version writes the new game's origin into its slot and drops the time from its name (`writeAccountGame`,
  accountGames.ts). It goes to the account with the next edit. So each one opened stays mixed after a fix.
- **Bytes over a different game: no path found.** Slot writes go by key; uploads and pulls by the account id in `sync:<slot>`,
  never by origin or name. The server keys by account and game id too. An old id reused by `answerMerge` (`ctx.ids`) starts at rev 0
  and is split off, not written over.
- **The one real loss is a delete from the mixed card** (next section).
- Side effect: the start menu's card opens the latest edit, so a big old game can sit behind a small new one and look lost.

## The card's bin

`removeGroup` -> `deleteVersions(groupHeads(g))` removes **every copy on the card**: here the day 23 game with its backup, and all three
old games **from the account** with their backups. The line cut off in the picture goes on "and your account?". It asks for
the biggest version's station count (727) first. The server holds deleted games 7 days for an admin restore; day 23 is only in
the browser, so it would be gone at once. A row's own bin removes that one copy and its backups.

The red crossed cloud: day 23 is tied to the account but has not reached it. Its hover gives the reason; the picture doesn't.
A full account (50 games) would do it. Separate from this fault.

## Players

Could be hit: signed in between 10-25 (games on the account) and 11-03, with a side copy still only on the account, and later a new game
(or a rename) with its plain name. Few people. No report in player-sweep*.md, player-bugs-*, feedback-sweep/triage, TASKS or ARCHIVE
describes two games on one card. T-3786 (Rus's game, deleted from their browser) and T-3787 (a card's delete removing
a big game behind a small version) are the nearest: same consequence, no sign of this cause.

## Fix

**Rule: a save with no origin only joins a save from before origins too.** One place, `assignOrigins`; both panels, `stampAll` and
`slotOrigins` read it.
- A save counts as from before if it has no origin, or if its origin is its own account id or a slot key (`autosave`, `slot-...`): that is
  what `stampAll` gave old games. A game started since has a random origin that is neither.
- In code: filter `named` (line 61) and `kin` (line 63) by that test. Old copies whose parent is gone or renamed stay on a card of
  their own. If the parent's account id changed since (a later conflict), its copies part from it: two cards, nothing lost.
- Files: `versions.ts`, a small `versions.test.ts` (the four cases above; there is none today), the rule in docs/architecture.md
  "Versions of one game". No text, no server change, no save format change.
- Optional: `newGameName` also counts account-only names, so the new game is "Tokyo 2".

**Parting a mixed card:** versions never opened part by themselves, since nothing was stored. One opened since keeps the new game's
origin: Open a file with its download gives it a card of its own, then the row can be deleted. No automatic repair: the stored
origin looks like a real version's, and a wrong guess would split real ones.

## Still open

The three names and missing origins on her account. `tools/ops/restore_game.py list <her account>` prints the names (a read of the
live server, not run: the brief forbids requests). Names ending in " at <time>" settle it; the one she opened may read "Tokyo" by now.
The diagnostics file holds no list of saves, so it would not help.
