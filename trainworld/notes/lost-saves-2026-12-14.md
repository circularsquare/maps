# Lost and broken saves reported 12-12 to 12-13 (read 2026-12-14)

Read-only: code, the feedback inbox, and `restore_game.py list-deleted` (the tool has no listing of live games, so what an
account holds now is only known from pictures). Nothing was run, written or restored. Adds to the first look of 12-13
(agent report r-6e60cac3). Anita answered that one 12-13: "i think fine to ignore" for aqsed3 and shion0605 (asks-log.jsonl).

## Per player
- **aqsed3** (ubedbcf6cc257fe91; Quark on Android, 0.4.7.4, signed in). Held deleted games, all revs pass the check:
  - `6xuifnhgtbmj` day 106, 1,132 stations, 65 lines, rev 97 saved 12-12 08:51 UTC; deleted 10:11, erased 12-19 10:11 UTC.
  - `thtaqx5ctcps` day 94, 1,050 stations, rev 333 of 12-09; same origin (one card), deleted the same minute.
  - `8yp63htzahqg` day 1, 1,567 stations, deleted 12-12 10:36. `feb3aqicd7ux` day 1, 2 stations, deleted 12-13 14:59 UTC.
  - Every account delete in the live code starts at a delete button (`owe`, from `deleteVersions` and `removeSlot`), and a
    card or version of 100+ stations asks for the station count to be typed (`DeleteAsk`). So the day-106 game was most
    likely deleted on purpose or by a misread, not lost by sync. What they play now (49 lines) is another, older game.
  - Not explained: where the 49-line game came from (its account entry can't be listed).
  - Restore: `undelete ubedbcf6cc257fe91 6xuifnhgtbmj` (dry run), then `--yes`. At most the 80 minutes before the delete lost.
- **shion0605** (u3ce534d814aa84f6; Chrome on Windows). 0 deleted games held. Sent from the start menu, signed out, one game in
  that browser, page open under a minute. They signed in on that browser later (the report is tied to the account), which
  downloads the account's games. Likely a browser or device where they weren't signed in; unconfirmed. Nothing to restore.
- **mizushin** (ub73ac5b6f18ff7f4; Chrome, 4 GB laptop, signed in). 0 deleted games held. Their first picture lists the broken
  game's other versions: account copies from 9 and 11 minutes before, 20:11 that day and 12-11; browser copies from 14 minutes
  before (day 3174, 2,427 stations), 21:12, 20:06, 12-07 and 11-27. They can open the newest account copy themselves, about
  9 minutes lost. Anita replied 12-13 11:22 to load the cloud version; no answer yet.

## Cause of "won't open"
1. Chrome could not read the save's file back from its own storage ("Failed to read large IndexedDB value"). Why is unknown (a
   crash, low disk and cleanup are the usual ones). Nothing in our code was found to write such a record.
2. **Our bug, from the code, not reproduced:** a browser copy of a broken game can't be opened either, though it is fine.
   `pendingGame` (workers/slots.ts) reads the copy, then reads the broken slot for its name and origin; that read throws and the
   whole start fails. `clock.worker.ts` init reads the same slot again (`saves.activeSlot = msg.slot`), and `manageSlot` "restore"
   has the same read. The rows listed a day and station count, so those copies were readable. Account copies skip this
   (`from: ""`). It fits the second report (failed at "saves in the browser", no new slot), but reloading a page whose address
   names the broken slot gives the same error, so which one they did is not certain.
3. `settleSlot` (cloud.ts) also throws on the broken slot and leaves it, so it never heals, though the account has the game.

Same code on master: 0.5 has no fix. T-6420 covers only the error screen. Wider goal for it: a slot the browser can't read
never blocks opening its copies, and a synced one takes the account's copy at the start menu.

## Sync rollback checked
No path found in 0.4.7.4 that puts an older account copy over a newer player edit: an edited slot goes up or splits off as its
own version (`settleSlot`), a replaced slot is backed up first, a failed write throws. 0.4.7.3 and 0.4.7.4 only hid beta games
in the sync code. The beta keeps its own database, gives copied 0.4 games new ids, and skips 0.4 account games on delete.

## Reach, 11-23 to 12-14 (398 reports in board-reports.jsonl, searched by words in about ten languages)
Five players, six reports: the three above, 1796699222-e8f245b7 (12-08, Android, signed out, 0 games in the browser: gone for
good) and 1795849850-0b8e733c (11-28, "my game isn't saved", 3 games, signed in: unclear). No shared cause. Big saves that fail
to load are separate and not counted. repeats.md has no save-loss entry; ARCHIVE: T-3772, T-3787, T-3789, T-3610. Discord not read.
