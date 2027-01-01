# T-8294: a new line on a busy track shows at the click

From T-6567's landing 12b. Rewritten after notes/T-8294-check.md, whose findings hold. It is no longer small: part B waits until after 0.6. Part A is a live bug found on the way, small enough for 0.6.

**What a player sees.** On a big save, New line in the inspector of a track that trains run on shows nothing for 5 to 7 s. The Lines tab's New line starts empty and is quick.

**Counted** (millions of WASM instructions before the answer, `artifacts/trainworld/scratch/t8292p/busy.mjs` and its JSON files; seconds at T-8006's 3.6 to 5.4 billion a second):

| | typical save | big save |
|---|---|---|
| New line, 2 stops of the busiest line | 303 | 26,785 (5 to 7.4 s) |
| New line, no stops | 114 | 808 (0.2 s) |
| Construct a station on the busiest track (5 lines) | 849 (0.2 s) | 3,783 (0.7 to 1.1 s) |
| Construct a branch off it | 988 (0.2 to 0.3 s) | 1,013 (0.2 to 0.3 s) |

**Construct is dropped.** Only about a fifth of its count is train work, judging by the empty new line, so answering first would hardly help.

## Part A, for 0.6: a new line on high-speed track gets high-speed trains from its first two stops
File it as its own task. Found by reading, not seen in the game: write the failing test first, and close this part if it passes on master.

**What a player sees.** Lines tab, New line, two stops clicked on high-speed track: the line stays an ordinary train line. A third stop makes it high-speed. The type is always one click late.
**The rule** (T-1899, docs/ui-building.md:1334): more than half the route's km on high-speed track gives high-speed trains, read from the route the click just made.
**Cause.** `withAutoFast` and `addLine` (`app/src/workers/clockEdits.ts:125`, `:456`) ask `hsrShare` (`:81`), which reads `line_run_rows`. That comes from the services (`wasm/runrows.rs:207`, `service.rs:1019`).
Since stop edits answer first (c8743c214, 12-14) those are still from before the click: none for a line that had no route, so the share is 0.
**Change.** One function in `wasm/runrows.rs`, `line_fast_share(id)`: `entry_len` summed over `net.line_path` and, unless the line runs once or `mirrors`, `net.back_path`; the part where `track_kind` is HighSpeed over the
total. `hsrShare` goes, both callers use it. Whole path pieces are counted, where today the last ones count only to the platform, so a route within a few hundred metres of exactly half could change type.
**Tests:** a line with stops set by `set_stops`, answered and not settled: 1 on high-speed track, 0 on ordinary, a bundle with one ordinary track, mirrored and one-way lines; the same value after settling.

## Part B, after 0.6: New line answers first
**The rule.** Making a line is a stop edit like any other: it answers at the click, its trains are bought after, and cash may go below zero (Anita 12-20, asks-log a-2026-12-20-23).
Five changes, all needed:
1. `wasm/lines.rs:104`: a new id goes as `EditKind::Add`, so through `run_answered`. Correct the comment on `EditKind` (`crossovers.rs:829`).
2. Part A, or a track's New line loses its high-speed trains, which it gets today.
3. The joined settings (high-speed type, weekend share, default headways) still check the cash. With cash below zero they are refused without a word and the line keeps the defaults. A joined stop edit is already never refused
   (`run_answered`, `edits.rs:185`): do the same for the edits joined to a new line, with `unrefused`. `set_unlimited` from the app would work too, but it is the sandbox switch.
4. The map. Stop edits do have an early route state: the trait `lineStops` sends the line's route before the trains are worked out (`clockFollowUp.ts:141`), and `lineOneWay` already has it with `rowsFirst`.
   Give it to `addLine`. An empty line must stay as quick as today: in `answerAt` (`clockFollowUpOrder.ts:178`) `named` has to come before `lineStops`, and `stopsFirst` (`clock.worker.ts:784`) must leave named edits out.
5. The Rust tests. Answering first is the default there too (`wasm.rs:508`; my first plan said otherwise). `set_line_with_trains` is called about 600 times in 86 test files, and those that read trains, cash or rows straight after need a settle.
   Run them with change 1 alone first and count. This is the size of the task.

**In those 5 to 7 seconds** the player would have the line tool, the name box, the line in the list and, with 4, the line on the map; its length, round trip and trains fill in after. Without 4 it isn't on the map until the end.
A joined setting works out everything owed first, so a new line on high-speed track, or with own default headways or weekends, still waits as today.

**The next click waits too, today as well.** `withAutoFast` begins with `settleOwedNow()`, so each stop clicked on a new line first finishes the train work of the click before. After part B the first stop would wait out the rest of
the 5 to 7 s. It settles only to be able to put cash and fleets back when the type changes. Settle only then: edit, read the share, and if the type stays, done. If it changes, take the click back, settle, set the type, click again.
First read: an edit that went the whole way (`Local::Whole`) has bought trains, so cash and fleets still need putting back there. Not counted; by reading it may help more players than the new line itself.

**Cases:** busy track; no line; tram track; high-speed track; ends that can't be joined (falls back to an empty line, as today); short of cash, with each joined setting; undo and redo before and after settling; a stop clicked at once.
**Tests:** in `wasm/tests/answer_tests.rs` beside `t6567_line_delete_and_new_are_answered`; `answerAt` for an empty and a stopped new line. Only one changed result is allowed: a new line refused for money is now made.
**Checks, both parts:** module tests, `check`, WASM, gates. B also `edit-work.mjs <tree> --saves typical` once, `busy.mjs big` once, and a game look on the big save. Docs for B: `track-and-service.md` about 2929, `DECISIONS.md`.
Changelog: a line each. Opus reviews both.

## Production files
Part A. Safe for 0.6 by about 15:00 on January 1: yes.
- trainworld/sim/src/track/wasm/runrows.rs: small
- trainworld/app/src/workers/clockEdits.ts: small

Part B. Not for 0.6.
- trainworld/sim/src/track/wasm/lines.rs: small
- trainworld/sim/src/track/wasm/crossovers.rs: small (a comment)
- trainworld/sim/src/track/wasm/edits.rs: small
- trainworld/app/src/workers/clockEdits.ts: medium
- trainworld/app/src/workers/editTraits.ts: small
- trainworld/app/src/workers/clockFollowUpOrder.ts: small
- trainworld/app/src/workers/clock.worker.ts: small
