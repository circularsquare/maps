# T-8294: a new line on a busy track shows at the click

Filed from T-6567's landing 12b. Counted now, and the task shrinks: only New line from a track's inspector waits long. Construct is left as it is. For 0.6.

**What a player sees.** On a big save, select a track that trains run on and press New line in its inspector. The line starts with the two stations at the track's ends,
and nothing shows for about 5 to 7 s. The Lines tab's New line starts empty and is quick, and so are the stops clicked afterwards.

**Counted** (millions of WASM instructions before the answer, `artifacts/trainworld/scratch/t8292p/busy.mjs`, `busy-big.json`, `busy-typical.json`; seconds at T-8006's 3.6 to 5.4 billion a second):

| | typical save | big save |
|---|---|---|
| New line, 2 stops of the busiest line | 303 | 26,785 (5 to 7.4 s) |
| New line, no stops | 114 | 808 (0.2 s) |
| Construct a station on the busiest track (5 lines) | 849 (0.2 s) | 3,783 (0.7 to 1.1 s) |
| Construct a branch off it | 988 (0.2 to 0.3 s) | 1,013 (0.2 to 0.3 s) |

**Why Construct is dropped.** Landing 12b would answer before the trains are worked out. But on the big save the slow Construct is mostly the station itself (platforms, pieces near by),
which the answer needs anyway; the train work is about a fifth of it, judging by a new line with no stops (808). So 12b (90 minutes, a new priced kind of answered edit, 398 Construct calls in 84 test files) would take
a fraction off a second, on the largest save, at the busiest track. Not worth it. If a player reports it, start from the station's geometry, not from 12b.

**The rule.** Making a line is a stop edit like any other: it builds nothing, so it answers at the click, and its trains are worked out and bought after. Cash may go below zero.
Anita settled the money on 12-20 (asks-log a-2026-12-20-23: "construct and new line taking cash below 0: dont care, fine for this case to go below 0").

**Cause.** `sim/src/track/wasm/lines.rs:104`, `set_line_with_trains`: an existing line goes as `EditKind::Add`, a new id as `EditKind::Priced`. `commit_turnback_op` (`crossovers.rs:312`) and
`commit_unrouted` (`platforms.rs:1319`) send Priced through `commit`, which works out every line sharing the track before it answers; anything else goes through `run_answered`.

**Change.** That line: always `EditKind::Add`. Correct the comment on `EditKind` (`crossovers.rs:829`), which names `set_line_with_trains` as a priced edit. The other uses of Priced stay.
With `answer_first` off, `run_answered` is the same `commit(op, EditMode::free(false))` as today, so tests that don't turn it on can't change. The work isn't less, it moves after the answer in the
pieces stop clicks already use. **No figure changes** once it is settled, except that a line too dear for the cash is now made, with cash below zero, where it was refused.

**First read, before coding:**
- `clock.worker.ts` about 776-790: `addLine` has the trait `rowsFirst`, as `copyLine` does, so with trains owed its rows go ahead and the map follows. Check that `createLine` (`game/lineActions.ts:99`)
  finds the line and its two stops in that first answer: the line tool opens on it at once.
- What is joined to a new line: high-speed type on high-speed track, a weekend share, default headways (`clockEdits.ts` 447-467, `withKindHeadways`). A joined edit works out what is owed first, so those
  players still wait. That is today's wait, not a new one. Say so in the report; don't widen the task.
- The trains' price: `addLine` returns `last_train_charge`, now 0 at the answer. The purchase must be booked and noticed once, when settled, as for a stop click.

**Cases:** a busy track; a track with no line; a tram track; high-speed track (joined); a track whose ends can't be joined (refused, falls back to an empty line, as today); too little cash; undo before
and after the trains are worked out, then redo; a stop clicked before they are.

**Tests:** in `wasm/tests/answer_tests.rs`, beside `t6567_line_delete_and_new_are_answered`, whose third part already shows that a new line answered first ends with the same save, cash and fleet:
the same through `set_line_with_trains`, with trains owed at the answer; short of cash, made and below zero; undo while owed. A test that expects New line refused for money is the one
changed result Anita's answer allows: name it in the report. No other changed expected results are approved.

**Checks:** module tests, `check`, WASM, gates. `edit-work.mjs <tree> --saves typical` once. `busy.mjs big` once: "New line over 2 of its stops: answer" should fall to the order of the no-stops row; my
estimate, not measured. One game look on the big save: New line from a busy track, line and name box at once, then one stop click. The full Rust run is the landing's.
Docs: `docs/track-and-service.md` about 2929-2931, add making a line to the edits never refused for money. `DECISIONS.md`: one line for her 12-20 answer, saying Construct still checks cash.
Changelog: one line on New line in big networks. Opus reviews it before it lands. Close T-8294 with it, Construct included.

## Production files
- trainworld/sim/src/track/wasm/lines.rs: small
- trainworld/sim/src/track/wasm/crossovers.rs: small (a comment)

Safe for 0.6 by about 15:00 on January 1: yes, if the first read finds the app ready as `copyLine` suggests. If `createLine` needs more than a line or two, leave it for the next update.
