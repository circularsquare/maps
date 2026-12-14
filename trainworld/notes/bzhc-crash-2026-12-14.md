# bzhc's crash, 12-14

[S] shown by a run or by the code quoted; [I] inferred. No repo code changed. The save is the one written 3 minutes before
their 12-14 report: 289 lines (7 broken), 24,865 nodes, save level 93, game day 3,684.

## Cause: the 90 s gap pass sizes a table by the whole age of the game
- The pass keeps trains of different lines 90 s apart on shared track. It takes each line's trains on that line's own
  reference day (`gap_pass.rs:682` on master, :678 in the beta: `svc.ref_day_row(l, row)`).
- `ref_day_row` (service.rs) is day 10 for a line nobody has just edited, and the day after its last kept old pattern (an
  "era") for a line whose trains an edit just changed. On this save that is day 3,685.
- So after an edit one group of lines holds trains on day 10 and trains on day 3,685. [S] Groups after one new track:
  13 lines, days 10..3685, 5 of them just changed; 11 lines, 10 changed; four more groups like it.
- `Seen::new` (gap_pass.rs, about :150) then makes one number per minute between the first and the last train, for every
  shared hop. [S] One hop's row was 21,173,412 bytes: 5.29 million minutes, the game's whole clock.
- All of it together is 3.7 GB for one edit. WASM stops at 4 GB, so the allocation fails and the model is dead.

## Runs (Node, the WASM of each published build, bzhc.save)
| Build | What | Before | Result |
|---|---|---|---|
| 0.5.0.1 | one stop taken off a line at Zhuhai, nothing else in memory | 257 MB | crash at 4,081 MB |
| 0.5.0.1 | one new track at Zhuhai, joined to nothing | 257 | goes in, peak 4,000 MB, 15 s |
| 0.5.0.1 | same track, a second model in memory (206 MB more) | 463 | crash at 4,081 MB |
| 0.5.0.1 | deleting any one of the broken lines tried (46, 56, 58, 208) | 257 | crash |
| 0.5.0.2 | the stop, and the track | 325 | both go in, peak 4,061 MB (35 MB short of the limit) |
| 0.5.0.2 | either, with a second model in memory | 586 | crash at 4,081 MB |

- The second model stands in for what the browser also holds in that memory (water, terrain, riders). [I] In the browser
  0.5.0.2 crashes like 0.5.0.1: 35 MB is far less than those take. Not run in a browser.
- [S] After the crash the next call says "recursive use of an object", the exact text in the report. `last_panic()` is empty,
  because a failed allocation leaves no panic text: there was no better error to keep.
- [S] The repair fails too: the dead call's 3.7 GB is never given back, so opening a second model runs out at 4,096 MB. One edit
  stops the game, which is way 2/3 of player-bugs-2026-12-14.md A.
- [S] It depends on the group of lines, not the place, so it happens in Shenzhen, Zhuhai and Tokyo alike.
- [S] Loading is fine (257 to 325 MB), and so is opening a copy saved right after an edit.

## Trial of the fix (native scratch build of 0.5.0.1, one new track)
| | Peak | Time |
|---|---|---|
| as it is | 3,946 MB | 34 s |
| one day for the group | 245 MB | 3.1 s |

Deleting line 208: 4,065 MB as it is, 366 MB with the trial, 3.5 s.
(The native time is of an unoptimised-link build on a full machine; read it as a ratio.)

## Ruled out
- The lead from t6512-diag.md (a broken line that crashes the router). Every new track does retry all 7 broken lines, but the
  largest search settles 6,903 states of the 200,000 allowed, and none crashes.
- One bad place; save size by itself; the load; a bad piece of network data.

## Rule and fix
Rule: trains that are compared with each other are taken on the same day.
- `build_row` works out one day for its `lines`: the largest `ref_day_row(l, row)` among them, used for every line. It is
  after every line's old patterns, and patterns repeat daily. `comp_key` already holds every line's eras, so the cache stays right.
- One line of code in effect. About 25 min with one Rust test: two lines sharing track, clock at day 3,684, one line edited;
  the edited line's trains and the other's are within two days of each other in the model, and cleared to 90 s.
- It changes figures slightly, for the better: today a just-edited line is never spaced against its unedited neighbours
  (their trains are years apart in the model), so the 90 s gap is dropped there until the old pattern is forgotten (over an
  hour of game time). [S, code] The landing needs its usual one figure diff.

## Siblings
- `gap_clash` (a train moved by the player) builds the same model through `build_row`, so the same line fixes it.
- `move_train.rs:319, 375` and `service.rs` (`move_holds`, `place_key`) read one line on its own reference day: no mix in what
  they compute there. [I] `clamped` then asks `move_range` about trains timed with it on other lines at that day, where a
  partner edited since would answer with its old pattern. Worth a read while fixing; not shown to go wrong.
- No other table in sim/src/track is sized by a span of game time (grep for lengths divided by seconds).
- The repair can't survive any out-of-memory crash, whatever the cause, because it builds in the same memory. Restarting the
  worker instead would. A separate piece of work, and less urgent once this is fixed.

## Who else
- Every 0.5 beta build up to 0.5.0.2 and master. Not live 0.4.7.x (the table came with f8bc84e17, 11-29).
- Memory for one edit is about 5.8 KB x game days x shared hops in the group: bzhc's is about 3,684 days x 175 hops.
  About 650,000 (days x hops) crashes; half of that already makes every edit slow. So: old games with many lines on shared track.
- The Japanese player's report (1797163198-ee8ecdff) has the same error text. Likely the same cause [I]; their game day is not in
  the report, and their save was not read.

## Files
`artifacts/trainworld/scratch/bzhc/`: bzhc.save (the player's: delete after the fix is checked), peak.mjs (the runs above, usage
at its top), grow.mjs, probe-track.log, p-new.log, src0501/ (scratch source with the trial behind FIXED_DAY).
