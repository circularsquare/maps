# T-4153 past the retry ceiling: why nothing stopped it (agent t4153-ceiling-diagnosis, 2026-12-06)

**Conclusion.** Mostly the rules came after the runs: all 16 counted runs were 11-24 to 12-03; the launch check began
12-05 22:35. One tool gap: since then two more T-4153 agents were launched with no `--task` and a new tree each, so
the check counted 0 for them. Folding three tasks into T-4153 (11-30) also hid 11 runs and 8.4 h from its count.

## 1. Evidence

- Counted runs (run_history.py, same as the board): 16 runs, 16.2 h. 14 are in-session Claude agents in
  agent-tokens.jsonl, 11-24 to 11-28 (stages 1-12, a review, review fixes, a landing helper); 2 are Gemini runs,
  built-look-edit 12-01 (stage 13) and edit-speed-map-carry 12-03 (stage 14). edit-look-cuts 12-03 was stopped (not counted).
- Gates by date (git log): the per-tree "2 rounds" doc rule 12-03 18:22 (f8b418753), after every counted run; the
  launch check (2 runs / 2 h, needs `--diagnosis`) 12-05 22:35 (d7dd4b35f); the 6 / 6 h ceiling 12-06 09:10
  (a7d2cef99); board run counts and the pieces warning 12-06 21:04 (6300ae4cb). launches.jsonl and landings.jsonl
  both start 12-05 22:37, so none of the 14 stage landings is in them.
- After the gate: launches.jsonl rows 34 and 36, `fix-t4153-doubleup` and `t4153-asia-diff-check` (12-06 01:54 and
  02:03 local), `"tasks": []`, new trees: history() = 0, check passed (landed 28708ea7b, d7072243e). With
  `--task T-4153` it would have refused (16 runs then). No launch asked about T-4153 by id until tonight's review.
- Folded on 11-30 and counted only under their own ids: T-4284 7 runs 5.3 h, T-4291 3 runs 2.6 h, T-4460 1 run 0.6 h
  (T-4429, T-4459 none). T-4153 with its folds: 27 runs, 24.6 h.
- Also: 19 non-review launches since the gate had no `--task` (also `t5423-rust-prep`, `t5490-t4442-reconcile`);
  `record_launch` drops `--anita-ok`, so her OK for T-5414's `t5414-exit-a` (12-06 14:21Z, 37 runs) is only in the
  diagnosis text; the pieces warning reads 0 for T-4153 (its landings predate landings.jsonl).

## 2. Which kind of gap

Mainly rules added after the runs; one tool gap (no `--task` = counted by tree only, and a new tree starts at 0); two
recording gaps (folds don't carry runs; `--anita-ok` not stored). Counting and resets are sound: only a landing that
closes the task or tree resets; `--left` stopped resetting 12-06 08:56 (f97021015); stopped and review runs don't count.

## 3. Smallest fix

1. `tasks.py launch`: refuse a non-review launch with no `--task` unless `--no-task "<why>"` (tooling, bookkeeping);
   and when the name or tree has `t####`/`T-####` not in `--task`, add it (or refuse). This closes the bypass.
2. `run_history.history()`: count a task's "Folds in" ids (TASKS.md Other) with its own, so a fold can't reset a count.
3. `record_launch`: store the `--anita-ok` words in the row. (No backfill of old landings: it could only lower counts.)

## 4. Open tasks past 6 runs or 6 h now (none launched past the ceiling since it existed; all runs predate it)

- T-4153: 16 runs, 16.2 h (27 / 24.6 with folds). T-5382 (distant regions' memory): 9 runs, 1.3 h, 12-04 to 12-05.
- T-5423 (trim Rust tests): 16 runs, 1.9 h, 12-03 to 12-05 (many 0-20 s starts, 13 trees), plus untasked
  `t5423-rust-prep` 12-06; landed in part 12-06 with `--left`.
- T-3764 (country gaps batch 4): 4 runs, 13.1 h, long countryrun sessions 11-20 to 11-28. Near (5 runs): T-3346, T-5348, T-5490, T-4451.

## 5. Split of what's left of T-4153

Stages 13 (Traffic view widths and bands, transfer bubbles) and 14 (pick grids' carry) landed 12-01 and 12-03 but were
never timed on Asia, so nobody knows how far the Goal (a station's built look on Asia, 0.36 s, about 20% off) still is.

- **T-4153 itself: measure, then close.** One edit_bench run on her Asia save and NYC on master (Traffic view off and
  on), numbers into this note, close. About 20-30 min of one agent; it is a 17th run, so it needs her `--anita-ok`.
- **New, only if the run shows Traffic-on edits slower than off by over ~10% of the wait: Traffic view edits by line.**
  `setLayers` rebuilds `wm` and widths whole per network (T-4460.md "Not done"). Gain: Traffic-on edits show up as fast.
- **New, only if the run shows undo well behind a placement: undo on a big save.** Its biggest pieces were outside
  T-4153: drawing ahead (`undoAhead`, 28-75 ms), `nearOf` (17 ms), garbage collection (57 ms) (notes/T-4284.md "Left").
- **Close, not filed** (none alone a wait a player would notice): the worker's post and phase tables (T-4291 Round 2,
  about 14 ms of a ~320 ms click), Stage 12's B4 and B2 copies (a few ms each, no probe), `edgeLinesPatched` (4.9 ms),
  the undo's small passes (stopsOf, groupChain, laidEdges, worldDiff, 3-5 ms each).
Ask Anita: OK one measuring run on T-4153 (17th run) to close it, and file the two "only if" tasks only if it shows the gap?
