VERDICT: simplest
- Capturing `Owed.pre` once before `apply_checked` for the op's own lines (first write wins) and overlaying it at the first begin of `settle_owed_step` avoids both whole-save pre-reads and post-edit repair ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L687-L720), [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L922-L940)).
- Splitting T-6567 into 12a (delete/copy + `sets_rates` in `commit_local`), 12b (Construct/New line, blocked on Anita's money ask), 12c (owed train work scoped to changed lines), 12d (app ground/name scans), then T-6558 guard matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L205-L208).

2. edit time ok
- Removes `before_edit`, `line_rates_all`, `ahead`, services, and `cars_needed` from `remove_line`'s answer; adds one per-line rates and `Ahead` read for each line named in `op`.
- Binary-searching `settle_kept` / `settle_kept_rest` in `line_rates_of(l)` is O(log K) once the load-order gap in item 5 is fixed.

3. derived state: `Owed.pre` ([world.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L235-L245), [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L687-L720)), transient for one owed run, first write wins, read once at first begin, no repair.

4. visible: line delete answers at the click and drops its money refusal (ack filed; Construct/New line wait for Anita); plan overclaims `copyLine` showing up at the click.
- Rail, ferry, and unbuilt bus `remove_line` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L897-L905), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1238-L1268)) answer at the click and can take cash below zero if a neighbour needs more trains, matching her 11-25 rule ([track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L2624-L2628)).
- `copyLine` will not show up at the click in the game (see item 5).

4b. limits: ok
- Stop rules and benchmarks compare tree against master in the same run; no penalty, rule, or test limit is removed; 0 track rule rows added/removed/rewritten.

5. gaps: `settle_kept` is unsorted after loading 4/5-slot saves, and `copyLine` settles synchronously in `clockEdits.ts`.
- **`settle_kept` sort assumption breaks on loaded 4/5-slot saves:** the plan assumes `settle_kept` and `settle_kept_rest` are always sorted by line id for binary search ([T-6567-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6567-plan.md#L48-L49)). `put_rates` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1106-L1107)) and `settle_counts` ([settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L1166-L1167)) sort them, but [early.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/early.rs#L1287-L1294) appends extra-slot entries to the end without sorting, and `world/load.rs` never sorts them. Fix: sort both vecs at [early.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/early.rs#L1294) (add `early.rs` to Production files and run `held-saves.mjs`).
- **`copyLine` is settled immediately on the worker side:** in [clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L429-L448), `a.copy_line` is immediately followed by `a.set_line_badge` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L247-L251), calls `self.run` -> `pay_owed()`) and `a.set_line_row_headways` ([schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L321), calls `commit` -> `pay_owed()`), and [clockPatchLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.ts#L49) returns `NEED_SETTLE` for new lines while owed. Fix: drop the claim that copying a line shows up at the click in "What the player will see", Readers, and the changelog (keep `copy_line` on `run_answered` in WASM as groundwork, or defer its app follow-up to 12b/12d).
- Readers of `sets_rates`, `line_rates_all`, `ahead`, `Owed`, `commit_local`, `run_answered`, `remove_line`, and `copy_line` otherwise match master; no new off-by-default setting; fixture and done command are sound (add `held-saves.mjs` once `early.rs` is touched).

6. goal P1 still untrue: Construct and New line still take the whole path, owed train work still reads every line, and app ground/name scans still read every piece/line; held by 12b, 12c, 12d (and T-6558 guard).
goals: none further away
- No refusal, rollback, or "edit is undone" is added; one money refusal is removed for line deletes (Track 4 and 9 cover only drawing track and placing stations, [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L8-L23)).

CHECK: PASS WITH FIXES
