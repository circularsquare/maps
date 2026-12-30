I read the plan against master's files. I could not open `claude/t-8414`, `t-8419` or `t-8420`, because no tree holds them and my role bars git commands. For those I used `T-8414-review.md`, `T-8420-plan.md` and `T-8420-review.md`. Nothing was run. Sim paths are under `trainworld/sim/src/track/`.

**1. simpler exists: one cleanup inside the edit, after lines have found their new ways.**

The plan judges "unused" on a sketch of the edit. A sketch doesn't reroute lines: it calls `apply_and_derive_trial`, which is `apply_raw` (`world/reroute.rs:20`, `:34`). The real edit reroutes afterwards, in `apply_rerouted_inner` (`reroute.rs:263-293`). So the plan goes wrong both ways:

- **Misses crossovers.** Delete or change track so that a line takes another way. On the sketch the line still has its old path, so its planned crossover counts as used. It is freed only in the real edit and stays drawn, which is the bug this task is meant to fix.
- **Removes ones that are needed (redrawn track).**
  - Delete the middle of a planned line. The real edit clears its path (`reroute.rs:464`), so its end crossovers count as unused from then on.
  - Redraw the middle. `relay_station_ops` sees that the route closes over those crossovers and lays none (`turns.rs:1319`).
  - The new cleanup then sees a line without a path and drops them in that same batch, so the line can't mend. An unrelated edit in between would drop them too.
  - On master only leaving Edit stops does this.
- **Removes ones that are needed (Construct).** Where a needed crossover would bring a switched-off move, `links.rs:275-277` makes the crossover and the line wait. Once the station is built, `waits_for` no longer names that crossover, so the cleanup deletes it.

Simpler model:
- Ask once, after `gone_ops` in `apply_rerouted_inner`, and fold the removal into the edit's own inverse.
- Candidates are only the unbuilt automatic crossovers that the edit's own lines used or waited for before it. Collect these before the edit, because `Frozen` doesn't hold them all.
- Hover, click, Construct and its quote all pass through there, so they agree without extra sketches.
- `placed_turnbacks` and the "unwanted" test have to move from `TrackApi` to the network.

The plan also keeps an old system: `finalize_line_crossovers` step 1 stays as a "no-op backstop" only for tests. Delete it and change the test (`tram_tests.rs:698-733`).

rule: "A crossover the game planned goes in the edit after which no line uses or waits for it." Exceptions:
- Built or hand-drawn crossovers: keep.
- With automatic crossovers off, those a Terminal platform needs on its own (`alone_crossovers`): keep.
- A broken line's crossovers: the plan doesn't decide this, and it must. With automatic crossovers on they are laid again on redraw. With them off, the line stays broken.

**2. edit time risk: extra work on every edit and hover, with no bound.**
- Once one unbuilt automatic crossover exists anywhere, every edit that isn't skipped applies its whole op one more time and takes it back.
- Only a bare `Op::Line` is scoped. A stop click that lays a crossover is an `Op::Batch`, so it asks about every planned crossover on the map. So do track and station edits.
- Each question can run route searches: `waits_for` for lines nearby, and `alone_crossovers` once per platform with automatic crossovers off (`turns.rs:1700-1714`).
- Hovers pay too, once per platform row (`platforms.rs:1126-1134`).
- `run_answered` falls through to `commit` (`edits.rs:190`, `:193`, `:202`), so some edits pay twice.
- T-8420's review already required a fix for this same question being asked on every Terminal click.
- The plan names no counts and uses budget "logic". It needs the "Edit speed" row, with `edit-work.mjs` on typical and big.

**3. derived state: none new.** The unused list is asked fresh each time.
- **Step 3 is not needed.** Redo replays the edit's own batch, removal included. Undo history is cleared on load (`world/load.rs:1155`), so an old save has no redo to clean up after. Master's redo already takes the crossover off again (`tram_tests.rs:732-733`).
- Step 3 also works against R102 (redo replays the edit). Drop it, and with it the plan's second "Unsure".
- For old saves, clean once on load.

**4. visible: one part not asked for.** A broken line's planned crossovers vanish on the next unrelated edit. With automatic crossovers off, that includes ones the player accepted from an offer. The rest is as asked.

**5. limits: fixes needed.**
- No fixed speed or memory number is used.
- The plan removes a safety net without saying so. `run_and_clean` and `run_line_turnbacks_core` retry the plain edit when the edit plus cleanup is refused (`crossovers.rs:333-336`, `:455-458`). One folded batch has no retry, so a removal could be refused, against R35.
- No rule row is named. If a row is reworded, it needs Anita's yes.

**6. gaps:**
- **Older cleanups.** With the model in 1, these can go:
  - `run_and_clean`, `with_cleanup` and `run_remove_line_turnbacks`
  - `waited` in `apply_removal`
  - the `old_xos` cleanups
  - three the plan never mentions: `relay_broken` (`turns.rs:1253`, `:1279`), `relay_station_ops` (`:1327`) and `run_move_nodes` (`edits.rs:958-964`)

  With the plan's own model, the cleanup in `relay_broken` must stay, because Construct's quote uses it and never reaches `commit`.
- **Price.** Construct goes through `commit` with history `Final`, which the plan doesn't skip. Its quote goes through `construct_with` and `batch_quote` (`money.rs:562`). The cleanup would be in the charge and not in the quote. Rejoining cut built track can also change the built value, so edits sent through `run` could charge a small sum.
- **Put back (R113).** `row_back` hovers through `dry_commit` directly but clicks through `commit` with `PutBack` (`edits.rs:1684-1688`). The click would get a cleanup the hover didn't.
- **T-8419 and T-8420 are not mentioned.** T-8420 reads its earlier crossovers beside `old_xos` in `run_line_turnbacks_core`, which step 4 removes. The line numbers in `turns.rs` will also move.
- **Test.** It names no row and no test it extends. Extend `t7319_blueprint_station_waited_crossover_lifecycle` (named in R56), which already covers station delete, line delete and undo. Add the reroute, the redrawn middle and the switched-off move.
- **Missing from the plan:** the worker's commands and done command, a scene to copy or the "2 runs, then stop" line, master's results, a full suite run with automatic crossovers on, and the docs change (`docs/track-and-service.md:712` describes the cleanup on leaving Edit stops).
- **Claims that hold:** `commit_unrouted` and the direct `Op::Line` edit at `lines.rs:797` skip cleanup, and undo drops the off-history cleanup (`history.rs:293-296`).

**Your other questions**
- **Needed only after Construct:** safe while a running line waits for an unbuilt station. Not safe in the switched-off move case in 1.
- **Kept for later platforms at a Terminal:** picked platforms are safe. Unpicked ones keep nothing, same as master.
- **Waiting for blueprint track:** safe while the line has a path. Lost once it is broken.

**Goals**
- T-8438 has no goal in its head tag.
- goal Track 9 further away: a station edit could be refused because the cleanup folded into it is refused. Track 4 has the same risk for drawn track. Doing the cleanup after rerouting and skipping it when it can't apply closes this.
- No other goal is further away.

VERDICT: FAIL - redo simpler: one cleanup inside the edit after lines are rerouted, over only the crossovers that edit's own lines used or waited for, with the older cleanups, the redo step and the backstop deleted

CHECK: FAIL
