# T-8438: a crossover the game planned goes in the edit that leaves it unused

**Build it**, after T-8419 and T-8420 are on master (Opus, budget row "Edit speed"). It replaces T-8414: if that hasn't landed, don't land it, and R81's new words no longer need Anita's yes. This is from reading only; nothing was run.

**Rule:** a planned crossover the game laid goes in the same edit after which no line runs over it, turns back over it or waits for it.

## The one owner
- `Network::unused_planned(xos, except)` in a new `net/planned_xo.rs` is today's `turnbacks_unwanted` (T-8420's `turns.rs:1842`), moved with what it reads: `crossed`, `kept_uncrossed`, `lines_near`, `alone_crossovers`, `waits_for`, `needed_crossovers`, and the line-end and way helpers. They read only the network, the set of game-laid crossovers and the automatic crossovers setting.
- Those two move to `Network`. The set replaces both `TrackApi::placed_turnbacks` and the load-only list `net.auto_turnbacks`, so it is stored once.
- `droppable` and T-8420's `lay_afresh` ask the same function.

## The change
1. In `apply_checked_core` (`world/history.rs:1593`), once the edit is applied, its lines rerouted and its checks passed, ask the owner. This is one step later than the check proposed (after `gone_ops`), so a refused removal can't refuse the player's edit.
2. Remove what it names as a second checked pass that mends nothing (`Apply::PutBack`, or `Trial { mend: false }` on a hover). Merge its result, and put its inverse in front of the edit's own. If that pass is refused, the edit stands and the crossover stays drawn. Undo and redo (`Apply::Restore`) never ask.
3. Hover, click, Construct and its quote all go through here, so they agree. A hover that was paused or called off removes nothing.
4. On load, ask once before `rebuild_service` (`saves.rs:429`), with no history. First check that the player's setting reaches the sim before the load does.

## Deleted
- `run_and_clean`, `with_cleanup`, `run_remove_line_turnbacks`, `sketch_cleanup_turnbacks`, and every `old_xos` or `waited` list kept only for them: `run_line_turnbacks_core`, `apply_offer_inner`, `plan_terminal_turns_ops` (its "off" half), `relay_broken`, `relay_station_ops`, `run_move_nodes`, `apply_removal`. `earlier_xos` keeps its own read of the line's crossovers.
- Step 1 of `finalize_line_crossovers` and its sixth number (`clockEdits.ts:503-506`, `clock.worker.ts:674-676`).
- T-8414's `unused_crossovers`, the `skip` arguments and R81's exception, if landed. What is drawn is then what is priced and built.

## What can go wrong for a player
- **Undo, redo:** the removal is in the edit's inverse, so undo brings the crossover back and redo takes it off. Undoing an edit that laid one removes it, as today.
- **Edit stops open or closed:** no difference any more. Closing only builds and charges for the used ones on built track.
- **One the player drew:** never asked about, since only a piece in the game's set (piece id and track end id) that is unbuilt counts. The same holds for mid-run crossovers accepted from an offer with automatic crossovers off.
- **Laid in this same edit:** not in the set until the edit is done, so it can't be taken.
- **Two lines sharing one:** the owner asks every line within 2 km, so it goes with the last user. In multiplayer an edit is judged on the shared network, whoever made it.
- **Prices:** a planned crossover was never paid for, so nothing is refunded. Rejoining the built track it had cut can re-price that track slightly; quote and charge both include it. Test this.
- **Line broken by deleting its track:** its planned crossovers go in that edit, and undo restores them. With automatic crossovers on, drawing the track again lays them again (`connected_lines`). **With them off, the line stays broken until the player accepts the offer again.** Master does this when Edit stops closes; now it is at once. Keeping them would need a stored list per broken line, so I wouldn't.
- **A switched-off move:** the check says a needed crossover can wait on one after Construct and would be deleted. In `t7546` both game-laid cases get built, so I couldn't confirm it. Try it first. If it is reachable, `waits_for` also counts what a line without a way needs on its planned way; if not, change nothing.
- **Setting switched on later:** crossovers kept for a single platform stay drawn, priced and buildable until the next edit near them.
- **Old saves:** leftovers go at load. A save has no undo history, so nothing can bring them back.

## Work per edit on a big network
- No unbuilt game crossover on the map: one emptiness test.
- Otherwise, before the edit, note which are on a line's path. After it, ask only about:
  - those that were on a path and no longer are;
  - those on no path (waited for, or a way to another platform) with one of the edit's own lines within 2 km. Look these up only for lines the edit names, or that run over its pieces or stop at its stations.
- Route searches run only for those. The removal pass runs only when something goes.
- Count with `edit-work.mjs --saves typical`, then `--saves big`, plus a scratch count of a stop click and a platform hover with 50 planned crossovers on the map. **Stop and report if any edit does over 5% more work than master.**

## Tests
- Extend `t7319_blueprint_station_waited_crossover_lifecycle`. Its raw delete now removes the crossover at once, and its finalize and T-8352 train-count steps go. List each changed expected result.
- Add cases, each with undo and redo comparing the saved bytes: a line rerouted by a track edit; the middle deleted and redrawn, with the setting on and off; two lines sharing one; a drawn one left alone; Terminal turned off; Construct's quote equal to its charge; hover equal to click; an old save with a leftover.
- `agent_cargo.py test --full`, the typecheck, the save checks near loading, and one game run: remove a stop with Edit stops open, screenshot, undo, screenshot.
- Rewrite the "Crossover offers" paragraph in `track-and-service.md`, and R81's row if T-8414 landed. One changelog item, area track. No new strings.

**Goals:** none less true. Track 9 (when a station may be refused) holds because the removal can't refuse an edit.

## Settled by the check (T-8438-check.md, read it whole; these are part of the plan)
- "On a line's path" is `lines_on_edge` plus `line_back` only for the lines the edit names or reroutes (`op`, `der.lines`); never a scan of every line. `der.lines` also counts in the second group above, for reroutes to a shorter way.
- A recursion guard of its own: `row_back`, `trial_light` and `trial_cost` pass `PutBack` and `Trial { mend: false }` too. Both places in `history.rs` that return a success ask.
- Load: the player's crossover setting has to reach the sim with the load (`clockClient.ts` sends it after "loaded" today), `mark_laid_crossovers` runs before the question, and saves before `CONNS_BODY_LEVEL` match crossovers after end ids are given.
- `TrackApi::dry` saves and restores the moved set. The test switch `auto_turnbacks` moves with `turnbacks_enabled`. `drop_turnback_ops` and `unlink_ops` move to `TrackWorld`.
- `t7319_terminal_blueprint_second_scissors_leg_kept_and_finalized` loses its finalize step too.
- Scenes: `scenes::double_line()`, `scenes::y_junction()`, `scenes::straight(...)`. A case that doesn't show in two tries: stop and say which shape is needed.
- Done here at the landing, not in the cloud: `held-saves.mjs`, `edit-work.mjs` typical and big, the game run.

## Production files
- `trainworld/sim/src/track/net/planned_xo.rs`
- `trainworld/sim/src/track/net.rs`
- `trainworld/sim/src/track/net/store.rs`
- `trainworld/sim/src/track/net/service.rs`
- `trainworld/sim/src/track/net/costs.rs`
- `trainworld/sim/src/track/compile.rs`
- `trainworld/sim/src/track/save/decode.rs`
- `trainworld/sim/src/track/save/encode.rs`
- `trainworld/sim/src/track/world/history.rs`
- `trainworld/sim/src/track/world/impact.rs`
- `trainworld/sim/src/track/wasm.rs`
- `trainworld/sim/src/track/wasm/turns.rs`
- `trainworld/sim/src/track/wasm/crossovers.rs`
- `trainworld/sim/src/track/wasm/edits.rs`
- `trainworld/sim/src/track/wasm/links.rs`
- `trainworld/sim/src/track/wasm/lines.rs`
- `trainworld/sim/src/track/wasm/stations.rs`
- `trainworld/sim/src/track/wasm/platforms.rs`
- `trainworld/sim/src/track/wasm/upgrades.rs`
- `trainworld/sim/src/track/wasm/money.rs`
- `trainworld/sim/src/track/wasm/mend.rs`
- `trainworld/sim/src/track/wasm/saves.rs`
- `trainworld/sim/src/track/wasm/vias.rs`
- `trainworld/sim/src/track/wasm/copy.rs`
- `trainworld/sim/src/track/ways.rs`
- `trainworld/app/src/workers/clockEdits.ts`
- `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/track-rules.md`
- `trainworld/changelog/next.json`
