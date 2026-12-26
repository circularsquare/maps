# T-7892: Construct all leaves out automatic crossovers no line uses

Written 2026-12-26 by the track lead, against tree t7864. One landing, Claude Sonnet, about 30 min. P1: goes out in the same release as T-7864, starts when T-7864 is in.

## What happens

Taking the last stop off an exact line on built track can lay two blueprint crossovers though trains use one (`notes/T-7864-plan.md`, "The unused crossover"). Closing Edit stops takes the spare off. Construct all while Edit stops is still open builds both: cash drops 40.1 where 20.1 is right, and a built one stays for good. Replayed on t7864's build of 12-26 06:06: `artifacts/trainworld/scratch/t7864lead/stray.mjs`.

## The rule

**Construct all builds an automatic crossover only if a line uses it or waits for it.** The others stay as blueprints, unpaid, until Edit stops closes and takes them off as today. Construct on one line does this already (replayed). So nothing is deleted at Construct all and no piece changes its id. This is less than the task's goal line says ("first drops"); what the player pays and ends up with is the same.

## The change

`wasm/links.rs`, `construct_blueprint_ops`: leave out of `blueprint_edges()` what `unneeded_turnbacks` returns for the crossovers in `placed_turnbacks` (the same list `finalize_line_crossovers` step 1 makes; one small function for both). About 10 lines. Construct all, its quote (`blueprint_quote`) and the ground question (`blueprint_ground`) all take their list from here, so all three change together.

- `unneeded_turnbacks` keeps what a line runs over and what a running line waits for (T-5834, `crossover_users`). A crossover the player drew is not automatic and is built as today.
- Picking the spare on the map and constructing just that still builds it: the player asked for it.
- **The price list by piece** (`blueprint_piece_costs`) and the switched-off sum in the quote still count the spare while Edit stops is open. Leave them (the panel only shows that sum when something is switched off).

**Not here:** never laying the spare, or taking it off after each click. The first needs a new search order, the second makes built track change its id on a stop click (`notes/T-7864.md`, tree t7864).

## The rule row

R81 in `docs/track-rules.md`, waiting for Anita's yes (ask filed 12-26). The code can start before it; the row and the docs line go in with the landing, in her final wording.

- Old: "Construct all builds what is switched on; Construct builds the selected line, station or piece either way."
- New: "Construct all builds what is switched on, except automatic crossovers no line uses; Construct builds the selected line, station or piece either way."
- Add `construct_blueprint_ops` to its code column. It has five tests already, the most a row may have: leave them.
- `docs/track-and-service.md`, "Construct all and its quote build what is switched on and leave out what is switched off": add "and automatic crossovers no line uses or waits for".

## Tests

1. **New, in `plats_tests.rs`**, beside `t5199`: its one-way corridor, everything built, exact line A B C, C taken off. First check the scene: two blueprint crossovers, `unneeded_turnbacks` names exactly one. Then: the total of `blueprint_quote`'s rows is the used one's cost; Construct all returns 0, cash drops by that cost, the used one is built, the spare isn't; closing Edit stops (`finalize_line_crossovers`) takes the spare off, costs nothing, and the line runs. Fails before the change.
2. **`t5199`**: its `past_c` counts only what stays when Edit stops closes, by leaving out what `unneeded_turnbacks` returns. The exact one-way case then expects 0, 1, 0 like the others, and T-7864's comment and separate counts go. (Really closing Edit stops there would add edits, and the test's undo would take back those.)
3. As they are: `tram_tests.rs` (crossovers waited for, and cleaned up) and `mend_tests.rs`.

**Stop and report** if an old test's result changes: one that lays an automatic crossover without a line and expects Construct all to build it is the likely kind. Send which, don't change it.

**No game run**: test 1 pays through the same call as the button. No player text, no save change.

## Production files

- trainworld/sim/src/track/wasm/links.rs#construct_blueprint_ops
- trainworld/sim/src/track/wasm/crossovers.rs#finalize_line_crossovers
- trainworld/docs/track-rules.md
- trainworld/docs/track-and-service.md
- trainworld/sim/src/track/wasm/plats_tests.rs#t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks
