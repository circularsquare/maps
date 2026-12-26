# T-7892: an edit never leaves a crossover no line uses

Written 2026-12-26 by the track lead, against tree t7864; second version, after the check of the first (`notes/T-7892-check.md`). One landing, Claude Opus, about 1.5 h. P1: goes out in the same release as T-7864, starts when T-7864 is in.

## What happens

Taking the last stop off an exact line on built track can lay two blueprint crossovers though trains use one (`notes/T-7864-plan.md`, "The unused crossover"). Closing Edit stops takes the spare off. Construct all while Edit stops is still open builds both: cash drops 40.1 where 20.1 is right, and a built one stays for good. Replayed on t7864's build of 12-26 06:06: `artifacts/trainworld/scratch/t7864lead/stray.mjs`.

Cause: `lay_input` lays one past C, which closes a round trip. From that trip `lay_far_end` finds a better place, beside B. Nobody takes the first one off.

## The rule

**D1 as it stands: the game lays a crossover only where the line needs it. So the spare never reaches the map.** No rule row changes, no exception in R81, and nothing that reads blueprints has to know about spares (price, upkeep, the drawing at the click, Construct all).

Turned down:
- Construct all skips spares (first version of this plan): an exception in R81 and three readers in the app to change.
- Construct all does first what closing Edit stops does: the price shown before the press still counts the spare.
- Taking the spare off after the edit: built track gets a new id on a stop click (`t6827`).

## The change

**Lay twice, only when the first try leaves a spare.** The first try shows which crossovers the line ends up using. The second lays just those, from the untouched map, and routes the line over them.

1. **`apply_offer_inner`'s loop over `offer.specs` becomes a function** (`lay_specs`, `wasm/crossovers.rs`): it already lays a given list of crossovers from their `CrossoverSpec`s, joins included. Moved, not copied. What it does with `placed` for an offer stays with the offer.
2. **`lay_edit` (`wasm/turns.rs`)**: `mark` before `lay_line`. After it, a spare is a crossover this call laid (`singles` past the mark) that `crossover_users` names for no line. That already knows Terminal scissors and crossovers a running line waits for. No spare: done, as today. Nothing laid: not even asked.
   With a spare: keep the specs of the used ones, `unlay_to(mark)`, `lay_specs`, then `lay_line` again with no seed.
3. **The second try stands** if every spec was laid, the line runs, no spare is left, and its round trip is no slower than the first by more than `XO_TIE_S`. Otherwise `unlay_to(mark)` and lay as the first time: the spare stays, as today. One second try, never more.
4. **An offer** (`plan_crossovers_for_edit_inner`) must not hold a spare either: it would be counted and priced, and with automatic crossovers on `finish_placer` accepts it by itself, spare included. The line is sketched there for a moment (`verified`), so ask `crossover_users` then. With a spare: unsketch, lay only the used specs, and verify again; the same fallback. One function for "which of these are spare" for both. If it doesn't fit in a few lines, leave the offer and report it.

`relay_broken` and loading stay as they are: closing Edit stops cleans up there. If step 2 covers `relay_broken` for free, take it; loading must not change.

By reading: `unlay_to` takes back pieces, splits, ids and the line's stored way together, and `specs` has one entry for each of `singles` when all were laid by `lay_plan` or `lay_join` (the offer code checks `specs.len() == singles.len()`; do the same, and where it differs, no second try).

## Tests

No new test function (the count of tests no rule names may not rise). Into `t5199`:
1. Past C the exact one-way case expects 0, 1, 0 like the others; T-7864's separate counts and their comment go.
2. In that case, after C is taken off: one crossover more than before, and `unneeded_turnbacks` of all singles is empty. Then on a copy (save and load, or a second scene): `blueprint_quote`'s rows add up to that crossover's cost, and Construct all takes the same off the cash. Fails before the change.
3. `t6827_stop_clicks_never_change_ways` stays as it is and passes.

**Cost of a click:** instructions of the C click before and after (one search more is expected), and of a click that lays nothing (no change).

**Game run:** none for the drawing. The replay above once more on the tree's build: `stray.mjs`, its WASM path pointed at the tree: one crossover after C is off, 20.1 at Construct all.

**Stop and report** if: an old test's result changes; the second try falls back in `t5199`'s scene; `unlay_to` leaves an id or a way behind; it takes over 60 lines in the sim, moved lines not counted.

## Production files

- trainworld/sim/src/track/wasm/turns.rs#lay_edit
- trainworld/sim/src/track/wasm/crossovers.rs#apply_offer_inner#lay_specs#plan_crossovers_for_edit_inner
- trainworld/sim/src/track/wasm/plats_tests.rs#t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks
