# T-7892: an edit never leaves a crossover no line uses

Written 2026-12-26 by the track lead, against tree t7864; second version, after the check of the first (`notes/T-7892-check.md`); the four gaps of its own check (`notes/T-7892-check2.md`) are in below, each read in the code. One landing, Claude Opus, about 1.5 h. P1: goes out in the same release as T-7864, starts when T-7864 is in.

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
2. **`lay_edit` (`wasm/turns.rs`)**: `mark` before `lay_line`. After it, a spare is a crossover this call laid (`singles` past the mark) that line `l` neither uses (`line_crossovers(l)`, Terminal scissors included) nor waits for (`waits_for(l)`, asked only when the first leaves one over, since it routes). Only line `l`: no other line's way changes here, and `crossover_users` would read every line of the save, on hovers too. Ask before `lay_edit`'s own `relay_broken`, which lays what a running line will need later. No spare: done, as today. Nothing laid: not even asked.
   With a spare: keep the specs of the used ones, `unlay_to(mark)`, `lay_specs`, then `lay_line` again with no seed and **`force` true**: `lay_specs` has laid the crossovers already, so `lay_line` sees nothing new laid and would keep the old way of a line that still runs.
   Everything counts from the mark: `apply_offer_inner` calls `lay_edit` with `specs` and `singles` already filled. So the used specs are `specs[mark[7]..]`, matched with `singles[mark[5]..]`, and those from before stay.
3. **The second try stands** if every spec was laid, the line runs, no spare is left, and its round trip is no slower than the first by more than `XO_TIE_S`. Otherwise `unlay_to(mark)` and lay as the first time: the spare stays, as today. One second try, never more.
4. **An offer** must not hold a spare either, in both places that make one, `plan_crossovers_for_edit_inner` and `check_detour_offer` (`wasm/detour.rs`). Both call `lay_input` straight: it would be counted and priced, and with automatic crossovers on `finish_placer` accepts it by itself, spare included. The line is sketched there for a moment (`verified`), so ask then, for that line alone as in 2. With a spare: unsketch, lay only the used specs, and verify again; the same fallback. For the detour, the time saved and the price are those of the second try. One function for "which of these are spare" for all three. If the offers don't fit in a few lines each, leave them out and report it.

`relay_broken` and loading stay as they are: closing Edit stops cleans up there. If step 2 covers `relay_broken` for free, take it; loading must not change.

By reading: `unlay_to` takes back pieces, splits, ids and the line's stored way together, and `specs` has one entry for each of `singles` when all were laid by `lay_plan` or `lay_join` (the offer code checks `specs.len() == singles.len()`; do the same from the mark on, `specs.len() - mark[7]` against `singles.len() - mark[5]`, and where they differ, no second try).

## With it: a shift-click tries the next places too

T-7864's rule (where the quickest place can't be built, a click takes the next quickest that can) holds for a click on a station, a platform and Add a stop after. A shift-click for a one-way stop still tries one place, so it can stop a line another place would keep running. Found by reading; no player reported it. In here because it is one call:

- `one_way_stop_in` (`wasm/lines.rs`), the `Err(cands)` arm for a station the line doesn't stop at: after `pick_best_runs` gives the first, `put_stop(id, first, false, true, ...)` in place of `commit_line_edit`, its `next` being `pick_best_runs` over the same `cands` with `left_out`. Where `pick_best_runs` finds none at all, it refuses as today.
- The other arms stay: there the line passes the station already, or the stop has only one place.
- Waypoints: nothing. A waypoint goes on the piece clicked, so there is no next place.
- `docs/track-and-service.md`, the sentence on the next quickest place: shift-click joins its list.
- If it takes more than about 10 lines, or an old test changes, leave it out and report it.

## Tests

No new test function (the count of tests no rule names may not rise). Into `t5199`:
1. Past C the exact one-way case expects 0, 1, 0 like the others; T-7864's separate counts and their comment go.
2. In that case, after C is taken off: one crossover more than before, and `unneeded_turnbacks` of all singles is empty. Then on a copy (save and load, or a second scene): `blueprint_quote`'s rows add up to that crossover's cost, and Construct all takes the same off the cash. Fails before the change.
3. `t6827_stop_clicks_never_change_ways` stays as it is and passes.
4. Shift-click, in `t7618_a_click_takes_a_place_it_can_build`: with one place refused (`REFUSE_PLACES` 1), a one-way stop goes in at the next, the line runs, and the count is back at 0. Before the change the count stays 1. A scene where the line doesn't pass the station yet and `can_one_stop` is true.

**Cost of a click:** instructions of the C click before and after (one search more is expected), of a click that lays a crossover and no spare (next to nothing more), and of one that lays nothing (no change).

**Game run:** none for the drawing. The replay above once more on the tree's build: copy `stray.mjs` into your own scratch folder and point its WASM path at the tree's: one crossover after C is off, 20.1 at Construct all.

**Stop and report** if: an old test's result changes; the second try falls back in `t5199`'s scene; `unlay_to` leaves an id or a way behind; the crossover part takes over 60 lines in the sim, moved lines not counted.

## Production files

- trainworld/sim/src/track/wasm/turns.rs#lay_edit
- trainworld/sim/src/track/wasm/crossovers.rs#apply_offer_inner#lay_specs#plan_crossovers_for_edit_inner
- trainworld/sim/src/track/wasm/detour.rs#check_detour_offer
- trainworld/sim/src/track/wasm/plats_tests.rs#t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks
- trainworld/sim/src/track/wasm/lines.rs#one_way_stop_in
- trainworld/sim/src/track/wasm/stop_edit_tests.rs#t7618_a_click_takes_a_place_it_can_build
- trainworld/docs/track-and-service.md
