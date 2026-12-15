# T-6670 plan: one-way stations pick their direction like any clicked stop (candidate 9; removes R50, E23)

Written 12-15 against master as of 2f0b4ffee (read, not run). Paths are under `trainworld/sim/src/track/` unless they
start with `docs/`. A removal: nothing new for players, and one tie-break changes, which she accepted with candidate 9
("on a rare tie, the stop may land in the other direction").

## Simplest model and invariant
- **Invariant: which run a one-way station goes in is the page's general rule: the quicker round trip in seconds,
  ties going as D4's do (run 0 last).** No rule of its own.
- Today `runs.rs` `autofill_in` already does this in all but one detail:
  - With a path hint (the line's current round trip) it takes the run that passes the station there. Stopping where a
    run already passes costs only the dwell, so that run is the quicker one: the general rule, read cheaply. R50's
    first half.
  - Without a hint it routes the line through its other stops (`plain_cycle`) and takes the run that passes it: the
    same argument. R50's second half.
  - A station neither run passes is tried in each run, and the quicker round trip wins (E23). The one difference:
    a tie within 0.001 s goes to the run with fewer reversals (`net::quicker`), where every other placed stop's tie
    goes after the last stop, then closest stops, then run 0 (D4).
- **The change:** E23's comparison uses seconds alone, a tie keeping the first run tried (run 0). Then R50 and E23
  state nothing the general paragraph ("Everything not set goes by the round trip's seconds") and D4 don't, and go.
- **Why not more:** pricing the clicked one-way station's two runs through `choose_runs` (D4's pricer, with new
  crossovers) instead of inside `autofill_in` would put one pricer behind every click, but `autofill_in` is also how
  set-stops, reorders and loads place one-way stations with no click, so its routing stays either way. Not needed for
  the rows to be true; not done.
- **Rows:** removes R50, E23; adds none; D4's wording unchanged (its Code and Check cells gain the `autofill_in` read).
  Net -2.

## Track rules (approved at planning)
- **R50** removed. **E23** removed.
- **D4** wording unchanged. Code cell adds `runs.rs` `autofill_in`. Check cell adds `wasm/oneleg_tests.rs`
  `t3651_passing_tracks_click_order_never_matters`, `t3672_lines_saved_before_the_rule_load` (moved from R50 and E23).
- `net/cycle_tests.rs` `t6120_quicker_prefers_seconds_then_reversals` leaves the page with E23: `quicker` still serves
  the loop-turn offers (route_search.rs:133), which no row names.

## Changes
- **runs.rs `autofill_in`:** in the block commented "E23" (the per-station loop over `0..2` runs after `route_keep`),
  compare `c.cost_s` against the best so far with the same 0.001 s window `quicker` uses, keeping the earlier run on a
  tie; the reversal count (`path_reversals` sum) is no longer read there. The comment names the general rule and D4.
- **docs/track-rules.md:** the two rows go; D4's cells as above.
- **docs/track-and-service.md** "Per-direction stops" (:1657, "Which run takes such a station is read from the line's
  quickest round trip through its other stops"): one clause, "ties to the way out, as for any clicked stop (D4)".

## Readers, from a search
| Thing | Defined | Readers | Owner |
|---|---|---|---|
| E23 block | runs.rs:636-653 | inside `autofill_in` only | runs.rs |
| `net::quicker` | net/cycle.rs:393 | runs.rs:647 (goes), wasm/route_search.rs:133 (stays), cycle_tests.rs:706-720 | net/cycle.rs |
| `autofill_in` | runs.rs:542 | lines.rs `slot_cands`, `refill`, `edited_stops_in`, `best_runs` (:1067, :1351, :1385, :1494); platforms.rs `plan_click` (:1120, :1145); runs.rs `autofill`, `seed_empty_lap1` (:519, :526), `resplit_routed` (:1016); wasm/gap.rs:460; wasm/onetrack.rs:222; wasm/order_table.rs:523; world/impact.rs:316; world/load.rs:82 (the load path: a line whose saved route fails its check is refilled here); runs_tests.rs:511, :908 | runs.rs (signature unchanged) |

## Deletes
- The reversal count and `quicker` call in `autofill_in`'s E23 block.
- Rows R50 and E23.

## What the player will see
Nearly nothing. A one-way station (on one-way track, or a one-track station on double track) still goes in the
direction whose round trip is quicker. Only where both directions take the same seconds to within a thousandth of a
second, and differ in how often the train reverses, the stop now goes on the way out instead of the way with fewer
reversals. Reversal time is already in the seconds, so that tie needs two routes that differ in reversals yet take the
same time. Lines in saves keep their stops until edited, except a line whose saved route fails its check at load
and is refilled (world/load.rs), which meets the same rare tie. No player text, no changelog item (too fine to describe).

## Note for the orchestrator (not a question)
- Her 12-11 answer ("pick the quickest run with reversal only breaking ties, be consistent") made E23 and the
  loop-turn offers share `quicker`. After this, loop-turn offers alone break ties by reversals. Her 12-15 yes to
  candidate 9 accepts the one-way case changing; if consistency matters more, the loop-turn tie could follow (one line
  in route_search.rs, no row). I would leave it.

## Edit time and derived state
- **Edit time ok:** one fewer read per tried run; same routing calls.
- **Derived state: none.**

## Production files
- sim/src/track/runs.rs#autofill_in
- docs/track-rules.md; docs/track-and-service.md

## Tests and done command
- No new test: a seconds tie with different reversals has no scene in the library, and the rule is now the page's
  general one (agents rule on unit tests: not for code unlikely to break).
- Existing guards: `t3651_passing_tracks_click_order_never_matters`, `t3672_lines_saved_before_the_rule_load`, and the
  whole `oneleg_tests.rs` must pass unchanged. A test that pinned the reversal tie: stop and report it.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (a split rule moves stops between runs),
  then `node trainworld/checks/gates.mjs --change delete`. `autofill_in` is on the load path (world/load.rs:82), so
  the landing also runs `node trainworld/checks/held-saves.mjs` (her held saves load with the same routes); a route
  that moves there is a stop-and-report, never a re-pin. The orchestrator's NYC figure diff at landing should show no
  line moving.

## Estimate and builder
- Similar: T-6120 (the same block, +47/-11) landed 34 min after launch. This is smaller in code, with the full suite:
  **about 35 min**. Builder: Gemini Neon.
- Overlap: T-6665 edits runs.rs `resplit_routed` (E20), another function of the same file; either order, a trivial
  rebase. docs/track-rules.md is shared with T-6665..T-6669 and T-6671 (different rows).

VERDICT: simplest
edit time ok
derived state: none
visible: as asked (a seconds tie between the two directions now goes to the way out)
