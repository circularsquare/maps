# T-6340 plan: built automatic crossovers move out of a lengthened platform's way (E32)

**Mid-build call (orchestrator 6, 12-13 07:25, from the Code written review finding 1, claude-reviews/t6340-review.md):** the no-room refusal applies only to a line that ran before the lengthen and would stop running after it (`joined` and the relay fails or the line no longer joins), as R64's `drop_auto_crossover` and `commit_line` already gate it. A line already broken elsewhere never makes the lengthen refuse. This narrows the plan's own refusal to what it meant; nothing else changes.

**Mid-build call 2 (orchestrator 6, 07:50, after the quote 74.06 vs charge 124.06 failure at reach_tests.rs:164):** one charged path, as the review's finding 3 says: keep the unfloored rise in `EditResult` and charge `construction_charge(rise + moved)` both in the quote (`platform_cost`) and the commit, so the two can't differ. With V = 0 it is today's charge exactly; `run_charged_new` and its separate branch go. Find and say what made the quote and charge differ by US$50M before folding. Split `crossovers.rs` and `stations.rs` under the file-length limit by moving whole functions, no behaviour change.

**Mid-build call 3 (orchestrator 6, 08:05, from notes/T-6340-diag.md):** test 1's oracle was wrong, the charge is right. V' is the built value of the replacement crossovers only, trains excluded: assert the twin bought no trains on the lengthen, tie finalize's cash minus trains to the sum of `crossover_built_value` over what it built, and compare quote == cash charged == P + N, N = the built value of the twin's crossovers on the End side only. Same 1e-6, no loosening.

Written 12-13 against master 17bf271c2; revised after Neon's check (notes/T-6340-check.md, all four fixes folded in,
listed at the end) and re-checked against master d9336738b (T-6395 landed).

**E32 waits on Anita (ask a-2026-12-13-36).** The worker builds the plan's default (refuse when no crossover fits) but
leaves the E32 row in docs/track-rules.md as it is, and puts its proposed E32 wording in notes/T-6340.md, as it does the refusal sentence of the track-and-service.md text.

Paths are under `trainworld/sim/src/track/` unless they start otherwise. Nothing here was run. Her words (12-12, on E32): "yeah lets move it and charge for the new crossover ... if theres no
room to fit in the new crossover in its full length we can also squish it a bit".

## Simplest model and invariant
- **Invariant: a crossover the game laid is automatic for its whole life, built or planned, and a save keeps that
  fact.** `placed_turnbacks` (wasm.rs, keyed by piece and its never-reused end id) is the one owner; the save writes
  it as edge flag bit 9 and the load rebuilds it.
- **The fact is already stored; three gates throw it away for built crossovers.** `finalize_line_crossovers` keeps the
  entry when it builds a crossover (crossovers.rs, comment at the end), but `save` keeps only `is_blueprint_turnback`
  ones (saves.rs:390-395), the encoder writes bit 9 only on `!d.built` (encode.rs:1509), the decoder reads it only on
  `!built` (decode.rs:1789), the load restores only `!edge_built` (saves.rs:243), and the load mend records only
  unbuilt laid crossovers (mend.rs:194). Dropping those gates is the whole storage change. No new field, no level bump.
- **Why nothing simpler works:** inferring "automatic" from shape (a single-track diagonal near a station end) can't
  tell it from one the player drew, which must stay put (`t6315_drawn_crossover_stays_put`). Moving the fact onto
  `EdgeData` would also work, but the map carries its `TurnbackRecord` (buffer ways, pins) and has a dozen readers;
  that move buys nothing here.
- **Old saves:** a build from before this change wrote no flag on built crossovers, so in those games they count as
  drawn and the lengthen is refused as today. Forward safe: an older build reading a new save ignores bit 9 on built
  pieces (its decoder gate).
- **Squish needs nothing new.** The relay lays through `lay_turn` and `spot_on_piece_ex` (crossovers.rs), which
  already steps the length down from `AUTO_XO_V`'s to `S_LEAST_V`'s (then the tight fit) when room is short.
- **Charge rule ("charged as new"):** the moved crossover's built value is never credited against the edit. The edit
  charges `built value after - built value before + V`, floored at 0, where V is the built value of the automatic
  crossovers it removed: each one's piece plus its two turnouts (`node_cost_parts` junction part). That is exactly the
  lengthen plus the new crossovers at full price, the same figure as lengthening with planned crossovers and then
  building them. The same `> 1e-9` dust floor as `commit_with` and `trial_light` applies. When V is 0 nothing changes:
  `run_charged` and `r.charge`, with their `refund` and move-plan terms, as today.

## Changes
- **wasm/crossovers.rs**: new `is_auto_turnback(xo)`: live single-track piece whose `(xo, end0)` is in
  `placed_turnbacks`, built or not. `is_blueprint_turnback` becomes `is_auto_turnback && !edge_built`; its readers
  keep their meaning and are untouched.
- **net/costs.rs**: new `Network::crossover_built_value(xo)`: built part of the piece's cost, plus the built junction
  part at each end node `n` only where the crossover makes that junction: `priced_ends(n, built) >= 3` and
  `priced_ends(n, built and not xo) < 3`. That way a node another crossover still keeps a junction at (a parallel one
  from `lay_alongside`, or two dropped crossovers sharing a node) is not counted twice. Evaluated right before each
  `drop_turnback_ops(xo)`. (Not `partial_cost`: that adds every flat crossing in the network.)
- **wasm/saves.rs `save`**: collect with `is_auto_turnback`. **`load`**: restore every flagged live single-track piece
  (drop the `!edge_built` test).
- **save/encode.rs `body_at`**: bit 9 whenever the piece is in `auto_xos` (drop `!d.built`). Doc of `encode_with_auto`.
  **save/decode.rs** (the edge loop): read bit 9 at level 4+ whatever `built`. **net.rs** `auto_turnbacks` doc.
- **wasm/mend.rs `mend_one`**: record every kept laid single (drop `!edge_built`).
- **wasm/stations.rs**
  - `reached_turnbacks`: `is_auto_turnback`.
  - `lengthen_op`: the users map collects lines for every automatic crossover; `lines` becomes a map line -> built
    (true where a dropped crossover that line used was built, read before `drop_turnback_ops`); sum V with
    `crossover_built_value` before each built drop; relay with `lay_line(l, built, ..)`, which already lays built only
    on built host track. Returns V beside `(Op, Laid)`.
  - `set_station_props`: charged path when the station is built and its platform changes, or V > 0, through the new
    edits.rs helper. A planned station with a built automatic crossover in its way therefore pays too.
  - `platform_cost`: when V > 0, quote `r.built_after - r.built_before + V` from the same `trial`, zero at or below
    1e-9; else `r.charge` as today. For a planned station, only when `turnbacks_enabled()` and `placed_turnbacks` is
    not empty, call `lengthen_op` if `reached_turnbacks` finds a built crossover; otherwise it stays free and skipped.
- **world/history.rs**: the `price` closure of `apply_priced`, `apply_off_history_priced` and `commit_priced` also gets
  the `&EditResult`. Callers add an ignored argument: edits.rs:263, :295, :297, rebuild.rs:1963.
- **wasm/edits.rs**: new `run_charged_new(op, moved)`, called only when V > 0: `run_charged` with the price above
  (`moved` = V, the 1e-9 floor). Same dry guard, `pay_owed`, `settle`; `last_trains` stays the trains alone.
- **No room even squished (Anita's question, default built):** for each relaid line, note `runs_join(l)` before the
  drops. Use `lay_line(.., refuse: true)`. Refuse the lengthen with `Issue::TurnbackNeeded { line }` (the existing
  notice "The line needs this crossover to turn back.") when it returns Err, or when a line that closed before no
  longer `runs_join` after it. `lay_input` can return Ok with the line still open: no candidate from
  `propose_cycle`, or `on_dropped` skipping the only spot. This covers planned and built alike, as `drop_auto_crossover`
  (R64) refuses removing a proposed crossover a line needs. Today a planned relay that fails is ignored and the line
  can stop.
- **Docs**: track-rules.md E32 row **unchanged** (waits on ask a-2026-12-13-36). The worker writes its proposed row
  in notes/T-6340.md: "(target: T-6340)" dropped, the refusal clause, `is_auto_turnback`, `save`, `load`,
  `run_charged_new` in Code, the new tests in Check. track-and-service.md:100-102 ("Constructed
  crossovers ... stay in place" becomes: built automatic ones move too, charged as new and shortened to fit; drawn ones
  and Terminal scissors stay; the refusal sentence goes to notes/T-6340.md with the E32 wording); DECISIONS.md: the
  no-credit charge rule. i18n/context.json `issues.turnbackNeeded`: also a lengthen refusal (T-6395 added another
  key in this file, so rebase only).

## Readers, from a search (owner: `placed_turnbacks` in wasm.rs; bit 9 in save/encode.rs)
| Thing | Readers | Change |
|---|---|---|
| `is_blueprint_turnback` | crossovers.rs:1460 (def), :1802, :1994, :2375, :2392; turns.rs:137, :742; stations.rs:1509, :1544; saves.rs:394; tests/reach_tests.rs:128, :137 (stay as they are) | only stations.rs:1509, :1544 and saves.rs:394 switch to `is_auto_turnback` |
| `placed_turnbacks` | wasm.rs:100, :409; crossovers.rs:1460, :1783, :2329, :2375; edits.rs:1222, :1229; saves.rs:241, :247, :391; stations.rs:1311, :1533, :1543; turns.rs:637; upgrades.rs:75; world_data.rs:50; vias_tests.rs:805-809 | none |
| `net.auto_turnbacks` | net.rs:1186; net/store.rs:89; decode.rs:1790; encode.rs:50, :1400; mend.rs:195; saves.rs:242 | gates at decode.rs:1789, mend.rs:194, saves.rs:243 |
| bit 9 / `auto_xos` | encode.rs:53-56, :95, :111, :1405, :1509; decode.rs:1789 | encode.rs:1509 gate |
| `lengthen_op` | stations.rs:1301 (`set_station_props`), :1918 (`platform_cost`) | both take V |
| `price` closure | history.rs:58, :63, :66, :94, :98, :107, :124-127; edits.rs:263, :295, :297; rebuild.rs:1963 | signature |
| t6315 refusal | tests/reach_tests.rs:178-181 (500 m after finalize expects Junction) | becomes the t6340 success case |

## Deletes
- The `!built` / `!edge_built` tests at encode.rs:1509, decode.rs:1789, saves.rs:243, mend.rs:194.
- The 500 m Junction refusal at the end of `t6315_end_station_keeps_its_end_when_lengthened_or_shortened`.
- Nothing in the E32 row until her answer (its change is proposed in notes/T-6340.md).

## What the player will see
With automatic crossovers on, lengthening a station's platform into a crossover the game built now goes through: the
crossover is taken out and a new one is laid past the platform's end, shorter if full length doesn't fit, and the
platform price includes the new crossover at full price (nothing back for the old one). The quoted price matches the
charge. If no crossover fits at all, the lengthen is refused with "The line needs this crossover to turn back." (also
for planned crossovers, which today are moved and can leave the line stopped). Crossovers the player drew and
Terminal scissors still refuse the lengthen. In games saved before this update, crossovers built earlier count as
drawn ones. Changelog: one track item ("Lengthening a platform moves a built automatic crossover past it, charged as
a new crossover"). No new string.

## Edit time
No whole-network scan added (the plan avoids `total_and_built_cost`, which test scans count). V is O(1) per dropped
crossover. `platform_cost` adds one `reached_turnbacks` walk per planned station in the quote. The relay already runs
for planned crossovers.

## Derived state
None new. `placed_turnbacks` stays the one owner; `net.auto_turnbacks` stays a load-time hand-off consumed by `load`.

## Production files
- trainworld/sim/src/track/wasm/crossovers.rs#is_auto_turnback#is_blueprint_turnback
- trainworld/sim/src/track/net/costs.rs#crossover_built_value
- trainworld/sim/src/track/wasm/saves.rs#save#load
- trainworld/sim/src/track/save/encode.rs#body_at#encode_with_auto
- trainworld/sim/src/track/save/decode.rs (edge loop, bit 9)
- trainworld/sim/src/track/net.rs#Network (auto_turnbacks doc)
- trainworld/sim/src/track/wasm/mend.rs#mend_one
- trainworld/sim/src/track/wasm/stations.rs#reached_turnbacks#lengthen_op#set_station_props#platform_cost
- trainworld/sim/src/track/world/history.rs#apply_priced#apply_off_history_priced#commit_priced
- trainworld/sim/src/track/wasm/edits.rs#run_charged_new#commit_off_history#run_priced
- trainworld/sim/src/track/wasm/rebuild.rs (the `apply_priced` call in the rebuild commit)
- trainworld/sim/src/track/wasm/tests/reach_tests.rs#t6315_end_station_keeps_its_end_when_lengthened_or_shortened#t6340_built_automatic_crossover_moves_charged_as_new#t6340_short_room_squishes_then_refuses
- trainworld/docs/track-and-service.md (station lengthening), trainworld/DECISIONS.md, trainworld/app/src/i18n/context.json, trainworld/notes/T-6340.md (proposed E32 row and refusal sentence). Not docs/track-rules.md.

## Tests (fixtures: `terminus_line`, `terminus_track`, `draw_xo` in tests/reach_tests.rs; `reload` copied from wasm/passloop_tests.rs)
1. `t6340_built_automatic_crossover_moves_charged_as_new`. Twin: `terminus_line(true)`, lengthen End to 500, then
   `finalize_line_crossovers` (its built cost is V'); the planned lengthen's charge is P. Case: `terminus_line(true)`,
   `finalize_line_crossovers`, `reload` (give it the twin's cash), so the built crossovers are known only through the
   save. Must show: some built crossover sits under 504 m and `is_auto_turnback`; `platform_cost` equals the cash the
   lengthen takes, and equals P + V' within 1e-6; the line's crossovers are at the twin's spots, all built and
   `is_auto_turnback`; the line runs; a second save and reload keeps them automatic.
2. `t6340_short_room_squishes_then_refuses`. Built crossover as above, with an obstacle (a second station, or a drawn
   crossover, which stays put) past 504 m placed so the room is between the least and the full crossover length,
   both worked out from the same constants the search uses. Must show the new crossover is built, shorter than full
   and at least the least. Then, with the room under the least: refused `TurnbackNeeded`, cash, platform and
   crossovers unchanged. (This half follows the default for ask a-2026-12-13-36; if she picks "let it through", only
   it and the refusal code change.)
- **Stop rules:** step 0 on master, write test 1 and run it: it must fail at the lengthen (Junction). If test 1's
  spots differ from the twin's, or an obstacle shape doesn't give the squish in 2 tries, stop and report the shape.
  Every other t6315 test passes unchanged; any other failure in the full suite is reported, not edited.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (t6340, t6315, then the full default
  suite); the save module's own tests (`agent_cargo.py test save::tests`, track/save/tests.rs) since the encoder changes;
  `node trainworld/checks/gates.mjs --change feature`. Budget row "App logic" without a game run (sim-only, nothing
  in app/ beyond a context string); no benchmarks.

## Overlap with running trees
No shared function. T-6333 edits net/cycle.rs `Pass::*` (read only here). T-6396 edits wasm/route.rs
`route_end_targets`, `route_op_as`. t6285 edits wasm/mend.rs (D6); this plan changes one line in `mend_one`.
**T-6395 landed (d9336738b)**, re-checked: it touched net.rs (an `Issue` variant; this plan edits only the
`auto_turnbacks` doc, now net.rs:1188), rebuild.rs (`culprits`; the `apply_priced` call this plan edits is now
:1963), context.json (another key), track-and-service.md (other paragraphs; the lengthening text at :100-102 is
as quoted) and track-rules.md (other rows). Launch from d9336738b or later; no file in the list changes.

## Neon check findings (notes/T-6340-check.md), all right and folded in
1. Junction double count in `crossover_built_value`: now counts an end's junction only where the crossover makes it.
2. `lay_line` can return Ok with the line still open: the refusal also checks `runs_join` before and after.
3. Dust floor and the V = 0 path: `> 1e-9` floor; V = 0 keeps `run_charged` and `r.charge` with their refund terms.
4. Guards and readers: the `platform_cost` planned-station check is guarded by `turnbacks_enabled()` and a non-empty
   `placed_turnbacks`; the readers table lists reach_tests.rs:128, :137; rebuild.rs line is :1963.

## Estimate and builder
Similar: T-6315 (E32 itself, Astra 22.3 min, +303/-76), T-6299 (Astra, +319/-81), T-6361 (Astra 11.6 min). About
140 changed lines with two tests, plus the full suite: **40-55 min. Builder: Astra** (codex_agent.py), as the
orchestrator set. One landing.

VERDICT: simplest
