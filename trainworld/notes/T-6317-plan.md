# T-6317 plan: track price by track count alone, 0.2 + 0.4 per track

**Mid-build call (orchestrator 9, 12-13 11:50; replaces the 10:20 one after the re-review claude-reviews/t6317-spread-review.md failed it):** take notes/T-6317-design-spread.md's pick (c): a spread is priced by the tracks it moves on each piece, never the piece's own track count: the longest moved track pays 0.6 and each other 0.4, times the piece's double price, no road crossings; built value is that over the built moved tracks, the quote over all moved tracks minus built value, so Construct charges the quote exactly and planning never moves built value. One helper beside `tracks_share` in cost.rs; the tree's built/planned if/else goes.

Written against master 850d6f85d; the Neon check's fixes folded in (notes/T-6317-check.md). Paths are under `trainworld/sim/src/track/` unless they start with `app/`, `checks/`,
`docs/`, `wiki/` or a root file. Nothing here was run. Ack for Anita already noted on the task (a price rule a player
reasons about).

## Simplest model and invariant
- **Invariant: a piece's track costs `tracks_share(n)` of double track, where n is how many tracks it has:
  0.2 + 0.4 n (single 0.6, double 1.0, four 1.8), 0 for none. Nothing about the ways the tracks run enters the price,
  the upkeep or the built value.**
- Today `cost::tracks_share(ways)` gives each track 0.5 where a neighbour runs the other way (or two-way) and 0.6
  otherwise, so the price reads the ways. That forced a lie (DECISIONS 2026-11-28, T-4520: flipping a way on built
  track raises the built value with no charge) and a rule that connections never reprice (T-4775).
- Count-only is the store-once answer: the share is a function of a number every piece already stores
  (`TrackRec` count), so there is nothing to keep in step when a way changes. Nothing simpler: it is one line.
- **Exact at 1 and 2.** Compute it as `SINGLE_TRACK_COST + TRACK_SHARE_PER * (n - 1)` with a new
  `params.rs` const `TRACK_SHARE_PER = 0.4`, so single and double come out bit-identical to master (0.2 + 0.4 in
  floating point is not 0.6). That is still "0.2 a piece plus 0.4 a track"; docs and wiki say it that way.
- **Upkeep follows the same share** (it does today: `share_factor`, `edgeUpkeepAt`). One rule for price and upkeep.
- **Fold the old count spelling too.** `track_factor`, `price_scale` and `track_cost_parts_t` carry their own
  "1 track 0.6, else 1.0" rule, wrong for 3+ tracks (a refused ghost of 4 tracks is priced as a double). They call
  `tracks_share(tracks)` instead. Every caller passing 1 or 2 gets the same number; the ghost multiplier is
  track over base, both scaled alike, so it does not move.

## Before and after (share of double track; price and upkeep alike)
| Tracks, ways (left to right) | Now | After |
|---|---|---|
| 1, any way | 0.6 | 0.6 |
| 2, A B (or either two-way) | 1.0 | 1.0 |
| 2, A A (both one way, same direction) | 1.2 | 1.0 |
| 3, A both B (the default) or A B A | 1.5 | 1.4 |
| 3, A A B | 1.6 | 1.4 |
| 3, A A A | 1.8 | 1.4 |
| 4, A B A B (two pairs side by side) | 2.0 | 1.8 |
| 4, A A B B (by direction, the default) | 2.2 | 1.8 |
| 4, A A A A | 2.4 | 1.8 |
| 6 (default, alternating) | 3.0 | 2.6 |
| 16 (default) | 8.0 | 6.6 |
| Old save's quad: two double pieces in a bundle | 2.0 | 2.0 (two pieces, 1.0 each) |

At viaduct (1.0x, $75M per km of double): default 4 tracks $165M per km now, $135M after.

## Changes
- **params.rs:** `TRACK_SHARE_PER = 0.4` beside `SINGLE_TRACK_COST`, with a one-line why (the per-track step).
- **cost.rs**
  - `tracks_share` takes a track count, not ways. Doc comment states the rule and the exactness at 1 and 2.
  - `track_factor`, `price_scale`, `track_cost_parts_t`: their `tracks == 1` branch becomes `tracks_share(tracks)`.
  - Test `t4024_tracks_share_by_the_per_track_rule` is replaced by `t6317_tracks_share_by_count`: 0 gives 0;
    1 equals `SINGLE_TRACK_COST` and 2 equals 1.0 with `assert_eq!` (bit-exact); 3, 4, 16 give 1.4, 1.8, 6.6.
- **compile.rs**
  - `edge_share`: `tracks_share(recs.n())`; no `ways(right_hand)` (drops a Vec per pricing call).
  - `built_share`: unchanged meaning (full share where nothing is planned); else `tracks_share` of the count of
    tracks not planned. Signatures of both stay, so their readers in net/costs.rs need no edit.
- **passing.rs `passing_quote`:** the delta is `tracks_share(tracks.n())` minus `edge_share(e)`.
- **wasm/edits.rs `run_free`, wasm/oneway.rs `set_tracks_way`:** doc comments drop the "per-track price values a
  same-way pair" clause. A way set stays free (`run_way_plan` unchanged).
- **wasm/snapshot.rs** (the const parity test): also parse `TRACK_SHARE_PER` from app/src/game/trackShare.ts.
- **app/src/game/trackShare.ts:** `TRACK_SHARE_PER` const; `tracksShare(n, single)` and
  `builtShare(n, plannedCount, single)` by count, same formula and order of operations as the sim.
- **app/src/game/regionRules.ts `edgeUpkeepAt`:** `builtShare(e.tracks, e.plannedSlots?.length ?? 0, m.upkeepSingle)`;
  `ways` leaves its parameter type. The running side is then unused (the tsconfig fails unused parameters and
  locals), so `rightHand` leaves `edgeUpkeepAt` and `upkeepSharesFor`, and their callers drop it:
  app/src/game/regionMoney.ts `edgeUpkeep` and `upkeepShares` (and `rightHand` from its import from ./world), and
  app/src/workers/clockWorked.ts at the `upkeepSharesFor` call. If nothing else reads the clock state's
  `rightHand` field after that (grep), it goes too; otherwise it stays.
- **app/src/ui/trackPrice.ts:** `trackMult`, `multText`, `unitPrice`, `levelTip` lose `ways`; the `rightHand` import
  goes (unused); comment at the top of `trackMult` states the new rule.
- **app/src/ui/ToolBar.tsx `TrackBar`:** the `ways` it builds from `buildWays`/`previewSlotWays` only for the price
  goes; the calls drop it. `WayPicker` still reads both signals.
- **Tests to update** (each must show the new rule; any other failure is a stop, see below):
  - wasm/trackflip_tests.rs `t4520_a_way_set_on_built_track_is_free`: the flip to A A leaves the built value equal
    to master's double (within 1e-6) and cash unchanged, undo and redo too. This is the invariant test.
  - wasm/addtrack_tests.rs `t4024_double_to_four_tracks_in_two_adds`: third and fourth tracks each preview 0.4 of
    the double's price; four tracks total 1.8 of it.
  - wasm/addtrack_tests.rs `t4085_built_double_takes_a_blueprint_track`: a third track on a built double previews
    0.4 of the double's price (was 0.5).
  - wasm/quad_piece_tests.rs `the_4_button_lays_one_piece` (1.8x double) and
    `any_count_lays_one_piece_priced_per_track` (want = `tracks_share(n)` times the double, ghost the same).
  - wasm/quad_edit_tests.rs `quad_preview_multiplier_and_price`: quad over double is 1.8 (was 2.2); doc comment
    likewise. The multiplier asserts hold.
  - wasm/bundle_ways_tests.rs `t6080_set_route_ways_lays_set_and_prices_by_ways`: A B A B and A A B B quads now
    price the same (within 1e-6), the test's name and doc comment saying so (for example
    `t6080_set_route_ways_lays_set_ways_priced_alike`).
  - wasm/bundle_ways_tests.rs `t6080_preview_slot_ways_and_price_match_carried_ways`: comment and message say the
    auto and A B A B quads price the same; the assert itself holds.
  - wasm/quad_edit_tests.rs `high_speed_quad_is_two_high_speed_doubles` uses old quads (two pieces): stays 2.0, no edit.
- **Standing checks (edit, not run):** checks/t3153-trackmode.mjs and checks/t3166-quad.mjs: "about 1.8 times the
  double" (today's 1.8-2.2 window would sit exactly on its lower edge).
- **Docs:** docs/track-and-service.md "One track of a double" (the free-way sentence) and "Add a track" (Priced by);
  docs/ui-building.md the More button's price sentence and the ghost multiplier sentence; SPEC.md the 4 button
  sentence ("priced half a double a track"); DECISIONS.md: drop the T-4520 "Lie" clause, trim T-4775's "never change
  a price" to the save part, add a T-6317 line (price by count, 0.2 + 0.4 n, upkeep too, why: her agreement with a
  player, ways no longer reprice).
- **Wiki:** wiki/tracks.md "More tracks", wiki/upkeep.md, wiki/levels-and-tunnels.md ("Four tracks are two lots of
  double"), then `python trainworld/tools/wiki_build.py`. Draft, markers for the two consts:
  "Single track costs 0.6 of double, and each more track adds 0.4, whichever way the tracks run."

## Readers, from a search
- `cost::tracks_share`: cost.rs:668 (def), :804-811 (test); compile.rs:267 `edge_share`, :309 `built_share`;
  passing.rs:189. Comments naming it: wasm/edits.rs:279, wasm/oneway.rs:72-73, wasm/trackflip_tests.rs:363-364.
- `edge_share` / `built_share` (values move, code does not): net/costs.rs:24, :39 (t6340's file, no edit);
  net/edit.rs:721 `price_at`; compile.rs:305, :319 `planned_cost`; wasm/money.rs:661 (upkeep); wasm/rebuild.rs:1850.
- `edge_cost` readers whose figures move for 3+ track pieces: net/spread.rs:1741 `pushes_price` (a station's pushed
  track priced at edge_cost / n: 0.45 a track on a quad, was 0.55); legacy.rs:381-382 (merge check, same rule both
  sides); net/derive.rs:125 (repriced at load, so old saves need nothing).
- `track_factor` / `price_scale` / `track_cost_t`: wasm/money.rs:145 (1 and 2); wasm/draw.rs:223 (2);
  wasm/edits.rs:1090 (`preview_out`, any n); world/ops.rs:925 (`preview`, any n), :961 (2); net/costs.rs:200 (2);
  lv_tests.rs:16 (2).
- `SINGLE_TRACK_COST`: params.rs:168; cost.rs:662, :671, :699, :711; app/src/ui/trackPrice.ts:19;
  app/src/ui/Blueprint.tsx:109 (unchanged); wasm/snapshot.rs:750.
- TS: trackShare.ts:48 `tracksShare`, :59-62 `builtShare`; trackPrice.ts:9 (import), :28, :33, :35, :51-53;
  regionRules.ts:163, :170, :186, :189; regionMoney.ts:16 (import), :47, :54, :57; workers/clockWorked.ts:47, :99,
  :159; ToolBar.tsx:182-189, :199, :201, :209, :254; map/trackTagRows.ts:187 (no ways, unchanged).
- Tests reading the per-way price: cost.rs:804-811; trackflip_tests.rs:363-386; addtrack_tests.rs:102, :122, :140,
  :284; quad_piece_tests.rs:17, :29, :40-58; quad_edit_tests.rs:150-164; bundle_ways_tests.rs:388-408, :526-557.
- net/costs.rs line numbers are from 850d6f85d; T-6340 is landing there, so the builder re-greps them (no edit in
  that file either way).
- Owner: `cost::tracks_share` with `params.rs` consts; trackShare.ts is the checked mirror.

## Deletes
- The `ways` argument of `tracks_share`, `tracksShare`, `builtShare`, `trackMult`, `multText`, `unitPrice`, `levelTip`.
- The `ways` array `TrackBar` builds for the price.
- The `rightHand` parameter of `edgeUpkeepAt` and `upkeepSharesFor`, its passing in regionMoney.ts and
  clockWorked.ts, and the `rightHand` imports in regionMoney.ts and trackPrice.ts.
- The `tracks == 1 { 0.6 } else { 1.0 }` branches in `track_factor`, `price_scale`, `track_cost_parts_t`.
- The T-4520 lie in DECISIONS, docs/track-and-service.md and the two code comments; the price half of T-4775.
- The per-way cases of the cost.rs test and the "A A is valued above a double" assert.

## What the player will see
Track costs 0.2 of a double plus 0.4 for each track in the piece, whichever way the tracks run: single 0.6, double 1,
three tracks 1.4, four 1.8. Wide track gets cheaper: four tracks were 2.2 times double by default (2.0 as two pairs),
now 1.8; upkeep drops the same way. Setting a track's direction never changes what track is worth. The Build tab's
price line and level hovers, the ghost's price, Add a track's price (each track now adds 0.4 of a double) and the
blueprint total show the new figures. In an existing game, pieces of three or more tracks, or two tracks running the
same way, are worth less and cost less upkeep a day from load; cash is untouched (nothing is refunded or charged).
Two separate doubles laid side by side, including older saves' quads, stay two pieces at 1.0 each, so a four-track
piece is cheaper than two doubles. No in-game strings change; one changelog item (area: building track, the old and
new figure for four tracks).

## Edit time
No new scans, loops or cache skips. `edge_share` stops building a ways Vec on every pricing call: a little faster.

## Derived state
None new. `edge_cost` is already derived from the share at load (net/derive.rs) and on edit (net/edit.rs); old saves
reprice on load. A way change no longer moves `edge_cost`, so it no longer marks pieces repriced.

## Production files
- sim/src/track/params.rs#TRACK_SHARE_PER
- sim/src/track/cost.rs#tracks_share#track_factor#price_scale#track_cost_parts_t#t6317_tracks_share_by_count
- sim/src/track/compile.rs#edge_share#built_share
- sim/src/track/passing.rs#passing_quote
- sim/src/track/wasm/edits.rs#run_free
- sim/src/track/wasm/oneway.rs#set_tracks_way
- sim/src/track/wasm/snapshot.rs (the const parity test)
- sim/src/track/wasm/trackflip_tests.rs#t4520_a_way_set_on_built_track_is_free
- sim/src/track/wasm/addtrack_tests.rs#t4024_double_to_four_tracks_in_two_adds#t4085_built_double_takes_a_blueprint_track
- sim/src/track/wasm/quad_piece_tests.rs#the_4_button_lays_one_piece#any_count_lays_one_piece_priced_per_track
- sim/src/track/wasm/quad_edit_tests.rs#quad_preview_multiplier_and_price
- sim/src/track/wasm/bundle_ways_tests.rs#t6080_set_route_ways_lays_set_and_prices_by_ways#t6080_preview_slot_ways_and_price_match_carried_ways
- app/src/game/trackShare.ts#TRACK_SHARE_PER#tracksShare#builtShare
- app/src/game/regionRules.ts#edgeUpkeepAt#upkeepSharesFor
- app/src/game/regionMoney.ts#edgeUpkeep#upkeepShares
- app/src/workers/clockWorked.ts (the `upkeepSharesFor` call; the `rightHand` state field if unread)
- app/src/ui/trackPrice.ts#trackMult#multText#unitPrice#levelTip
- app/src/ui/ToolBar.tsx#TrackBar
- checks/t3153-trackmode.mjs, checks/t3166-quad.mjs
- docs/track-and-service.md, docs/ui-building.md, SPEC.md, DECISIONS.md
- wiki/tracks.md, wiki/upkeep.md, wiki/levels-and-tunnels.md, wiki/read/ (rebuilt)

## Done command, fixture, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one game run (`node trainworld/checks/play.mjs`):
  Build tab, 4 tracks at viaduct reads $135M per km (master $165M); single and double read as on master.
- `python trainworld/tools/wiki_build.py` from the maps root
- `node trainworld/checks/gates.mjs --change feature`
- **Stop rule:** single and double must price bit-identical to master (the new cost.rs test's `assert_eq!`s). Any
  failing test not listed above under "Tests to update" is a stop: report it with what it expected and got.
- **Fixtures:** free ground `api()` in wasm/quad_piece_tests.rs; `scene(true)` in wasm/trackflip_tests.rs (built
  double, way flip); `scene(rh)` in wasm/addtrack_tests.rs.
- **Budget row:** App logic (typecheck, one game run) plus the plain Rust suite; no `--full` (no route or capacity
  change); no figure diff needed, trips do not read track price; no benchmarks.

## Overlap
- t6340 edits net/costs.rs `crossover_built_value` and net/stations.rs `platform_cost`: this plan reads
  `edge_share`/`built_share` there but keeps their signatures, so no edit in either file. Shared function:
  `cost::tracks_share` (and through it `edge_share`, `built_share`), owned here.
- t6348 edits net/cycle.rs reversal pricing: untouched here.

## Estimate
Similar Astra landings: T-6397 12 min (+18/-41), T-6286 4 min; Opus T-4520 fixes 42 min. About 30 small edits over
26 files (+80/-75 lines) plus docs, wiki rebuild and a WASM build: **35-45 min**. Builder: Astra.

VERDICT: simplest
