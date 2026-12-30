# T-8362 (T-8333 package F): a price question reads kept station prices

**Call made mid-build, 12-29 23:28 (orchestrator, to t8362):** Opus review: trainworld/notes/T-8362-review.md in the main checkout, read it whole. Station prices themselves never go stale; the count of standing sketches does, in three places (edits.rs:1473, mend.rs:316, a mend that is kept). 1. Mend all three with one shape: `sketch` returns its own type that only `unsketch` or a new `keep` accepts, so a raw inverse doesn't compile there. Then follow every caller the review only searched (bridges, flyover, onetrack, route, upgrades, manual_crossover) and the early return at move_draw.rs:426, which leaves its sketch standing: take it back there. 2. If you see a way without a counter kept in step by hand (the world itself knowing which sketches stand), take it instead, when it is simpler. Say which you chose and why. 3. Tests: a hover that takes back its own trial, then a drawing quote over a planned move; a load with a kept mend, then an edit; and one random run of about 200 station and track edits, undos, refused edits and quotes with a fixed seed, each compared to the bit with a whole rebuild. Keep that one under ten seconds. 4. One line in the note on node_now (kept.rs:250), a planned station with held sides: could a preview now read a stale side, yes or no, with the reason. Then your filtered tests, --min 2, up to 40 minutes of waiting for cores. The rest under Left as before.

**Call made mid-build, 12-29 23:32 (orchestrator, answering t8362's question 1):** Approved: remove the station_built condition in node_now, so planned stations with held sides are covered too. A price that can go stale isn't a note, and such stations are rare. Add one test that shows it: a planned station with held sides, a change of track far off, then a quote, equal to a whole rebuild. If no scene makes the price differ even without the change, say so and keep the change anyway. In the report: how many stations it refreshes per track change on the big save, by reading or by the edit-work count at the landing. Question: "T-8362 review 4: spread_split prices fresh held curves even on fully_held unbuilt stations, which have no stored pushes. done_with refreshes held after real edits but trials do not, so distant changes can escape the kept readers. I would remove just the station_built condition in node_now so existing held readers cover planned sides too, at the cost of refreshing those rare stations on every track change. Approve, or leave this as a note only?"

**Call made mid-build, 12-29 23:50 (orchestrator, answering t8362's question 2):** Yes, as you propose: the filtered tests with the random run, gates and the compile check, then report. --full, WASM, held saves and edit-work are the landing's; name them under Left with their commands. Question: "T-8362 closing scope: the resume says filtered tests and the rest under Left as before, then says --full and held saves now. I would run the filtered cases, gates and compile check and leave --full, WASM, held saves and edit-work to landing if this is another review checkpoint. Is that what you want or should I do the full closing list?"

**Call made mid-build, 12-30 00:36 (orchestrator, to t8362):** The second Opus review passes (trainworld/notes/T-8362-review-2.md on master). Two small additions to the tests' reach, no change of behaviour: (1) world/history.rs unsketch: debug_assert that the sketch taken back is the last one standing, as the review words it. If a test then fails, a caller takes back in the wrong order: that is a real fault, report it, don't loosen the assert. (2) wasm/kept_tests.rs, the 200-step run: count the edits that succeed and assert a minimum a little under what the fixed seed gives, and say in the note how many of 200 succeed; if under half do, change the setup so that more do, no expected result. Then agent_cargo.py check and the kept-money, move and construct tests by filter. Nothing else. No cores within ten minutes: Code written, with the commands under Left.

12-29, from reading master (f9a3e75a5), the saved edit-work counts and Anita's recording (play2-2026-12-29.json). No new run. Build after T-8334, which holds history.rs, money.rs and move_plan.rs.

## What exists
A trial that must say what it costs adds up the whole network twice, before and after (`tally`, net/costs.rs:355). The sum itself is cheap. Pricing a station is not: `station_price` looks for the pieces, anchors and platforms round it, and every station is priced each time.

edit-work, save `big`, stack83's run (`artifacts/trainworld/edit-work/cache/big.json`), instructions:

| Step | Total | Of it |
|---|---|---|
| `station-hover` (`preview_station_as`) | 3,297M | nearly all the two sums: `tally` alone 9M, `pieces_near_within` 673M, `anchor_keys_with` 414M, `platforms_on` 352M |
| `blueprint-quote` | 3,956M | the same functions with the same counts, so about four fifths |
| `open-hover` (track, priced by what it touches) | 24M | |

In her recording: 129 slow `blueprintQuote` 89.3 s, 12 `addTrack` 8.0 s, 5 `constructCost` 2.7 s, of 982 s of the clock worker. Edits waited 16.8, 1.6 and 1.5 s behind them. `addTrack` runs `trial` one or more times; that its time is these sums is inferred from the code. The 1.0 s that edits waited behind previews was all in front of track edits, not stations.
What to use: `Kept` (wasm/kept.rs) holds each station's and piece's price between edits. Real edits already charge from it (`commit_edit` with `PriceReader`, T-7738), and so does a trial (`trial_cost`, history.rs, called in crossovers.rs `price_laid`).

## Rule
A question about a price reads the kept price of every station its edit doesn't touch. The sum, its order and the bill's rows stay as they are.

## What is kept, and what drops it
Nothing new is kept between edits. Hidden levels and theme don't reach a price. `NodeK` gets the six parts `node_cost_parts` gives (station, upgrades, junction; to the total and the built cost), beside their two sums.

| Must drop it | How it is seen |
|---|---|
| An edit, undo, redo, side flip or Construct | `Dirty` noted, as today; `spread_readers`, `anchors_touching` and `beside_nodes` name the neighbors |
| The trial itself | noted after it is applied, noted again when it is taken back, on every way out, T-8334's stop included |
| Ground, roads, water; load, new game | `priced`; a new mask, a load and a new game build all whole, as today |
| A sketch standing on the network (planned moves, `try_with_planned_view`) | nothing notes it, so no kept price is read: the whole sum, as now |

## Steps
1. **costs.rs.** `tally(item, known)`: with `known`, a node's parts come from it, else from `node_cost_parts` (the same formulas `tally` writes out today, which then go). Same order of adding, so the same bits. `Scan::TotalCost` is noted only without `known`.
2. **kept.rs.** `NodeK` keeps the parts. `CostReader` gets `node_parts(n)`.
3. **history.rs.** `trial_light` and `trial_with_bill` take an optional reader: `before` ahead of the trial, `after`'s note and sync once applied, `rollback` once taken back, then `before` again, as `trial_cost` does. The two sums ask the reader for the node parts. `partial_cost` stays for track.
4. **A sketch counter** on `TrackWorld`, up in `sketch*`, down in `unsketch`. The helper that makes the reader for a trial gives none while it is above 0. If a path is missed, the answer is slow, never wrong.
5. **Callers.** stations.rs (`attempt_with`, 1803), money.rs `batch_quote`, crossings.rs, upgrades.rs, edits.rs:1373, move_plan.rs 567 and 591 pass the reader. onetrack.rs 35 and 39, move_plan.rs 263 and 332 and draw.rs 307 read only whether it is allowed: `trial_check`. It applies and checks through the same `apply_checked`.
Left out: the two whole sums in links.rs 324 and 342, made on a sketched network when a Construct moves crossovers at a station; row 22 (ground blocks; net/edit.rs is changed in stack86 and stack87) and row 23 (only with the breakdown open). None has a measured cost.

## How it is shown to hold
- In the test build every sum made with `known` is made again without, and the two must be equal to the bit, with the same bill rows (`commit_with` does this for edits already).
- `?patch=check` runs `kept_check` at each state: after a hover, a price or a refused trial it must stay silent.

## What could break, as a player would see it
- **Construct charges something other than the button said.** The quote equal to the charge (T-5441, T-6788): those tests stay as they are.
- **A wrong price after a called off question**, if a way out forgets `rollback`. Test each of T-8334's stops.
- **A wrong price for a passing loop or a widened platform**, whose price depends on what is beside it.

## Tests
kept_tests.rs, beside `t7738_kept_pricing_and_money_refusal`, each with `TotalCost` 0 and `kept_check` empty after: a station preview at a joint and on empty land; one refused; one beside a passing loop; add-track priced and refused; the quote with a planned move, a held platform side and a crossover; the quote called off at each look; the same question twice gives the same bits; then Construct charges the quote.

## Done when
edit-work, `big` and `typical`: `station-hover`, `beside-hover` and `blueprint-quote` ask `pieces_near_within` only for stations near the edit (now 673M instructions a step for all of them), and no other step does more. A line in edit-work fails a hover step that calls `station_price` more often than it has stations near.
Docs: architecture.md, the paragraph "Player edits charge from these kept sums": questions do too. Commands: the Rust tests by name, `agent_cargo.py wasm`, `node trainworld/checks/edit-work.mjs <tree>`, `npm run check --prefix trainworld/app`. Opus, 3-4 h.

## After the check (this wins over the steps)

**One rule for putting the kept prices back.** Every reader of `Kept` brings it up to date first (`kept_now`, or the reader's `before`). So a trial that `after` may have seen only notes what it touched, once it is taken back, and the next reader reads those records again. A stopped question does no more work than that note.

| Way out of a question | What stands then | What puts the kept prices back |
|---|---|---|
| Called off before it starts (`begin_quote`; the look after `settle_owed_here`) | nothing applied | nothing to do |
| Called off after the sum before (first look in `commit_with`) | nothing applied; `before` read the real network | nothing to do |
| Refused by `apply_checked`, in either trial | taken back inside it, `after` not run | nothing to do |
| Called off after the apply (second look) | `roll_back` ran, `after` not run | nothing to do |
| Called off in or after the services (`settle.rs`, third look: `unpriced`) | the trial, until `restore` | the note |
| Called off during or after the sum after (`off`) | the trial, and `Kept` holds its prices | the note |
| Priced to the end | the same | the note |
| `restore` itself refused (either of the three above) | the trial stays on the network, as today | the note, made whether or not `restore` succeeded: `Kept` then reads what stands |
| `trial_light`, track (`use_partial`) | rolled back | `after` and `rollback` are not called, so a track hover costs what it does now |
| `trial_light`, whole sum | rolled back | the note, then `before`, since its sum before is made after the rollback |

- **The note** in `trial_with_bill` stands in the one closure all of these pass, right after `restore`, and takes `r.dirty` (`unpriced` carries it too). After `put_back` and before `retime`, `note_changed` gets the trial's lines (`dirty.lines` and those in `timing_held`): `after` read them without their timing, and `put_back` names no line. No `before` follows there.
- **What stands without a note**: `TrackWorld` counts it, and the one helper on `TrackApi` that makes a trial's reader gives none while the count is above 0, a plan is on (`plans_on`, no longer test only) or a dry run is open (`self.dry`: its edits stay applied until its end, which the check didn't name). The count goes up as a public `sketch*` returns Ok or `keep_trial` keeps its first edit, down in `unsketch` and `roll_back_kept`. `sketch_cuts` and `sketch_spread` take their own tries back with the raw call, so it can't go below 0. tests/util.rs:110 lays an old save's piece for good: the raw call too. In the test build `commit_edit` and `trial_cost` assert the count is 0, so a missed `unsketch` shows as a failing test.
- **Callers**: `trial_drawn` (draw.rs:663) passes the reader. draw.rs:774 uses no price and runs on a sketch: `trial_check`.
- **Tests**: extend `kept_money_is_what_a_whole_rebuild_gives_after_each_edit` and T-8334's loop in stop_edit_tests.rs, which stops a question after 0, 1, 2... looks until one runs through. For `blueprint_quote`, at each stop: `kept_check` empty, the same quote asked again gives the same bits, and Construct charges it. Assert `TotalCost` 0, and that `scans::count("kept.nodes", ..)` doesn't grow with stations added far away. None for a refused `restore`: it applies without checks, so it isn't expected, and the note covers it.
- **No line in edit-work**: it counts instructions, not calls. Judge `station-hover`, `beside-hover`, `blueprint-quote` and `open-hover` by instructions against master, `--saves typical` first, then `--saves big`.

Turned down: a `before` at the end of `trial_with_bill` (point 3). The order it warns of is real, but with the note alone nothing is read before `retime`, and a stopped question stays short. Turned down: one counter in place of `plans_on`. `roll_back`'s own test reads `plans_on` to know whether the lines' flags can be checked, and sketches on the same number would switch that check off.

## Production files

- `trainworld/sim/src/track/net/costs.rs`
- `trainworld/sim/src/track/world/history.rs`
- `trainworld/sim/src/track/world/reroute.rs`
- `trainworld/sim/src/track/world/load.rs`
- `trainworld/sim/src/track/world.rs`
- `trainworld/sim/src/track/wasm/kept.rs`
- `trainworld/sim/src/track/wasm/kept_tests.rs`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs`
- `trainworld/sim/src/track/wasm/tests/util.rs`
- `trainworld/sim/src/track/wasm/stations.rs`
- `trainworld/sim/src/track/wasm/money.rs`
- `trainworld/sim/src/track/wasm/crossings.rs`
- `trainworld/sim/src/track/wasm/upgrades.rs`
- `trainworld/sim/src/track/wasm/edits.rs`
- `trainworld/sim/src/track/wasm/move_plan.rs`
- `trainworld/sim/src/track/wasm/onetrack.rs`
- `trainworld/sim/src/track/wasm/draw.rs`
- `trainworld/docs/architecture.md`
