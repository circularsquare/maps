# T-8591: waypoints keep their place when a crossover cuts the track

Checked: pass with fixes (`T-8591-check.md`), all worked in.

Plan, 2026-12-31, by the track lead. [R] = read in the code of tree `t8583`, [T] = tried on WASM: master's of 12-31 19:06 and that tree's of 19:15. Rust paths are under `trainworld/sim/src/track/`. Scripts: `artifacts/trainworld/scratch/track-lead/t8589/` (`two_wps.mjs`, `c91o.mjs`, `c91q.mjs`, each with its `.txt`).

**It is worse than filed, so I would make it P2.** With automatic crossovers off it stops a running line on an ordinary click, with one waypoint.

## 1. What happens today [T]

**One waypoint, automatic crossovers off.** Quad track, West, Mid, East, the line on the outer pair, a waypoint between Mid and East. Then another platform is clicked at Mid:

| Waypoint | The click |
|---|---|
| none | offers the crossovers, the line keeps running |
| before Mid, at 2000 | the same |
| **past Mid, at 3500 or 4000** | **no offer, and the running line stops** |
| before Mid, at 2800, going the other way | offers them; once taken **the waypoint has moved 787 m**, to 2013 |

The same on master and on T-8583's tree.

**Two waypoints past West, automatic on** (the task's report). 150 m then 500 m out: with both on the track trains leave by, the first jumps to the track's end (928 s); with the first on that track and the second on the other, the line stops. At East all eight are right, because there the cut leaves the nearer waypoint on its piece.

## 2. The cause [R]

A crossover cuts a piece of track in two. What lies past the cut is then on a new piece, measured from the cut. Lines already stored are carried across by the cut itself. An edit that is still being tried holds its own copy of the line, and `build_pending_line` (`wasm/crossovers.rs`) puts it right in three different ways:

| The edit | Its waypoints after a cut |
|---|---|
| a stop or platform (`Line`) | not carried at all |
| a waypoint (`Via`) | only the clicked one, found again by its place on the map |
| a shorter way offered (`Detour`) | all, each found again by looking at every piece in the world |

A fourth does it right: `CycleInput::past_splits` (`net/cycle.rs`), which the search for crossovers uses. So the search finds a trip, and the line built for it then has its waypoint on the wrong piece.

## 3. The rule and the build

**A waypoint stays on its spot of track, whatever piece that is after a cut** (R25). A line that is stored is carried by the cut itself, so it is read again; for a line still being tried, one function says where a spot is after the cuts of an edit. No row added, removed or reworded.

1. `after_splits(ops: &[Op], piece: u32, s: f64) -> (u32, f64)`, new, in `vias.rs`: for each `Op::Split` in order, a spot on its `edge` at or past its `s` goes to `new_edge`, measured from the cut. The body of today's `past_splits`, in metres.
2. `CycleInput::past_splits` calls it for its waypoints, still borrowed where nothing moves. Its tenths of a metre stay: `s` in, `s * 10` rounded out, only where the piece changed.
3. `build_pending_line`, for `Line` and `Via`: every waypoint of `data` is carried first (`Circuit::each_spot`, `laid.ops`), once, before anything reads them (`simple_split` does).
   - `Via` carries `via` the same way, to find its run. `xy` goes, with the search over the halves. `via_live` and "its run isn't empty" stay.
4. `Detour` is a line that is stored already: it keeps only its `id`, and `build_pending_line` reads `net.line_data(id)`, which the cuts on the sketch have carried. `data`, `via_xys` and the search over all pieces go. `plan_crossovers_for_edit_inner` never gets one (`check_detour_offer` lays for itself): say so in its match, or read the line there too.
5. `lay_for_via` (`wasm/vias.rs`) and `check_detour_offer` (`wasm/detour.rs`) no longer work out places on the map.

**Use `laid.ops`, not `laid.cuts`:** `cuts` holds only the candidate being laid and isn't taken back by `unlay_to`; `ops` holds all of them and is taken back [R].

Everything an edit or an offer lays goes through `lay_ops` (`lay_plan`, `lay_join`, `lay_alongside`), so its cuts are in `laid.ops` [R].

**An offer can outlive a later edit:** Construct and a few paid edits keep it (`EditMode::charged`, `clear_offer: false`). Read from the stored line, a shorter way offered before Construct stays right after it, as today. For `Line` and `Via` offers nothing changes: a piece that such an edit cut is lost to them today too. No dropping of offers here; that would take an offer away from the player.

Nothing else changes: no search, no order, no text. Edit time goes down a little, as the look at every piece in the world goes.

**Stops** need nothing: a stop is stored by its station, which a cut doesn't rename.

## 4. What the player will see

With automatic crossovers off, clicking another platform offers the crossovers, waypoint or not, and the line keeps running. Waypoints stay where they were put.

Strings: none. Changelog, one item, area track, fix: "waypoints stay where you put them when a crossover is added, and a line with one no longer stops when another platform is picked with automatic crossovers off".

## 5. Tests

Steps in existing tests, no new `#[test]`. "Stays" is within 1 m on the map, on the same track.

- The test T-8583 puts its waypoint scenes in (`t7639`, `wasm/turns_tests.rs`), on its track without a station farther on: two waypoints past West, 150 then 500 m, the four pairs of tracks. The line runs, both stay, and no round trip is longer than the same pair clicked the other way round by more than `XO_TIE_S`.
- `waypoints_keep_their_place` (`wasm/vias_tests.rs`), on `scenes::four_track()` or stations on all four tracks as in `c91o.mjs`, automatic crossovers off: a waypoint 500 m past Mid, another platform clicked at Mid. `NeedCrossovers`, the line as it was; the offer taken: it runs, the waypoint stays. The same with the waypoint at 2800 going the other way, which moves today.
- `t5055_detour_1_5x_length_offer_accept_and_decline` (`wasm/detour_tests.rs`), one step: the same with a waypoint past the cut, the offer taken, it stays; and again with the track constructed between the offer and taking it, if the scene has any left to construct.

**Expected results that may change: none is approved.** A test that holds a line stopping or a waypoint moving after such an edit: stop and report it.

Done: the filtered tests, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` once; `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big` (a difference only in an edit that lays a crossover on a piece with a waypoint, or is offered a shorter way: name each). One game run on quad track with automatic crossovers off, a picture of the offer with the waypoint on the map.

## Deletes

`xy` and `via_xys` with the code that fills them, the search over the halves, the search over all pieces, the cut arithmetic in `past_splits`: about 55 lines for about 15.

## Production files

- `trainworld/sim/src/track/vias.rs#after_splits` (new)
- `trainworld/sim/src/track/net/cycle.rs#past_splits`
- `trainworld/sim/src/track/wasm/crossovers.rs#PendingLineEdit#build_pending_line`
- `trainworld/sim/src/track/wasm/vias.rs#lay_for_via`
- `trainworld/sim/src/track/wasm/detour.rs#check_detour_offer`
- `trainworld/sim/src/track/wasm/turns_tests.rs`, `trainworld/sim/src/track/wasm/vias_tests.rs`, `trainworld/sim/src/track/wasm/detour_tests.rs`
- `trainworld/changelog/next.json`

Builder: Astra, with an Opus review. One landing, about 45 minutes, on T-8583 (`lay_for_via` is its). It shares only `wasm/vias.rs` with T-8580, in other functions.

VERDICT: simplest
