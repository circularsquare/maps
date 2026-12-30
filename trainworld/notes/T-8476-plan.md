# T-8476: a station on other tracks doesn't stop trains turning back

**Call made mid-build, 12-30 16:52 (orchestrator, to t8476):** The West refusal is the test's setup, found by the track lead. In `manual()`, replace `a.set_auto_crossovers(false);` with `auto_off(&mut a);` (wasm/tests/util.rs, beside `draw_xo`; import it from there). In Rust tests `set_auto_crossovers(false)` leaves auto turnbacks on, so a fourth crossover was laid beside East at 308 to 366 m and West had to push it aside. In the game the setting turns both off.  Nothing else in the scene, and nothing the test expects, changes. The track lead ran the setup on master's WASM: all placements and Construct succeed with both off.  Then finish: the regression by filter, the plan's remaining checks (notes/T-8476-plan.md), the gates, and report done. The cores are full: one run at a time. `held-saves.mjs` is run at the landing, not by you.

**Answer to the builder, 12-30:** `t8476_turn_beside_another_pair` can't place West because `set_auto_crossovers(false)` leaves `auto_turnbacks` on in Rust tests, so the line lays a fourth crossover at 308 to 366 m, under West's platform. Use `auto_off(&mut a)` in `manual()`. Expectations stay.

Track lead, 2026-12-30, from Anita's Mumbai save. **Second version, 15:30, after `T-8476-check.md`:** all its points are taken in; what changed is listed at the end. Read and replayed on her save; the fix itself is not built or tried. In the next update, no hotfix (hers 12-30: "next update").

## Her words and what happens

"this fairly simple situation where i have a quad track and want to run on a line on the eastern two tracks, it's unable to turn the trains at the last station. i tried building a manual crossover and after that it also didnt work."

Quad laid ABAB, 300 m platforms, the track ends 3 m past them. Kalbadevi (24) is on slots 2 and 3, Khadak (25) on slots 0 and 1, both at 153 m on piece 0. Line 2 ends at Kalbadevi: "can't turn back", with her own crossover built too. With Khadak removed it works.
The other station need not be at the same spot. On a fresh quad (`artifacts/trainworld/scratch/track-lead/mumbai/scratch_quad.mjs`), the line's last stop on the east pair at 153 m:

| West station at | Built after the line's | Built before it |
|---|---|---|
| 153 m, same spot | can't turn back | works |
| 203 m and 303 m | can't turn back | can't turn back |
| 700 m | works | works |

It is in the live game (0.5.2.1 has this code word for word; run on a build of 12-26) and dates from T-5415 (12-03). With the west station at 700 m, 3, 10 and 18 km the line's figures are the same as without it.

## The rule

**A station without a platform on a track is no station at all for that track** (R14: each platform serves the tracks it touches). No exception and no distance cap. R121 keeps its words.

## The change

1. `stubturn.rs` `at_station(p)`: also asks that `stop_point` finds a platform for `p`'s side and track (what `stub_end` works out as `stops`). `starts_anew` and `wasm/reach.rs` read it, so the run rule follows; without that the way out of Kalbadevi is refused at Khadak (`Owes`).
2. `stub_end(p)`: the station branch is entered only where the station serves the track. Any other node, a station on other tracks included, falls through to today's last lines (`let end = self.turn_end(n); (end, !end || self.port_count(n) != 1)`), so a track end there keeps its turn.
3. The walk (`if self.platform_len(n) > 0 { stations.push(..) }`): push `Passed::Station` only for a station that serves the track. An unbuilt station on other tracks marks nothing, so running lines keep their turn (R33).
4. `net/propose.rs` `build_cands`: `bounded(n)` counts a station only if it has a platform on `t1` or `t2` (`slot_has_platform`), so it moves inside the `t2` loop. Today the stretch between two stations at one spot has no length and both ends count, so `room` is 0 and no crossover is proposed. With one end not counted, `corridor_run` gives the room, and `turn_has_spot` still asks for a real spot.
5. `net/paths.rs` `stub_reach` and `stations_between`: a walk now goes past more stations, so the search back must too. A built station counts only if **every** track of the piece it is reached over has a platform there (`slot_has_platform(.., built_only: true)` for each slot): then any walk on that piece ends at it. Else it counts as none. This only ever takes in more. The assert in `derive.rs` (stored turns against compiled ones) is the check that it is enough.
6. The file's header: "the first station (R where the track has a platform)" becomes the first station with a platform on the track; `stub_reach`'s comment likewise.

Left alone: `far_cand` stops at a node station on any track. Only old saves have node stations (none is built since 12-18), and stopping there only withholds a proposal. `turn_has_spot`, `xo_room` and `anchor_obstacle` already ask which slots a station is on. `turn_point` is right as it is: `platform_turn` asks for the track.

## Tests

One Rust test in `wasm/stubturn_tests.rs`, named on row R121's test column (no other change to that row): a quad laid the game's way, 300 m platforms, the line's last stop 3 m from the track's end.
- (a) West station at the same spot, at +50 m and at +150 m, each built before and after the line's: with automatic crossovers on and none built, a round trip and the same number of planned crossovers as without the west station. If the +150 m case plans none for lack of a spot within `THROAT_MAX_M`, stop and report the metres.
- (b) The same spot, one crossover per pair built first, automatic crossovers off: a round trip.
- (c) West station still a blueprint, the line running: it keeps its turn, before and after Construct.
- (d) Still refused: a station with platforms on the line's own tracks between the crossover and the last stop ends the walk.
- (e) Edits: with two west stations between the crossover and the line's stop, move or delete the stop, then the crossover; `derive.rs`'s assert must hold.

Then in the tree: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `agent_cargo.py wasm`, and `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big` before the report.
Her save, optional: copy `mumbai/khadak.mjs` and `term1229/open.mjs` from `artifacts/trainworld/scratch/track-lead/` into the tree's own scratch folder, fix the import, and run with `WASM=<tree's track WASM folder>`; "removed nothing" must give no issue in all four rows.
`node trainworld/checks/held-saves.mjs --new <tree's track WASM folder>` doesn't start by itself for this file, so it is run by name, once, about 10 minutes: the orchestrator's, at landing. The same command with `--new trainworld/app/src/wasm/track` gives master's result. Only failures master doesn't have count.

## Stop and report

- A running line that loses its way, gets longer or loses trains: the line and the station. (A train that ran against a track's way past a station on other tracks started anew there; now it doesn't.)
- Edit work over 1% more on either save: the count, and how many pieces `stub_reach` returns before and after. Don't add a cap; the answer comes from me.

Changelog: one item (trains turn back at a station on two of four tracks when another station is near it on the other two). No string or wiki.
Astra or Opus. Before T-8371 L1.

## Changed from the first version

The 450 m cap past such a station is dropped: with two stations at one spot over 450 m out, it made the building order decide, and an unbuilt station could take a running line's turn. New: `build_cands`, `stub_reach`, the fall through to `turn_end`, tests (c) to (e), and commands a worker may run.

## Settled after the second check (12-30, orchestrator)
- **First step: count `stub_reach`'s pieces** on the typical and the big save, before and after its change alone. If edit work grows over 1%, keep the reach per track
  (a station still stops the tracks it serves) instead of dropping stations as a bound, and count again. Still over 1%: stop and report.
- Pass the reached piece `p`, not `e`, in the loop branch, and keep the `station_built(m)` guard beside the platform question.
- `khadak.mjs`: set the WASM folder inside your scratch copy of `open.mjs`; no environment prefix.
