# T-8353 plan: remove what today's planned track change left unused

Read from master 031b352c6 on 12-29; nothing was built or run. Source: notes/code-health-2026-12-29-track.md, finding 3.

**Worth doing**, but small: about 13 lines, where the finding said 20. It removes one of three names for "how are a station's
tracks pushed apart", gives a file at 1,992 of 2,000 lines a little room, and saves one curve fit per cable piece on every
snapshot. Best landed together with T-8354, tested once.

**The rule afterwards:** `Network::station_spread` answers what is laid, `Network::planned_spread` what Construct will lay,
and nothing takes a `planned` flag to choose between them. A laid piece's curves are read from `Network::edge_pieces`,
never fitted again.

## Claims checked

- `station_spread_as` (net/spread.rs:632) has no production caller, only a test (wasm/spread_tests.rs:120): right.
- `planned_spreads(.., planned)` (wasm/move_plan.rs:784) has one caller and it passes `false`: right.
- `cable_towers` (wasm/snapshot.rs:288) fits again what is stored: right. `derive` stores `fit_line(edge_line(e)).pieces`
  for every live piece, and `fit_line` starts with `fit_shape` of the same vertices, so the list is the same value for value.
- "Point the test at `planned_spread(m).1`": **not as it stands.** The test runs twice, and the second time the station has
  no plan. There `station_spread_as` answers `station_spread`, a stored read, and `planned_spread` would compute it anew.

## Steps

1. net/spread.rs: delete `station_spread_as` with its comment.
2. net.rs, comment on `face_plan`: name `Network::planned_spread` instead.
3. wasm/spread_tests.rs, `t6566_island_on_built_double_holds_until_construct`, closure `lengthened`: take
   `if build_piece { planned_spread(m).1 } else { station_spread(m) }`, which is what the deleted function did (the assert
   above it says the station is planned exactly when `build_piece`).
4. wasm/move_plan.rs: drop `planned: bool` from `planned_spreads`, its `if`, and the `false` at the call in
   `move_plan_rows`. The `compute_station_spread(n, SpreadAsk::default())` branch stays, and `move_plan_rows` itself stays
   until T-8183 part 2.
5. wasm/snapshot.rs: `turns_of(pieces: &[geom::Piece])`, called with `n.edge_pieces(e)`.

Production lines: net/spread.rs 1,992 -> 1,983, wasm/move_plan.rs 818 -> 814, the others unchanged.

## What must stay the same

Everything: no figure, save, price or drawing changes, and no expected result. Existing tests that show it:
`t7883_cabins_go_round_at_both_ends` (towers), `t6566_island_on_built_double_holds_until_construct` (planned sides),
`t4864_reshape_built_curve_overlay_undo_discard_and_construct` (planned moves). No new test.

- Command: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, which picks the changed modules' tests. No game
  run and no `wasm` build, since the WASM interface doesn't change.
- Docs: none; no doc names these functions.
- Player: notices nothing, so no changelog line and no strings.
- About 10 minutes. Astra.
- Waits for nothing. t8334 changes another function of move_plan.rs (`move_plan_group_cost`) and other tests in
  spread_tests.rs, t7911c changes net.rs near its end; each merges by itself. No other open tree touches these files.

## Production files

- `trainworld/sim/src/track/net/spread.rs`
- `trainworld/sim/src/track/net.rs`
- `trainworld/sim/src/track/wasm/move_plan.rs`
- `trainworld/sim/src/track/wasm/snapshot.rs`
