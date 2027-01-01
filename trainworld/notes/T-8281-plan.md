# T-8280 and T-8281: Construct leaves a running line a way to turn wherever a crossover fits

**Small** (about 25 lines of code and one test). **Safe for 0.6 by 15:00 on January 1** if it is built and reviewed by about noon: it changes only the moment of Construct and its
price, and no line on load. T-8280 happens on master. T-8281 is still only read in code. Trial run 1-1 on df6d69d3f; `links.rs` and the relay code are unchanged on master since.

**What a player sees (T-8280, run).** Auto-build crossovers is on. A line runs between First and Second. The player places a station near each end, then constructs the near one.
There is room for a crossover at the near end and none at the far end. The near station costs $48.0M, and the line stops. Without the far station the same
click costs $68.1M, brings the near crossover, and the line keeps running. The far station isn't even constructed, and nothing on screen connects the two.

**The cause.**
- `needed_crossovers` (`wasm/turns.rs:1574`) looks for one whole round trip that passes nothing planned. With no room at the far end there is none, so it returns nothing for either end.
- Placed near end first: its waiting crossover is there until Done, then `finalize_line_crossovers` (`wasm/crossovers.rs:1104`) sweeps it as unneeded, for the same reason.
- Placed far end first: the near crossover is never laid (`relay_broken`, `wasm/turns.rs:1371`, asks the whole trip too).
- `crossovers_brought` (`wasm/links.rs:274`) then has nothing to bring. Construct never looks at whether the line can still run.

**The rule.** Construct looks at the network it leaves. Each running line whose turn it takes away gets the crossover it then needs, in the same edit and the same price, where
one fits. A crossover is brought, and charged, only if the line can run with it. Where none fits the line stops, as today (Anita's "breaks when you construct the station").

**The change, all in `wasm/links.rs`.**
1. One helper: does line `l` have a way round on built track alone? (`CycleInput::line(net, l, View::AsBuilt)`, `route_cycle`, and not `past`.) Not `runs_join`: after the sketch it
   still reads false for a line that the brought crossover saves.
2. T-8280, in `construct_batch` after `sketch_act`: with Auto-build crossovers on, every running line from `turned_past` that fails the helper goes into `lines` as
   `Relay { built: true, running: true }`. `relay_broken` already lays, prices and takes back a set that doesn't help; it does this today for a crossover a platform replaces.
3. T-8281, in `crossovers_brought`: after planning `more`, a line that still fails the helper has that plan taken back, and its crossovers are not brought.

**Tried (run):** step 2 in both orders: $68.1M quoted and paid, the near crossover built, the line runs. Near station alone, and a far end with room: same price and result as
today, no second crossover. Patch with the trial and the scenes: `artifacts/trainworld/tree-patches/2027-01-01/t8281p-0030` (its step 2 uses `runs_join`; use the helper).

**T-8281.** Four tracks, Auto-build off, two drawn crossovers; Construct brings both, and the one nearer the station blocks the turn at the other. By reading it needs over 450 m
between them (`stub_walk`, `stubturn.rs:585`). My scene didn't show it: its line never ran, so nothing was tested. The line stops with or without the crossover; the player loses only its
price. Try that scene once, with a line that runs first. If it shows the fault, keep step 3 and its case. If it doesn't, leave step 3 out and close T-8281.

**First read, before coding:**
- A line whose crossovers wait because they'd bring a move that is switched off (`moves_brought`, `g.off`) must be left out of step 2 too, or it gets a built crossover on moved track.
- R63: a crossover the player removed isn't laid again there. `lay_line` asks `on_dropped` (`wasm/turns.rs:381`); the test proves it for this path.
- `build_ground` (`wasm/world_data.rs:276`) lists what Construct touches from `sketch_act` alone. See whether it must list the laid crossover too; the replaced ones aren't listed today.

**Cases:** near then far, Done, near constructed; far then near; both constructed at once (no room at the far end: the line stops, no crossover is charged); Auto-build off (as today);
the near crossover removed by the player (line stops, none laid); quote equals charge; one undo takes back station, crossover and money.

**Tests:** one, in `wasm/tram_tests.rs` beside `t7319_no_room_past_blueprint_station`, with those cases on the trial's scene. These must pass unchanged: that test, `t7319_both_ends_*`,
`t7319_construct_station_alone_*`, `t7002_no_room_*`, `t7487_*`, `t8078_*`. No changed expected results are approved.

**Checks:** module tests, `check`, WASM, gates. `edit-work.mjs <tree> --saves typical`, then `big`: the Construct price asks one route more per line whose turn is passed. The full Rust
run and held saves are the landing's. Opus reviews it before it lands.

**Rules and old saves.** No rule row's text changes: D1 lays a crossover where a line has no round trip without it, and R33 stays true. Add the test to R33. One sentence in
`docs/track-and-service.md:2162` ("Construct brings only the crossovers a running line has no way round without") gets "and lays one where none is planned". No line moves or stops
when a save opens. Player text: none. Changelog: one item, "Constructing a station near one end of a line no longer stops it when there's no room for a crossover at the other end".

**Not done:** showing the near crossover as a blueprint before Construct. That needs the route search to count each end by itself, which changes every search (T-7338). The price shows it.

## Production files
- `trainworld/sim/src/track/wasm/links.rs`
- `trainworld/sim/src/track/wasm/world_data.rs`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/track-rules.md`
- `trainworld/changelog/next.json`
