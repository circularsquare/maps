# Cable cars stage 5: trips (plan, 12-28)

**Call made mid-build, 12-28 15:46 (orchestrator, to t8151):** Neon's review has one finding, a doc word: docs/demand-kernel.md:216 still says DemandNetwork.ferry, it is DemandNetwork.kind now (C:\Users\anita\projects\maps\artifacts\trainworld\review\t8151-T-8151-code-written-20261228154302845933-neon.md). Fix it, then finish: this tree's WASM, typecheck, the filtered Rust tests of the files you changed, the app tests of the worker files, gates. Then the proof: (1) the typical save through the riders tool (demand_mem with the save's own network, as T-8043 left it, notes/T-8043.md has the command): 9,642,124 rail trips a day on master and the same to the last digit here; a different total means stop and report by line. (2) T-7883's Central Park cable line (3 stops, 0.8 km; notes/T-7883 files say where the scene is), rides a day before and after. The 34,700 before was already thought too many, so say what a cabin line that short is now capped by. Run (1) and (2) side by side only if the core ledger has room, 2 to 4 cores in all. If (2) needs a game you can't start, leave it and name it. Fate: done when all is green.

**Call made mid-build, 12-28 15:48 (orchestrator, answering t8151's question 1):** Yes, both are fine. Typical: your tree's figures --player typical --rounds 3 against 9,642,124 and the T-8043 per-line CSV; any line that differs, stop and report it. Park: the same scene twice, once packed as Bus (check first that Bus gives exactly what master did for a cabin line: least wait, crowding, ride weight, boarding cost; name any part that differs), then as Cable. Same rounds and seed for both. Take the probe out afterwards and say so in the report. Question: "T-8151 proof. Master is outside my writable tree. I propose comparing figures --player typical --rounds 3 here to the supplied master 9642124 and the T-8043 per-line CSV, and replaying the exact recovered Park scene twice in my tree with only its packed kind set to Bus in the first probe (the old classification), then unchanged Cable. This gives direct daily boardings where T-7883 had only an upkeep estimate. Is this acceptable, or do you have a master run or another preferred approach?"

**Call made mid-build, 12-28 16:09 (orchestrator, to t8151):** A landing is short of cores. Let the run you are in finish, then start no new Rust build, figures run or game until about 16:25; do the reading, notes and report text meanwhile. Your proof is still wanted after that.

**Call made mid-build, 12-28 16:10 (orchestrator, to t8151):** Good stop, and it is settled: 0.016 boardings a day at most, with the total equal, comes from the older reference (before water masks), not from your change. The landing compares all 50 lines with the same tool on both sides, so you need no new baseline; I ask it to name any line that moves by more than 0.01 a day. Left for you: the approved Central Park comparison (the scene packed as Bus as master did, then as Cable), starting no build or run before 16:25, as a landing needs the cores. Then file the report with both rides a day, what a line that short is now capped by, and Fate: done.

T-8151, stage 5 of notes/T-7883-track-design.md. Written by the new modes' planning session. Checked 12-28
(notes/T-7883-trips-check.md, simplest, PASS WITH FIXES; the fixes are folded in here).

## What is wrong today

The trip model works out what a line is from how many riders its vehicle holds: `Network::bus_line` (sim/src/demand/network.rs)
takes anything with 120 or fewer at crush (the largest bus) for a bus. A cabin holds 10, so a cable car gets the bus's rules:

| Rule | A cable car today | After this |
|---|---|---|
| Least wait counted | 2 min, as a bus | half the headway: 6 s at a cabin every 12 s |
| A minute aboard | counts 1.1 | counts 1 |
| Crowding starts at | 85% of the rated load | 70%, as a train |
| Boarding and leaving | nothing | nothing (kept, now on purpose) |
| Stations each cell walks to | a station with only a cable has no train line in `LineSlots` | as a train's station |

On a 7 minute ride the first two are 2.6 perceived minutes of about 9.

Taking the cabin out of `bus_line` alone would make it pay a train's 2 + 2 minutes, since `stairs_line` is "neither a bus nor a
ferry". The ferry flag can't be borrowed whole either: it also gives fans on the page's side (`set_ferry`).

## The rule

**The game tells the trip model what each line is; nothing guesses it from the vehicle's size.** One kind per line: train, tram,
bus, ferry or cable car. It takes the place of the two flags there are now (`NetIn.tram`, `NetIn.ferry`) and of the size guess,
so this adds no third flag, and a later small vehicle can't fall into the same hole.

- Buses: what `bus_line` answers for buses, BRT, trams, trains and ferries stays exactly as it is. **No figure of an existing
  line moves.**
- Cable: no boarding cost. My pick, as in the 11-27 design (notes/T-4334.md 3.4) and as ferries: you walk in at ground level.
- No fans (Anita's, 11-27: cable cars have none). `set_ferry` keeps meaning ferries only.
- Crowding as a train's, by the cabin's riders (6.7 rated, 10 at crush). Everyone in a real cabin sits, so this is a little
  harsh; it starts at 1,400 riders an hour each way, which few cables reach.
- Change between lines: the fixed 2 minutes, as any.

**Room.** A cabin every 12 s is 300 an hour: 2,000 riders an hour each way rated, 3,000 at crush. 11,000 trips a day is 5,500
each way; even with a sixth of them in the busiest hour that is about 920, below where crowding starts.

## Build

1. **sim, `network.rs`**: `enum LineKind { Train = 0, Tram = 1, Bus = 2, Ferry = 3, Cable = 4 }` with `from_code`. `Network.line_kind:
   Vec<LineKind>` replaces `line_pier` (empty: all trains). `bus_line(l)` is "kind is Bus"; the size test and the bus-only-stop
   test both go (a bus-only stop is only ever served by buses, and their lines are now marked). `stairs_line(l)` is "kind is Train
   or Tram": what pays the boarding cost, and what can share a track's even spacing (`build_graph`), which a cable's single line
   never needs.
2. **sim, `api/service.rs`**: `NetIn.kind: Vec<u8>` replaces `tram` and `ferry`. `check` refuses a wrong length, an unknown
   code, and a stop with a stretch of bus route on a line that isn't marked a bus (without the mark it would quietly count as a train).
   `Service.kind` replaces `pier` and is compared where `pier` was; `tram_stops` reads kind Tram. `api/pass.rs` passes it on.
3. **sim, the tools** (as T-8043 leaves them): `GameNet::from_json` in network.rs takes `kind` in place of `tram` and `ferry`, and its test
   `every_input_is_taken_or_refused` follows. In `bin/demand_mem.rs` the ferry list for `set_ferry` is worked out from the kinds (empty with no
   ferry). `bin/frontier.rs` passes Bus for a bus, which it left to the size, and Tram where it sets `tram`. `bin/calib.rs` has only trains.
   `checks/figure-net.mjs` passes on whatever the game packs: no change.
4. **App**: `SnapshotLine.cable?: true` (protocolDemand.ts), set in `clockDemand.ts` beside `tram` where the line's type is `"cabin"`, carried in
   `demandClientCores.ts`, and in `demandCache.ts`'s key only when set, so **no stored day of an existing game goes stale**. In
   `demandPack.ts` one function gives a line's kind (ferry, else bus by its `catches`, else tram, else cable, else train) and the
   net gets `kind: Uint8Array` when any is not a train. `demandProtocol.ts`, `SLICED` and `optParts` in `demandClusters.ts`, and `netIn` in
   `demandWorkerTools.ts` follow. `set_ferry` gets 1 where the kind is ferry.
5. **`checks/t3903-view-fields.mjs`**: `kind` in place of `ferry` and `tram`. Run it on master first and give both results.
6. **Docs**: demand-kernel.md ("A bus line", Ferries), demand-mode.md (boarding cost: "never on a bus, ferry or cable car"),
   track-and-service.md ("Demand tells a bus line by its vehicle holding no more than the largest bus") and the comment saying so in `sim/src/track/bus.rs`. The wiki is
   stage 6's.

Sim and app change together: `NetIn`'s fields are read by name, so build the WASM before the app's typecheck.

## Player text

None. No changelog item of its own: it comes with cable cars.

## Tests

- Changed setups, no changed expected results: the kernel tests that made a bus by `line_crush` or `st_bus`
  (`kernel/tests.rs`, about eight places) also set the kind; those with `line_pier` or `NetIn { tram }` move to the kind. `a_short_bus_between_two_train_stations_is_a_bus`
  keeps its point: the kind marks it, with no bus-only stop. **If any expected number moves, stop and ask.**
- One new kernel test: a line of 10-rider cabins every 12 s. It isn't a bus line; its trip costs the same with the boarding
  cost on and off; its wait is 0.1 minutes; its ride weighs 1; 920 riders an hour each way leave its crowding factor at 1 and
  leave nobody behind. The same line marked Train pays 4 more minutes.
- Other setups that move to the kind: `api/tram_tests.rs` (its bus case needs Bus; the wrong-length error's words change from "tram lines" to the new
  name, the one expected text that does), `api/bus_tests.rs` (without the kind it would quietly become a train), `api/tests.rs` (also reads
  `svc.pier`), `intercity/tests.rs`.
- Unknown code, wrong length and a bus stretch on a line that is no bus are refused.
- The new test's comment cites demand-kernel.md "Access and station-to-station times" and "Loading and crowding", and demand-mode.md "The boarding cost".

## Budget and size

Trip figures, sim: Rust tests, no figure diff (the landing runs it: expect zero on the player saves, which have no cable). App
logic: typecheck and one game run with a cable of 3 stations in a dense place, its line's riders above zero and the trip explorer
showing no "boarding" on its trips. Stop after two runs that don't show it and report. About 200 lines, half of them test setups; 60 to 90 minutes, Sonnet. After stage 4 (T-7883), which has to
let a player build one, and after T-8043. It must not run beside another task in sim/src/demand.

## Done when

A cable trip waits seconds, pays no boarding minutes and has no fans; every other line's figures are the same to the bit; and no
code tells a line's kind from its vehicle's size.

## Production files

- `trainworld/sim/src/demand/network.rs#LineKind#Network#bus_line#stairs_line#GameNet`
- `trainworld/sim/src/demand/api/service.rs#NetIn#Service#tram_stops`
- `trainworld/sim/src/demand/api/pass.rs#*`
- `trainworld/sim/src/demand/mem.rs#*`
- `trainworld/sim/src/bin/demand_mem.rs#main`
- `trainworld/sim/src/bin/frontier.rs#*`
- `trainworld/app/src/workers/protocolDemand.ts#SnapshotLine`
- `trainworld/app/src/workers/clockDemand.ts#*`
- `trainworld/app/src/workers/demandClientCores.ts#*`
- `trainworld/app/src/workers/demandCache.ts#*`
- `trainworld/app/src/workers/demandPack.ts#*`
- `trainworld/app/src/workers/demandProtocol.ts#DemandNetwork`
- `trainworld/app/src/workers/demandClusters.ts#SLICED#optParts`
- `trainworld/app/src/workers/demandWorkerTools.ts#*`
- `trainworld/checks/t3903-view-fields.mjs`
- `trainworld/sim/src/track/bus.rs#*`
- `trainworld/docs/demand-kernel.md`
- `trainworld/docs/demand-mode.md`
- `trainworld/docs/track-and-service.md`
