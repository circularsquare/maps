# T-6632 plan: riders stay on where a looping train carries on

Against master 6ef8463bc (12-17). Read only: nothing was built. Sim paths are under `trainworld/sim/src/`, app paths under `trainworld/app/src/`.
Her words: 12-14 "yep they should definitely be able to stay on past the station"; 12-17 hold lifted.

**Two landings.** L1 (this id, about 80 min, Neon): trips. L2 (new id, {after:T-6632}, about 45 min, Neon): boarding. Together they are about 125 min, over one worker run. L2 should launch right after L1 lands: between the two, the boarding account still lets everyone off at an end that carries on, so on those lines the run after the end shows fewer riders aboard than demand sends.

## Model and invariant
**Which run a line's run carries on into is stored once, on the service: `LineSvc::carries_on[r]` and `LineSvc::after(r)` (T-6537, service/build.rs `rail_line`, `build_bus`, `build_ferry`). Trips and boarding read that, and nothing else decides it.**
- Invariant: riders aboard at the last stop of run r ride on into run `after(r)` exactly when `carries_on[r]`; nowhere else does a train take riders past its last stop.
- A circle is the case `carries_on = [true; 2]`, `after(r) = r`. Every circle keeps today's graph and figures to the bit, so the change moves only open lines with an end that carries on.
- Demand gets the fact as an explicit continuation per packed line and direction: the packed (line, direction) whose first stop its riders ride on into, or none. Today it is guessed in four places (the pack's `wrapS` from `line_loop() === 1`; demand/api/pass.rs `period_net` from "first stop equals last and a positive closing time"; busmerge.rs `layout` the same guess again; kernel/search.rs `Search::new` calling any line whose run 0 has a successor a circle). All four go.

### Why nothing simpler
1. **Pack a carry-on line as one longer line** (run 0 then run 1 as one stop list, a circle when both ends carry on): no Rust demand change, but the kernel keeps guessing circles from a closed stop list, and demandSums gains a second unfold beside the asymmetric one. More derived mapping, not less. Loses.
2. **Teach the kernel `carries_on` per line** (a flag, target implied): fails on asymmetric exact lines, which the pack splits into two one-way lines (`L` and `L:back`, demandPack.ts `packService`); the target is another packed line. Needs the explicit target anyway.
3. **Chosen:** one array, written by the pack from the service's fact, read by the kernel's graph build and the bus-stop fold. The existing circle machinery (no boarding at the riding-on node, the stand as its ride, the two-pass boarding account) is reused as the general case.

## What the player will see
- On a line that carries on at an end without reversing (her Line 62 and the other Helsinki ovals; T-6537 found 8 such at both ends and 9 at one end), trips that pass the end station ride through with no change: no change penalty, no second wait, no transfer fare, counted once in the line's riders.
- Trips on those lines can go up (a through ride is now cheaper than alighting and boarding again), and alightings and boardings at the end station drop.
- After L2: trains on those lines leave the end station still carrying the through riders, so crowding and train loads on the run after the end go up.
- Circles, balloons, Terminals, tail tracks and every line that turns back: unchanged to the bit.
- No new text. Changelog (L1): one `--fix` item in the trips area, "Riders stay aboard through the end of a line whose trains carry on without turning back". L2 adds none (it completes the same fix; note `--note "completes T-6632"` if the orchestrator wants it folded).

## Changes, L1 (trips)
1. **Owner read-out.** sim/src/track/wasm/lines.rs: `line_runs_on(id) -> Vec<i32>`, per run the run it carries on into (`after(r)` where `carries_on[r]`) or -1; empty for a line with no service. Beside `line_loop`.
2. **app/src/workers/clockDemand.ts** (the snapshot loop that builds `lines`): `runsOn: [number, number]` from `line_runs_on` replaces `wrapS`. The stand is the line's dwell (`close_stand` at a carried-on end), sent once as `onS = Math.max(1, dwell)`, today's `wrapS` value, so circles keep their figures to the bit. protocolDemand.ts, demandClientCores.ts (the `Service` line type and its doc), demandCache.ts (its key: `runsOn` and `onS` in place of `wrapS`).
3. **app/src/workers/demandPack.ts `packService`**: each run r of a service line has one packed slot, (line, 0)/(line, 1) for a plain line and (L, 0)/(L:back, 0) for a split one. For each run with `runsOn[r] >= 0`, the slot of run r rides on into the slot of run `runsOn[r]`, and its closing-time entry (the one `wrapS` filled: run 0's last stop, run 1's first) takes `onS`. Written into a new `DemandNetwork.on: Uint32Array`, two per packed line (direction 0, direction 1), each `2 * line + dir` or `0xFFFFFFFF`; left out when no line has one. The split no longer clears anything by hand.
4. **app/src/workers/demandClusters.ts**: `subNetwork` renumbers `on` to the view's lines (a target outside the view is none) and puts it in `opt`, so the cluster's keys see it; `reachView` keeps a continuation only where both lines are whole in the view, the rule its closing-time line already states, and keeps it as data (drop the times-zeroing special case for circles: the continuation, not the time, now says it). One helper for both, as `fareWOf` is.
5. **app/src/workers/demandWorkerTools.ts**: `p.set_runs_on(m.on ?? new Uint32Array(0))` before `set_network`, beside `set_back_stops`.
6. **sim/src/demand**: `DemandApi::set_runs_on` (api/setup.rs), stored as `on_in` (api.rs, and its line in `mem_into`), checked in `NetInputs::check` (length 2 x lines, each target a line index in range), carried by `SvcInputs` into `Service::on` (api/service.rs `build`; `same_layout` compares it: a new continuation is a new graph). The same setter on `EverydayApi` (everyday.rs, pass-through) and `IntercityApi` (intercity/exports.rs, its `on_in` in intercity/api.rs, `set_network_in` in intercity/setup.rs, the empty one in intercity/pass.rs `on`); api/readers.rs `with_weights` copies it.
7. **busmerge.rs `layout`**: `Real` gets the continuations; `next` of a direction's last folded node and `prev` of its target's first node come from them. `real_wrap` and `wrap` go.
8. **api/pass.rs `period_net`** copies `Service::on` into `kernel::Network::line_on: Vec<[u32; 2]>` (demand/network.rs, replacing `line_wrap`; mem.rs counts it). No guessing.
9. **kernel/search.rs `build_graph`**: a direction's last route node rides on to the first route node of its `line_on` target (base `s + 2 * line_off[l'] + d' * n_l'`), costing its closing-time entry as today; `rn_wrap` becomes `rn_on` (riding on at an end: nobody boards there), read by the boarding edge and `even_classes` as now. **`Search::new`**: a line is a circle for `at` only where run 0's last node rides on to its own first node; an open line that rides on into its way back is no circle there (walk bars treat it as an open line, as today).
10. **Docs:** docs/demand-kernel.md step 4 (the circle sentence becomes "where the train carries on", `Network::line_on`, `set_runs_on`); docs/demand-mode.md transfer fare ("a ride through an end where the train carries on", in place of "a circle line ridden round"); docs/demand-plain.md if it mentions circles riding on. No track-rules row.

## Changes, L2 (boarding)
1. **track/boarding.rs `simulate_day`** owns the two passes now inside `simulate_with`: each live run once (warm rerun as now), keeping what is still aboard at its last stop where `carries_on[r]`; then each run fed by a run p with `after(p) == r` runs again with p's riders joining its first stop's queue. On a circle p is r, which is today's pass exactly.
2. **`simulate_with`** becomes the single pass (today's `simulate_carry` folded in, with `carry_in` and `carry_out`); `simulate` and boarding/tests.rs `kinds_of_day_running_the_same_trains_hold_them_once` (its own two-run loop) call the line-level pass.
3. **`alight_shares`** takes two facts in place of `wrap`: run r is fed (riders arrive aboard at its first stop: the `low` estimate) and run r rides on (its last stop lets off only its share). Both from `carries_on` and `after`.
4. **Stop counts:** carry only where both runs have the account's stop count (`LineRiders::n == run_stop_count(r)` for both). A line whose runs stop at different numbers of stations keeps today's account; see Not asked for 1.
5. **Docs:** docs/track-and-service.md, the boarding account's "Each train" bullet: "On a circle (T-798)" becomes "Where the train carries on at the end (a circle's every lap)", and the riders join the first stop of the run it carries on into.

## Deletes
- L1: `wrapS` (clockDemand, demandPack's two clears, demandCache, protocol types); demandClusters' circle-only closing-time rule; `line_wrap` and its guess in `period_net`; busmerge's `real_wrap`/`wrap`; `Search::new`'s "any successor is a circle".
- L2: the `LoopKind::Circle` test in `simulate_with`; `simulate_carry` as a separate function; `wrap` in `alight_shares`.

## Readers, from a search (tests named where they need edits)
```
carries_on / after  track/service.rs:207 (owner) 451; service/build.rs:522 607 657 (writers); capacity.rs:571 692; wasm.rs:712; wasm/snapshot.rs:301
line_loop          track/wasm/lines.rs:923; app workers/clockDemand.ts:605 (goes) stateRowsParts.ts:278 stateRows.ts:427 (stay: panel's loop kind)
wrapS              workers/clockDemand.ts:605 demandPack.ts:69 76 164 demandCache.ts:122 158 demandClientCores.ts:195 protocolDemand.ts:98
closing time slot  workers/demandClusters.ts:313 (reachView) 466 (subNetwork copies times); demand/busmerge.rs:345; demand/api/pass.rs:63
line_wrap          demand/network.rs:70 301; demand/api/pass.rs:38 63; kernel/search.rs:321; demand/mem.rs:41;
                   kernel/tests.rs:22 853 911 939 1673 1735 2814 (fixtures: rename the field, same values)
rn_wrap            kernel/search.rs:265 271 316 354 384 476
circle guess       kernel/search.rs:1923 (Search::new `at`); read by walk_ban :2764-2773
rn_next walkers    everyday.rs:742 817; kernel/assign.rs:369 489; kernel/fans.rs:302; kernel/fare_zones.rs:132 248 454;
                   kernel/search.rs:916 1002 1047 1092 1192 1853 1970 2388 3080; trip.rs:562  (generic: follow any successor; no edit)
set_back_stops     demand/api/setup.rs:180; everyday.rs:2063; intercity/exports.rs:51; workers/demandWorkerTools.ts:83 (the pattern to copy)
NetInputs/SvcInputs demand/api/setup.rs:224 226; intercity/setup.rs:609 611; inits api/setup.rs:72, api/readers.rs:295, intercity/pass.rs:41
boarding wrap      track/boarding.rs:1481 1491 1514 1577-1588 1605 1638 1755; simulate_with callers boarding.rs:893 894 1558, boarding/tests.rs:175 176
stop count         track/boarding.rs:581 613 829 855 967 1210; boarding/day.rs:117 184 (run 0's count for both runs: unchanged, see L2 step 4)
```
`backOf` folding (workers/demandSums.ts:436 519 729) needs no edit: through riders are already on the right packed line.

## Edit time and derived state
- **Edit time ok.** One array of two numbers per packed line, built in the loop `packService` already runs; no scan, no new cache. The kernel graph has the same node count; a carry-on end adds one ride edge, as a circle has. L2's second pass runs only for runs fed by another (lines with a carry-on end), as circles do today.
- **Derived state:** `DemandNetwork.on` / `Service::on` / `Network::line_on` are copies of `carries_on` and `after` carried with the service snapshot, rebuilt with it on every pack. Nothing saved.

## Tests and done command
- **L1, Rust (demand/kernel/tests.rs, copy `a_circle_rides_the_short_way_through_its_first_stop`):** (a) her shape as the pack splits it: line A 0-1-2 and line A:back 2-4-0, A's end riding on into A:back. A trip from 1 to 4 rides through 2 with no boarding there (no change cost, one boarding in the strategy), and with the continuation off it changes at 2. (b) One-ended: a plain line 0-1-2 whose run 0 rides on into its own way back; nobody boards at run 0's last node, and run 1's end at 0 lets everyone off. (c) The two existing ring tests pass with only their fixture's field renamed (`line_on` pointing each direction at itself).
- **L1, Rust (demand/api/tests.rs, copy the T-3348 `set_back_stops` test at :1642):** `set_runs_on` reaches the kernel; a length mismatch is refused; same layout is false when only the continuation changes.
- **L1, game (one play.mjs run, Helsinki save `artifacts/trainworld/scratch/line62/fetched/trainsworld-helsinki-day-121 (1).save`, master and tree in the same run):** Line 62's alightings at Tatari fall below master's, and trips are calculated without page errors (the T-6515 diagnostic is master's too).
- **L2, Rust (track/boarding/tests.rs, copy `a_circle_carries_its_riders_round_through_the_first_stop`, fixture `scenes::teardrop_tail` as in wasm/balloon_tests.rs `t6537_only_the_tail_uses_a_turnaround`, whose run 0 carries on):** riders boarding run 0 and alighting on run 1 are aboard run 1's first departure from the end; nobody carried at the end that turns back; the line's riders count each once. The circle test passes unedited.
- **Stop rule:** any existing demand or boarding test whose expected figures move on a line that is not open-with-a-carry-on-end: stop and report (circles must be bit-identical).
- **Done, L1:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand`, then `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, the game run above, `node trainworld/checks/gates.mjs --change fix`. Not `--full`: no route or capacity changes.
- **Done, L2:** `agent_cargo.py test --demand` and `agent_cargo.py test --full` (boarding feeds crowding), `node trainworld/checks/gates.mjs --change fix`.
- **At landing (orchestrator's figure diff):** circles must not move. The lines that can move are open lines that carry on at an end: in the game, a line whose Round trip shows fewer turning ends than runs and is not a loop (`lines_info` `turnEnds` below its live runs, `line_loop` 0). In Helsinki those are Lines 7, 9, 35, 36, 37, 53, 54, 62 (both ends) and 6, 15, 17, 25, 39, 41, 47, 47a, 61 (one end). For T-007-real-nyc.save I could not list them: master's WASM loaded in Node marks all 109 of its lines broken (no conversion on that path), and T-6537 found none of this kind in boblovespi's New York, so expect the NYC total to move little or not at all.

## Production files
L1:
```
trainworld/sim/src/track/wasm/lines.rs#line_runs_on,trainworld/sim/src/demand/api.rs#DemandApi#mem_into,trainworld/sim/src/demand/api/setup.rs#set_runs_on#set_network#new,trainworld/sim/src/demand/api/service.rs#NetInputs#SvcInputs#Service#build#same_layout,trainworld/sim/src/demand/api/pass.rs#period_net,trainworld/sim/src/demand/api/readers.rs#with_weights,trainworld/sim/src/demand/busmerge.rs#Real#layout,trainworld/sim/src/demand/network.rs#Network,trainworld/sim/src/demand/mem.rs#*,trainworld/sim/src/demand/kernel/search.rs#build_graph#even_classes#new,trainworld/sim/src/demand/everyday.rs#set_runs_on,trainworld/sim/src/demand/intercity/exports.rs#set_runs_on,trainworld/sim/src/demand/intercity/api.rs#IntercityApi,trainworld/sim/src/demand/intercity/setup.rs#set_network_in,trainworld/sim/src/demand/intercity/pass.rs#on
trainworld/sim/src/demand/kernel/tests.rs#*,trainworld/sim/src/demand/api/tests.rs#*
trainworld/app/src/workers/clockDemand.ts#*,trainworld/app/src/workers/demandPack.ts#packService,trainworld/app/src/workers/demandClusters.ts#reachView#subNetwork,trainworld/app/src/workers/demandWorkerTools.ts#*,trainworld/app/src/workers/demandCache.ts#*,trainworld/app/src/workers/demandClientCores.ts#Service,trainworld/app/src/workers/protocolDemand.ts#*,trainworld/app/src/workers/demandProtocol.ts#DemandNetwork
```
Plus docs/demand-kernel.md, docs/demand-mode.md, docs/demand-plain.md (if it names circles), changelog/next.json.
L2:
```
trainworld/sim/src/track/boarding.rs#simulate_day#simulate#simulate_with#simulate_carry#alight_shares,trainworld/sim/src/track/boarding/tests.rs#*
```
Plus docs/track-and-service.md (the boarding account's "Each train" bullet).

## Track rules
Rows added 0, removed 0. R95 already says the platform counts trains at a carry-on end as stopping there; riders staying aboard is the only sane reading of it, and the riders' rule lives in the demand docs above. L2 adds its test to R95's tests column.

## Goals
None made less true: no refusal, rollback or undo; no whole-save work per edit (Performance 1).

## Work in flight
Launch overlap check decides; from TASKS.md only: T-6845 and T-6846 (world-rebuild, demand data) may touch sim/src/demand; T-6837 (end stop drop retimes) may touch service build. None is known to edit the files above.

## Estimate and builder
**L1 about 80 min, L2 about 45 min, both Gemini Neon.** L1 is mostly the T-3348 setter pattern copied across three demand engines (20), the pack and clusters (20), the kernel graph and `Search::new` (15), tests and suites (25). T-6537's landing (+193/-156, two runs, 13.6 min of Astra for its last) is the nearest; this one is wider but shallower.

## Not asked for
1. **Lines whose way back stops at different stations** (her Line 62 since she added Vana-Veerenni, the T-4897 split): the boarding account has one stop count for both runs, so today their return run carries no riders in crowding and train loads at all (demandSums copies run 1 only when the counts match, demandSums.ts:742). L2 leaves them as they are. Fixing it needs each run's own stop count through the account and its readouts (boarding.rs, boarding/day.rs, the line panel's stretch numbering). Should that be its own task? I'd say yes: it is the part of her Line 62 case that L2 can't reach.
2. **Price the carried-on end in route choice** (T-6537's Landing 2 question, still hers): unchanged here.

## Least sure of
- `Search::new`'s walk bars on an open line that rides on at both ends: treated as an open line, as today. A walk ban could in theory bar a departure behind the rider across the end; the kernel tests above would show it.
- reachView's whole-line rule may drop a continuation on a line cut by a city's reach; that view then prices the end as an alighting, as today.

VERDICT: simplest
edit time ok
derived state: `DemandNetwork.on`, `Service::on`, `Network::line_on`, copies of `LineSvc::carries_on`/`after` rebuilt with every pack
visible: trips ride through an end where trains carry on; after L2, loads on the run after that end include them
