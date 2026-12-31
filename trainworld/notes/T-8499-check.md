VERDICT: simplest
rule: First boarding and final disembarking each cost 2 perceived minutes on a train or tram, 1 on a cable car, and 0 on a bus or ferry; exceptions: tram stops on the street cost 0 (keep — existing Anita T-4041 rule; without it street trams lose street-level boarding parity with buses).
- `Params::ends_min(LineKind)` in [kernel.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel.rs#L67-L73) (exhaustive match, plain `cable_in_min`/`cable_out_min` fields for `wiki_build.py` markers) plus `Network::kind(l)` in [network.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/network.rs#L257-L275) replaces `stairs_line` and `pays_ends` with one owner and no parallel model.

2. edit time ok
- [search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/search.rs#L488-L495) stays a single O(nr) pass in `service_graph`. On networks without cable cars, `rn_in`/`rn_out` are bit-identical (and empty in the exact same cases), so no figure shifts. Only a cable-only network newly fills `rn_in`/`rn_out` and runs `trip_ends`, matching every train network today. `SkimKey` ([search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/search.rs#L3643-L3644)) and `Service::same_layout` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/service.rs#L496)) already key on `rn_in`/`rn_out` and `kind`.

3. derived state: none
- Reuses `Graph::rn_in`/`rn_out`, `trip_ends` in `DestSearch::run_by` ([search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/search.rs#L1083-L1122), [search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/search.rs#L1420-L1460) — including planned inter-city `ent`), and `Leg.ends` ([trip.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/trip.rs#L391-L399) -> `endsPerceived` in [trip.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trip.ts#L58), [trip.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trip.ts#L272)). Where a cable car and train meet at one station, `trip_ends_in` averages `rn_in` by departure share and picks `rn_out` on the final alighting node, and `stop_street` is per line-stop (`k`), so a street tram stop at the same station never zeroes a cable car.

4. visible: as asked
- Matches Anita's 12-30 call (1 min boarding, 1 min disembarking; changes stay at 2 min). No in-game strings change (`helpTopic.timeBoard` stays under the train list in [HelpPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/HelpPanel.tsx#L179); `trip.stairs` already shows `endsPerceived`). Only [demand-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-rules.md#L243), [waiting-and-changing.md](file:///C:/Users/anita/projects/maps/trainworld/wiki/waiting-and-changing.md#L13), and [cable-cars.md](file:///C:/Users/anita/projects/maps/trainworld/wiki/cable-cars.md#L11) update.

5. limits: ok
- No fixed speed/memory stop rules, no loosened refusals, and no track rule rows changed. The one updated test expectation (`a_cabin_every_twelve_seconds`, [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/tests.rs#L274-L286)) is explicitly named and justified.

6. gaps: two small fixes before launch
- **Fix 1 (`a_cabin_every_twelve_seconds` setup):** In [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/tests.rs#L275-L276), `p` is `Params { train_in_min: 2.0, train_out_min: 2.0, ..plain.clone() }`. With `common_test_params()` setting `cable_in_min: 0.0, cable_out_min: 0.0`, `p` will still have 0.0 for cable cars unless `a_cabin_every_twelve_seconds` also sets `cable_in_min: 1.0, cable_out_min: 1.0` (or takes them from `Params::default()`).
- **Fix 2 (wiki code line & `wiki/read/` files):** [cable-cars.md](file:///C:/Users/anita/projects/maps/trainworld/wiki/cable-cars.md#L16) has no `sim/src/demand/kernel.rs` entry on its `In the code:` line yet, so it needs `sim/src/demand/kernel.rs` `ends_min` (not just `ends_min`). Also list the generated tracked files `trainworld/wiki/read/waiting-and-changing.md` and `trainworld/wiki/read/cable-cars.md` under Production files.
- All other claims verified: every reader of `train_in_min`/`train_out_min`/`pays_ends`/`stairs_line` accounted for (`even_classes` at [search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/search.rs#L250) is the only other `stairs_line` reader; `t1056_ceiling.rs` and `api`/`everyday` tests do not use cable cars); cable cars appear only in [changelog/next.json](file:///C:/Users/anita/projects/maps/trainworld/changelog/next.json#L2253); `agent_cargo.py test --full` and `tools/wiki_build.py` are allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L61-L89) and match the "Trip figures, sim" budget row.

## Goals
- T-8499 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L175)) has no goal tag in its head.
- goals: none further away ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)).

CHECK: PASS WITH FIXES
