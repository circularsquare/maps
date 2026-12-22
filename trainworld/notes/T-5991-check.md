VERDICT: simplest
1. Four master copies of in-zone mode choice ([mode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/mode.rs#L325), [everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L1220), [trip.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/trip.rs#L132), [trip.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/trip.rs#L262)) collapse into one scalar `in_zone_choice` in `kernel/choice.rs` plus the untouched 8-lane SIMD commute loop (`mode_choice_with`). The old bodies of `pair_choice`, `everyday_choice`, `walk_kept` ([mode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/mode.rs#L271)) and the middle of `EverydayApi::pass` are deleted in this landing with no old path kept. Keeping one boolean input for the commute loop's f32-cancellation guard ([mode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/mode.rs#L1011-L1015)) avoids moving outings' game figures or complicating the SIMD loop.

2. edit time ok
`EverydayApi::pass` moves its exact middle into an inlined `in_zone_choice` reusing the same scratch buffers outside the pair loop with the same branchless `fast_exp` loop ([everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L1384-L1388)), and `mode_choice_with` is untouched. The extra port searches and `searched_ends` scan run only on a trip-explorer click while a ferry line exists, never on edits or previews.

3. derived state: none
`FanCosts` / `CommuteFans` in `trip.rs:explain` are built per click and dropped; `searched_ends` is computed on demand from `self.pairs` and `sz` ([everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L1236-L1248)); `ChoiceBuf` is local to the call.

4. visible: as asked
Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L754-L757) ("explorer matches the game near ferries"): trip-explorer hovers/notes near ferries now include ferry fans, with no new text or UI. Listing the ferry fans' boat ride as its own route is explicitly held back under "Not asked for".

5. limits: ok
No fixed speed or memory numbers: the byte-equality stop rule and the exp/log call counter both compare before vs. after in the same tree ([T-5991-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5991-plan.md#L95-L99)). No penalty, rule, or test limit is removed, and there are no track rules.

6. gaps: one missing file in Production files
- **Missing `api.rs` in Production files:** `DemandApi::want` ([api.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api.rs#L249)) and `DemandApi::ferry` ([api.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api.rs#L294)) are private to `api`, so `trip.rs:explain` cannot read them without making them `pub(crate)` (or adding getters) in `trainworld/sim/src/demand/api.rs`. Add `trainworld/sim/src/demand/api.rs` to Production files.
- **Readers verified:** All readers of `pair_choice`, `everyday_choice`, `walk_kept`, `TripInputs`/`trip_inputs`, `FanCosts`, and `CommuteFans` in `sim/` and `docs/` match the plan's table (including [api/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/tests.rs#L1828), [api/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/tests.rs#L1932), [kernel/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/tests.rs#L2390-L2395), [docs/demand-mode.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-mode.md#L184), [docs/demand-kernel.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-kernel.md#L408), [docs/demand-views.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-views.md#L85-L95)).
- **Commands & budget verified:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand`, `agent_cargo.py check`, filtered ignored test runs, and `node trainworld/checks/gates.mjs --change refactor` are all allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L271-L306) (`gates.mjs:20` accepts `refactor`) and fit the "Trip figures, sim" budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188)).
- **Fixtures & stop instruction:** Existing fixtures (`small`, `small_everyday_with` with `set_ferry`, `commute_fans_go_back_by_stations_searched_to`, `ferry_fans_real_cost` in [everyday/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday/tests.rs#L1300)) and the 2-run stop instruction are present.

## Goals
No goal tag on T-5991 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L754).
goals: none further away

CHECK: PASS WITH FIXES
