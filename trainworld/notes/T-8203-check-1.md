1.
VERDICT: simplest
Storing the track mode directly in `LineData::train` (reusing `LineData::pick` and `LTY1` codes 3–7), reading one `Mode` enum from `Network::mode(l)`, collapsing `LineSvc`'s `ferry`/`brt`/`train` into one `mode: Option<Mode>`, and converting saves below `LINE_MODES_LEVEL` once on load in [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L148-L150) leaves no second model beside the new one.
rule: A line keeps the mode (train type, tram, monorail, rubber-tyred metro, cable car, maglev, bus, or ferry) it was given through stop edits, deletions, undo, copy, and save/load; exceptions:
- adding a tram stop to a train line turns it into a tram line (keep — without it, players cannot make a tram-train line by clicking a tram stop on a train line);
- adding the first stop to an empty line sets its mode to that station's mode, except a tram or train line keeps its mode at a train station (keep — without it, a new empty line could not start as monorail/maglev/cable/rubber-tyred, while emptied tram/train lines keep their type);
- converting track between rail and tram turns a line that gains a tram stop into a tram line and a tram line whose last tram stop is converted into a train line (keep — without it, track conversion would strand a rail line on tram track or leave a converted-to-rail line stuck as tram).

2. edit time ok
Replacing `stops_family`/`stops_tram` walks with a stored `line_train[l]` read is O(1); `fit_mode` only inspects the edited line's stops on stop-adding edits, `family_ops` ([rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L692-L734)) already loops over lines once per rebuild, and old-save conversion runs once on load for saves below `LINE_MODES_LEVEL`.

3. derived state: none
`LineSvc.mode` replaces three existing derived fields (`ferry`, `brt`, `train` in [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L267-L272)) and is rebuilt with `LineSvc`. In Landing 2, `line_can_pick` should share the exact predicate with `set_line_type` ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L320-L328)) rather than duplicating it.

4. visible: showing the train-type picker (with nothing selected) on a tram or other non-train line whose stops are all train stations or empty so the player can switch it back to a train type (already flagged with `Ask Anita:` in [T-8203-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8203-plan.md#L71-L73) and split into Landing 2; waits for her yes while Landing 1 builds). Note that line 71 covers any non-train line with all train stations or no stops, whereas `Ask Anita:` on line 73 only mentions a tram line after its last tram stop is removed—align them before asking.

5. limits: ok
No fixed speed/memory stop rule, no new or rewritten track rule row (`R26` in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L118) still holds: train lines remain refused over tram track), and `set_line_type` tightens rather than loosens refusal (refusing `Train` on a line with a tram stop instead of silently doing nothing).

6. gaps:
- **`addLine` new tram cars ([clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L412-L418))**: the plan says `addLine` drops `stops_tram` and "reads the new line's mode instead," but `addLine` passes `type.newCars ?? cs.newLineCars` *into* `set_line_with_trains` before the line exists. Because `cs.newLineCars` defaults to 4 and `fit_mode` only clamps `d.cars > max_cars` (4 > 4 is false), a new tram line would start with 4 cars instead of 2 unless `set_line_with_trains` / `fit_mode` applies `new_cars` for a brand-new line (or `addLine` handles it in the same priced edit).
- **Missing readers/callers**:
  - [app_tables.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/app_tables.rs#L23) calls `TrainType::of_line` (missing from Landing 1's readers and production file list).
  - [fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L349) reads `n.line_pick[0]` and [fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L625-L627) tests `TrainType::of_line` directly; [order_table_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table_tests.rs#L81) calls `net.stops_tram(&[x, y])`; several unit tests set `d.pick = ...` ([capacity/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity/tests.rs#L1067), [gap_pass_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass_tests.rs#L235), [overtake/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake/tests.rs#L46), [track/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tests.rs#L2018)).
  - In Landing 2, [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L1185) and [scope_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/scope_tests.rs#L475) (also L523, L750) use `!ls.is_bus()` to exclude ferries and must move to `!ls.off_track()`.
- **Save checks and master results**: [T-8203-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8203-plan.md#L86) says "the save checks" without naming the specific scripts (e.g. `held-saves.mjs`, `load-invariants.mjs`, `t1826-saves.mjs`) or giving their result on master. All other named commands (`agent_cargo.py test --full`, typecheck, `edit-work.mjs`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279-L305) and fit the testing budget; all Rust tests extend existing tests (0 new unowned track tests); save level count (59 + 66 = 125, next 126) is accurate.

## Goals

No goal tag in `T-8203`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L256)).
goals: none further away

CHECK: PASS WITH FIXES
