VERDICT: simplest
- Unifying `branch_end`'s trigger window and slide target to the same reach (platform + stored S + `PLAT_TURNOUT_CLEAR`) fixes the two-window fault in place (`wasm/draw.rs:1000,1013,1029-1038`) without adding stored state or lifting R59 early (T-6121). Splitting `Issue::StationCurve` out of `NoRoomToSpread` in `apply_spread_updates` (`world/ops.rs:209`) cleanly separates dead-end/turnout curve refusals from station-placement spread refusals.

2. edit time ok
- `branch_end` runs per pointer move (`wasm/route.rs:699,701`) and per edit (`wasm/route.rs:1129,1137`). It reads `spread_all().on(e)` (cached in `RefCell<Option<Arc<Spreads>>>` with O(1) `by_piece` lookup, `net/spread.rs:155,1591`) and `stored_spread(spread_node(n))` (small slice on one station). No whole-world scan or loop over stops/lines.

3. derived state: none
- Reads existing stored `Station::spread` and platforms on demand; no new fields, caches, or save data.

4. visible: as asked
- Matches `TASKS.md:651-654`: a branch clicked on a station's curve (or a plain joint in it) lands just past the curve, blocked spots keep `BranchNoRoom`, and the dead-end narrowing refusal gets its own reason instead of blaming spreading (subject to the text pass below).

4b. limits: ok
- No fixed speed/memory stop rules. R59 stays enforced in `ends.rs:286` (`opened_spreads`) and `world/ops.rs:207-211`; E29 carves out the slide. Note that deleting `t6113_a_refused_ghost_starts_on_the_drawn_rails` (`wasm/offset_tests.rs:2595-2645`) drops the 2-track refused-ghost check (`offset_tests.rs:2630-2645`), since `t6114` (`offset_tests.rs:2650-2674`) only covers a 1-track refused ghost; R5's 1-track refused-ghost claim and R59's refusal stay covered by `t6114` and `t5880`'s dead-end half.

5. gaps: four plan fixes needed (readers, pricing, done command, and Sydney save fixture at `artifacts/trainworld/scratch/t6170/fetched/trainsworld-sydney-day-3.save` all verified)
- **`platform_walk_from` won't cross `t6115`'s count changes (or kind/built changes) and stops at `reach`:** `platform_walk_from` (`net/stations.rs:1235-1266`) calls `anchor_continues_across` (`net/stations.rs:1560-1606`), which returns `Err(Meets::Count)` on every track-count change (all five cases in `t6115`: 4->2, 4->1, 3->2, 2->1, 6->3, `wasm/spread_tests.rs:3126`) and `Err(Meets::Kind)`/`Err(Meets::Built)` on kind/blueprint joints. Instead of walking with `platform_walk_from`, read `p.s` and `p.l` directly: `net/spread.rs:1270-1285` and `lateral.rs:285-289` already store each `Push`'s full `s` and `l` in every piece's own chainage (including continuation pieces), and `locate_or_stop` (`wasm/stroke.rs:520-544`) walks any 2-port non-station joint regardless of count/kind/built. Also drop the `p.l[side_idx] > 0.0` filter (`wasm/draw.rs:1033`) so seamed/open pushes (`l == 0`, `net/spread.rs:1268-1270`) are included.
- **Multi-node station owner lookup can slide from the wrong track:** `spread_all()` tags every push with `leader = st.nodes[0]` (`net/spread.rs:1602,1626`). For a multi-node station on two separate tracks, clicking in `n1`'s S-curve returns `owner = n0`; sliding from `anchor_of(n0)` (`wasm/draw.rs:1024`) would move the branch onto `n0`'s track. Resolve the stop node on the clicked piece (or slide in the clicked piece's own chainage from its `Push`), and compare `net.spread_node(m) != net.spread_node(n)` in the other-station check.
- **`Ok(Loc::Node(m))` skips the other-station clearance check:** `wasm/draw.rs:1061-1076` checks other stations only in `Ok(Loc::Split(e2, s2))`, not in `Ok(Loc::Node(m))` (`draw.rs:1076`). A plain joint `m` within `JOINT_SNAP` (8 m) of the slide target can sit inside a second station's S-curve and fail with `StationCurve` instead of `BranchNoRoom`. Check other stations' reach on `Loc::Node(m)` too.
- **Don't widen `issues.noRoomToSpread`'s translator note for `bundle_ends`:** `bundle_ends` emits `Issue::StrokeTooShort` (`wasm/route.rs:2463`), not `NoRoomToSpread`; only the doc comment at `wasm/route.rs:2053` is stale. Fix that comment instead of adding a false note to `app/src/i18n/context.json:1223`. Also update the stale `NoRoomToSpread` doc comment on `t6114` (`wasm/offset_tests.rs:2648`).

### Text pass (`issues.stationCurve`)
| Key | Where | Old | Proposed | Why |
|---|---|---|---|---|
| `issues.stationCurve` | track edit refusal notice (`issues.ts`) | new (plan: `Track can't branch off where the station's tracks curve apart. Draw it farther from the platform.`) | `Track can't split or narrow where a station's tracks curve apart.` | Fails two rules: (1) two sentences (`docs/localization.md`, global no two-part lines); (2) "Draw it farther from the platform." tells the player what to do (`docs/text-style.md` correction #28, 12-10: a refusal says what is in the way, not what to do). Also uses "split or narrow" because after T-6170 the main case that still triggers it is narrowing off an island's dead end (`t5880`, `t6114`), not only branching. |

CHECK: PASS WITH FIXES
