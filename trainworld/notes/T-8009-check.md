1.
VERDICT: simplest
The model drops the upper clamp in the one place each side owns it (`app/src/game/ui.ts:650`, `sim/src/track/wasm/stroke.rs:794`), keeping `flyoverSpeed`'s 320 clamp via a `max` parameter on `clampDesign` and `SpeedStepper` (`app/src/ui/ToolBar.tsx:68-72,163`). Even simpler than the plan states: `sim/src/track/wasm/bridges.rs:306` (`ramp_tries`) already clamps `kmh.min(kind.spec().v_cap_kmh)` and `sim/src/track/wasm/draw.rs:483-487` needs only a doc-comment edit.
rule: The target max speed takes any number from 20 km/h up, and drawn, dragged or snapped curves are as wide as that target asks for or as wide as their track leaves room for; exceptions: the +/− step buttons stop at 320 km/h (keep: keeps stepping quick while typing handles higher values), trains and ramps stay capped by the track kind's top speed (keep: target speed sizes curves, not train speed or ramps), flyover target speed stays capped at 320 km/h (keep: flyover legs grow with it and Anita asked for curves).

2. edit time ok
Every reader of `route_cap` stays bounded as `cap` grows to 1,000 or 1,000,000 km/h:
- Corners (`sim/src/track/geom.rs:390-409` `fit_shape`, `522-548` `design_radii`): `pick(k)` is `(avail_in.min(avail_out) / t).min(cap * k)`, so a huge `cap` ends at the leg's own limit with no refusal or odd bend; `design_radii` does at most 4 easing rounds; `render_chainages` (`geom.rs:842`) caps step at `50.0 m` and arc length is bounded by the legs.
- Lead-ins (`sim/src/track/wasm/stroke.rs:898-906` `lead_in_capped`, `668` `tighten_leads`): `cap_d` is immediately bounded by `0.3 * dist` / `lead_half_room`, and `tighten_leads` runs at most 12 iterations.
- Tangent arcs (`stroke.rs:758-789`): `r <= rc` uses the chord's own circle `d / (2 sin a)` (`a >= 0.002`, `n <= 4`).
- Beside turn-ins (`sim/src/track/wasm/beside.rs:118-133,166-191`): fixed `0..=TURN_IN_TRIES` loop.
- Real network / road snapping (`app/src/map/realSnap.ts:377`, `app/src/workers/realRoute.worker.ts:629,734`, `sim/src/track/wasm/draw.rs:628,650`, `sim/src/track/trace.rs:23,28,137`): fixed `SAMPLE_M = 10.0` and `MAX_ROUNDS = 40`; no search radius or sample count grows with `cap`.
- Flyovers (`sim/src/track/wasm/flyover.rs:467,490,498-499`): `flyover_r` stays clamped to 320 (`draw.rs:493`), so `v_aim <= 320`, and `jog_d`/`swing_r` stay bounded by `jog_t`/`r_aim`.

3. derived state: none

4. visible: as asked
Speed labels under curves (`stroke.rs:69-75` `vertex_kmh`, `825,858` `ghost_tangent`, `912-920` `render_speeds`) already cap by `kind.v_cap_on(&f.vert)`.

5. limits: ok
No fixed speed/memory stop rule, no refusal/penalty/test limit removed, and no `docs/track-rules.md` row changed (`R114` at `docs/track-rules.md:50` is the only row naming target speed and states no upper bound).

6. gaps:
- **Overflow and cancellation at extreme finite inputs (Steps 1, 2, 4):**
  - [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L650): `Math.round(Math.max(DESIGN_MIN, kmh) * 1000) / 1000` overflows to `Infinity` for finite `kmh >= 1e305`. Fix: skip `* 1000` rounding when `kmh >= 1e12` (or clamp/guard before `* 1000`).
  - [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L37-L39): `design_radius(kmh)` overflows to `f64::INFINITY` at `kmh >= 4.8e154`. Even for finite radii `> ~1e12 m` (possible on a slight bend `d ≈ 1e-8` rad above `geom.rs:382`'s `1e-9`), [geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L174) (`Piece::at_plane`) suffers catastrophic cancellation in `(th.sin() - self.th0.sin()) / self.k`, and [encode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/encode.rs#L207) `(p.radius / QUANT).round() as u64` saturates above `1.84e16 m`. Fix: guard huge/non-finite radii (at 1,000,000 km/h `design_radius = 7.01e10 m`, which fits `u64` mm varint cleanly and loads identically in older builds via [decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L271) with no upper clamp, and `geom.rs:392` uses stored radii uncapped).
- **Step 3 misstates master:** [bridges.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bridges.rs#L303-L306) (`ramp_tries`) already clamps `kmh.min(kind.spec().v_cap_kmh)` (at most 320); `self.route_kmh` has no other reader ([route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L84)), and station spreads ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1652-L1655) `spread_speed`) read `self.v_cap(e)`, never `route_kmh`/`route_cap`. No ramp/spread code change is needed—only the test.
- **Missing spec doc:** [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L58-L61) still says `"any speed from 20 to 320 km/h"`; add it to the plan alongside [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L166-L170).
- **Unrowed new track test:** The plan's new Rust test ([T-8009-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8009-plan.md#L29)) names neither an existing test to extend nor a `docs/track-rules.md` row with < 5 tests. Extend an existing test (e.g. [ramp_speed_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/ramp_speed_tests.rs#L29) `high_speed_track_at_320_gets_400_m_ramps_and_keeps_its_speed` or [bridge_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bridge_tests.rs#L157) `a_traced_line_keeps_its_wide_curves_at_a_high_design_speed`, or attach to `R114` which has 1 test) so unrowed track tests do not increase.
- **Active tree overlaps not noted:** `t7964` (building) touches [stroke.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stroke.rs) and [draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs) (other functions/lines; `draw.rs` only needs a comment update here), and `t8001` (building) touches [ToolBar.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolBar.tsx) (gray plus on `modesGear`, `notes/handoff.md:34`) and [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md) (other lines). `t7977` is already on master and `t7790` does not overlap.
- Verified ok: existing tests pass (`bridge_tests.rs:158` only loops `[160.0, 320.0]`); `changelog.py --area track` exists ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)); `agent_cargo.py test --full` (plain and `--next`) and typecheck are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L590) and match the App logic + Rust tests budget row.

## Goals
No goal id in `T-8009`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L698-L699)).
goals: none further away

CHECK: PASS WITH FIXES
