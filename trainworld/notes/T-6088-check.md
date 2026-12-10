VERDICT: simplest
- The plan's code reading is right and refutes the earlier diagnosis's "stood at the fold" premise:
  - [validate.rs:636-671](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L636-L671) (`end_turns_on`) marks a shunt past the last stop as the run end's turn, so [build.rs:184-185](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L184-L185) and [build.rs:287-289](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L287-L289) (`with_ends`) set `d = min(train_len/2 + 20, room(at))`, `s = at - d`, `jump = 2*d`, and `stand = 0.0`.
  - [profile.rs:854-858](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs#L854-L858) (`run_planned`) brakes to `at - d` at `t = T`, pushes a zero-duration stand `(T, at + d, 0, 0)`, and immediately starts the next hop's accel `(T, at + d, 0, a)` (both kept by [profile.rs:94](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs#L94) because `l.a != a`).
  - [trainGuard.ts:1498-1520](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1498-L1520) (`timeAt`) returns `T` for any `s` inside `(at - d, at + d)`, and [trainGuard.ts:1415](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1415) (`singleSpan`) sets `x = t1 = T` on the zero stand.
  - [rendererShaders.ts:1200-1207](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1200-L1207) (`POS_GLSL#trainDist`) computes `tau = u_time - a_trip.y - a_lag` in float32, so a train held at `T` straddles `phase.t <= tau` across float32 noise and flips between the outbound braking phase (`at - d`) and the return phase (`at + d`) frame to frame.
- `PHASE_EPS_S = 1/32 s` is **grounded**, not invented: `EPOCH_S = 3600` ([rendererParts.ts:15](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererParts.ts#L15)), `LAG_MAX = 1200` ([trainGuard.ts:53](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L53)), and `a_trip.y` / `phase.t` reach `~2^15 s` on long trips. Note a small arithmetic slip in the plan's comment: float32 ULP is `2^-9` (~0.002 s) on `[2^14, 2^15)` (4.5–9 h) and `2^-8` (~0.004 s) on `[2^15, 2^16)` (9–18 h), so `2.5` ULPs is `~0.005–0.01 s`, making `1/32 s = 2^-5` (~3× that bound, exact binary float) a sound tolerance. One shared constant in `phaseAt` + `POS_GLSL#trainDist` and a real-length `h` in `TRAIN_VS` is simpler than patching three `trainGuard` hold paths or storing per-row fold tables.

edit time ok
- Zero work per edit, trial, or preview; per frame it adds one float addition in [networkEval.ts:168](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L168) and [rendererShaders.ts:1206](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1206), and simplifies `h` at [rendererShaders.ts:1431](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1431).

derived state: none
- `PHASE_EPS_S` is a single exported constant read by both `phaseAt` and `POS_GLSL`; no stored or cached state is added.

visible: as asked
- A train held at a shunt turnback draws steadily on one track, and zoomed-out pills at turnbacks stop turning across the track; moving trains step across phase boundaries 1/32 game-s early (imperceptible), and Step 4 checks zoomed-out curve headings against master in the same run.

limits: ok
- Step 1's `0.01 s` stop rule is a float32 ULP diagnostic check (not a speed/memory limit), Step 4 compares against master in the same run, and no penalty, rule, or test limit is removed.

gaps: `ends` quad clipping on zoomed-out curved pills, three omitted readers, and a minor test export detail
1. **Zoomed-out curved-pill clipping ([rendererShaders.ts:1471-1475](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1471-L1475), [:1489](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1489)):** `ends = -s` is the chord's sagitta, which previously matched the drawn pill because `h` was derived from `px.x` (`hc ≈ 0.5 * px.x`). Shrinking `h` to `0.5 * totalM` makes `sl` much smaller than `px.x` zoomed out, so `ends` shrinks by `(sl / px.x)^2` while `k` still bends the full `px.x` pill in `TRAIN_FS` ([rendererShaders.ts:1577](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1577)), clipping the bent ends against the quad. Fix in Step 3: compute `ends` for the drawn pill's half-length `hx = 0.5 * px.x` from `k`, e.g. `ends = k * hx * hx / (1.0 + sqrt(max(0.0, 1.0 - (k * hx) * (k * hx))))`.
2. **Omitted readers in the Readers table:**
   - [TrainStops.tsx:64](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainStops.tsx#L64), [:67](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainStops.tsx#L67) (`profileS` — benign, shifts displayed stop time by <= 1/32 s).
   - [Speedometer.tsx:65](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/Speedometer.tsx#L65) (`profileV` — benign).
   - [trainSound.ts:288-293](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainSound.ts#L288-L293) (`profileMotion` — inline third copy of `phaseAt`'s binary search; non-visual, worth noting or folding).
   - [rendererShaders.ts:1471-1474](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1471-L1474) (`sl`, `hc`, `s`, `k`, `ends` read the `h`-derived chord).
3. **Test assertion target:** `POS_GLSL` ([rendererShaders.ts:1152](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1152)) is not exported; `networkEval.test.ts` should check `TRAIN_VS` and `PROBE_VS` (which interpolate it) rather than importing `POS_GLSL`.
4. **Comment arithmetic:** tighten the `PHASE_EPS_S` comment to state `2^-9 s` below `2^15 s` (9 h) and `2^-8 s` up to `2^16 s` (18 h).

CHECK: PASS WITH FIXES
