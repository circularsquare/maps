1.
VERDICT: simplest
One helper (`reaches_end`) on `Push` replaces scattered `1e-6` end checks with no save-format change or stored flag.
rule: A station's sideways push with no closing curve holds all the way to the piece's end when it stops within 5 cm of it; exceptions: none.

2. edit time ok — `EditProbe::after` ([invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L619-L654)) checks only `touched` pieces that have pushes using the cached `Arc<Spreads>` ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1687-L1690)), and the full-network scan runs once on game open in [clockInvariants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockInvariants.ts#L83-L90) rather than inside `check_invariants_lines`. (See fix 3 below on the exact `sweptGame !== game` guard.)

3. derived state: none.

4. visible: as asked (fixes the line swinging off its track and the extra gray rails at Tong Mi's mouth).

5. limits: ok (no fixed speed/memory stop rule; no penalty, rule, test limit, or refusal removed or loosened; R4 at [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L45) is unchanged and has 4 tests, leaving room for the 1 new test).

6. gaps: three small implementation fixes needed; every finding from [T-8185-check1.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8185-check1.md) is otherwise answered:
   - **Check 1 findings answered:** Tolerance tightened from 0.5 m to 5 cm grounded in Tong Mi (2.6 mm) and station 27 (6.4 mm) plus a first-step scan of all held saves ([T-8185-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8185-plan.md#L11), [L34](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8185-plan.md#L34)); `push_at` now holds to `0.0`/`len` rather than `b + 1e-6` ([L24](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8185-plan.md#L24)); `slice_push`, `spread_clear`, `shares_at`, and `way.rs` are all included ([L25-L28](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8185-plan.md#L25-L28)); the `0.1 m` invariant check now sits strictly outside the 5 cm band and is moved out of `check_invariants_lines` ([L31](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8185-plan.md#L31)).
   - **5 cm scope:** Outside the last 5 cm of a piece, `push_at` ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L223-L229)) cannot change any rail. Inside the last 5 cm, it changes only a push's own drifted `l == 0` end, except in the theoretical case of a two-station seam landing within 5 cm of a piece end (which the plan notes at [L19](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8185-plan.md#L19) and the new `0.1 m` check catches at opening and on edits).
   - **Fix 1 — `way.rs` + `parting::is_held` disagree on a drifted end:** In [way.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/way.rs#L211-L220), extending `lo`/`hi` to `0.0`/`len` when `p.reaches_end(w, len)` is true is necessary so `at = g.along(hit_s)` agrees within `1e-3` across tracks in `all_same_held` ([way.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/way.rs#L234)). However, passing `s = 0.0` or `s = len` to unchanged `parting::is_held(p, end, s)` ([parting.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/parting.rs#L167-L171)) returns `false` on a 6 mm drifted push because `(p.s[0] - 1e-6..=p.s[1] + 1e-6).contains(&s)` fails. Either update `is_held` to take `len` and use `reaches_end` (adding `parting.rs` to Production files), or in `way.rs` clamp the `s` passed to `is_held` / short-circuit with `reaches_end`.
   - **Fix 2 — `slice_push` with `l > 0` past piece ends:** In [lateral.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/lateral.rs#L469-L473), keep `p.s[0] <= 1e-6 || p.reaches_end(0, orig_len)` and `p.s[1] >= orig_len - 1e-6 || p.reaches_end(1, orig_len)` rather than replacing the `<= 1e-6` / `>= orig_len - 1e-6` checks purely with `reaches_end`, so pushes with `l > 0` whose flat span extends past `0` or `orig_len` keep their shift handling.
   - **Fix 3 — once-per-game guard in `clockInvariants.ts`:** Gate the full pushed-pieces check specifically on `if (sweptGame !== game)` before `sweptGame = game` in [clockInvariants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockInvariants.ts#L83-L90), not on the combined `if (sweptGame !== game || (!queue.size && !priority.size) || changed === null)` block (which also fires whenever the idle sweep finishes a cycle or `stateRows` overflows).

## Goals

- Task `T-8185` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L457-L460)) has no `{goal:...}` head tag.
- goals: none further away.

CHECK: PASS WITH FIXES
