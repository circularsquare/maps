VERDICT: simplest
- Making `seed_share` final in [spacing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/spacing.rs#L183-L203) and [spacing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/spacing.rs#L354-L366) keeps one owner for the unshared-end rule with no extra state or repair step.

2. edit time ok
- [spacing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/spacing.rs#L355-L366) tries 1 share instead of 9 for seeded lines, with no new scan or whole-save work.

3. derived state: none
- `line_split` is already stored and saved ([world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L557-L563)); no new derived state is added.

4. visible: as asked
- Headway branch lines into a shared terminus stand spare time at their unshared far end instead of queueing outside the shared station; existing saves keep stored splits until edited, with no new UI or player text.

4b. limits: ok
- Stop rules use no fixed speed or memory numbers, track rules add/rewrite 0 rows, and deleting the dead kind-14 and M-siding assertions in [t2980-terminus.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2980-terminus.mjs#L180) and [t2980-terminus.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2980-terminus.mjs#L246) is already accepted by the orchestrator; all held-arrival limits stay intact.

5. gaps: `spacing::place` will skip re-placing `lines` after `seed_split` moves an existing line in `others`.
- In [spacing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/spacing.rs#L134-L168), when line A already runs alone (`split[A] = 0.5`) and line B is added sharing T (`place(&[B])`), `place_pass(&[B], false)` at `:137` places B against A's stale `0.5` split; then `seed_split(A)` at `:158` moves `split[A]` to `1.0`; then `place_pass(&others, true)` at `:163` tries only `shares = [1.0]` for A, so `o` is empty and `if !o.is_empty()` at `:164` never re-runs `place_pass(lines, false)` at `:166`, leaving B misaligned at J by `0.5 * spare[A]` (this is the exact setup of `trains_take_even_turns_at_a_merge` at [spacing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/spacing.rs#L465-L469)).
- Fix: find `others` and run `seed_split` on `others` (recording any moved line in `moved`) before the first `place_pass(lines, false)` at `:137` — `others` and `seed_split` do not depend on `phase` or `split`, so `lines` immediately sees the seeded splits on its first pass.
- Readers table, done command, and fixture all match master (`seed_split` at [spacing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/spacing.rs#L135), `:158`, `:183`; `ex: 0` at [networkEval.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L309), `:397`; `line_split` readers verified via `git grep`).

6. goals: none further away
- `T-7106` carries no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1105-L1107). No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L44) is made less true, and no refusal, rollback, or undone edit is added.

CHECK: PASS WITH FIXES
