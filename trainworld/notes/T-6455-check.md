**T-6455 landing 2, finding 3: plan check**

I read the plan against `trainworld/sim/src/track/timing.rs` on master: `lead_in` (948-1114), `following` (1141-1283), `tail_follow` (1289-1482), `slow_ahead` (1491), `note_follow` (1499), `cluster_follow` (1531) and `cluster` (752).

**1. Simplicity**

The duplication is real. The grouping, the follow-and-cap fit, the starts bucketing and the retry loop each appear three times. Folding them is the right move, and no stored state is involved.

The plan uses more pieces than it needs, though: five helpers plus a `FollowRetry` struct.
- `unique_starts`, the key building, the `starts.iter().position(...)` lookup, decoding `starts[k[1]]` (or `starts[-k[1]]` in tail) and `cluster_follow` can all be one helper. It would take `(st, x0, d, lost, extra…)` per departure and return representative `(stand, x0, d, lost, extra)` plus `which`. That removes the index-into-`starts` round trip at all three call sites.
- `fit_behind` is a 3-line map over `deps`. Inline it in the two callers.

That leaves four helpers: `follow_by_owner`, `fit_one`, the clustering helper and `fit_variant`.

simpler exists: fold `unique_starts` and the key encode/decode into `cluster_follow`, and drop `fit_behind`. This is on the edge, not a redo: the plan's model is sound, it just has more parts than it needs.

**2. Edit time**

Same profile builds, same memo calls (`built.prof`, `built.around`, `built.days`, `built.lost`), same loop counts. One thing to watch: with `want_at = None`, `fit_variant` must skip the `reach(&prof, p1_fat)` call. That is only a cost, not a figure change.

edit time ok

**3. derived state: none**

**4. visible: as asked**

**4b. limits: ok**

The retry caps (8 for `lead_in`, 4 for the other two), the 0.5 thresholds, the `+ 1.0` slack term, `2 * STEP_S` and the T-5527 `want` rule all stay in their callers.

**5. Gaps**

The callers are correct. `lead_in`, `following` and `tail_follow` are each called only from `time` (336/342/346). `follow_one` is called at 1053/1231/1416, `slow_ahead` at 1049/1504, and `cluster_follow` at 1073/1249. The plan's reader list matches.

The plan's claim about `slow_ahead` holds. With every `Slow.3 = f64::INFINITY`, the test `INFINITY <= d` is false for any finite or NaN `d`. So `rposition` returns `None` and `slow_ahead` returns `i`, which is exactly `partition_point(|s| s.0 <= at)`. That covers `following` (`at = e[0]`) and `tail_follow` (`at = f_pass`, `slow.0 = s_dep`).

The 5-column clustering is also identical:
- Generalized `cluster_follow` given `[st, pos, d, lost, v0]` flips `k[1]` and so feeds `cluster` exactly tail's current `[st, -pos, d, lost, v0]`.
- The predicate on `k[3..]` equals tail's `k[3] && k[4]`.
- `cluster`'s cost sums every column the same way (763-770).
- The reps come back unflipped, so tail must read `starts[k[1]]`, not `starts[-k[1]]`.

Where figures could still drift if the plan is followed literally:
- **a. Tail's early return when `room <= 0`** (1406-1408) returns `(v0, 0, p_last_fat, 0)` before `follow_one` runs. `fit_one` must not absorb that branch, and tail must keep it. If tail sends `room = 0` into `fit_one`, `follow_one` sets `x0`, the cap zeroes stand and delay, and `x0` becomes a node other than `p_last_fat`. That changes `starts`, the keys and the clustering. The reverse also matters: `lead_in` and `following` clamp to `.max(0.0)` and still call `follow_one` (1054, 1232), so `fit_one` must not add an early return of its own. The plan says neither; it needs to say both.
- **b. `FollowRetry` is missing its base inputs.** The field list (`stand_at, span_end, base_dur, slack, max_tries, want_at`) has no base holds or base stop holds. These differ per pass:
  - `lead_in`: `frun.holds[lev]` and `frun.stop_holds[lev]`.
  - `following`: its local `holds` with the `d_mean` hold removed (1194-1200).
  - `tail_follow`: per variant, by `v0 = k[4]`, either `frun.holds`/`frun.stop_holds` or `frun.vars[lev][v0-1]` (1445-1454).
- **c. `following`'s `base_dur` is `frun.prof[lev].duration`** (1268), not its local `e0.duration`. Its `e0` is the profile with `d_mean` removed (1201), and the two names invite a mix-up. In `lead_in` and `tail_follow` the two are the same profile, so only `following` is at risk.
- **d. The pass-specific skips must stay in their callers:**
  - `lead_in` skips the whole slot when `room <= 0` (1011), before `note_follow`.
  - `tail_follow` continues when `slow` is empty (1395).
  - The all-zero skip runs after `note_follow` in `lead_in` (1063) and with no `note_follow` in tail (1425). `following` has neither, by design.
- **e. `i == 0` returns:** `(0, a, 0)` and `(…, p_last_fat, …)` both equal `(0, xs[0], 0)` exactly, so `fit_one` can return `xs[0]`. That is fine.

All five tests the plan names exist (`timing/tests.rs` lines 64, 140, 435, 705, 734). Running `agent_cargo.py test --full` and the orchestrator's NYC figure diff is the right check.

The throat question is left alone: `following` keeps `INFINITY`, and the plan flags shared-terminal `throat` only as a separate behaviour question. Correct for a no-behaviour-change landing.

Line count: the net -100 to -125 is plausible. With four helpers instead of five plus a struct it comes out larger. Production lines will not grow either way.

gaps: (a) tail's `room <= 0` early return must stay outside `fit_one`, and `fit_one` must never return early on `room = 0`; (b) `FollowRetry` needs base holds and base stop holds, chosen per variant in tail; (c) `following`'s `base_dur` is `frun.prof[lev].duration`, not its local `e0`.

VERDICT: PASS WITH FIXES: state (a), (b) and (c) in the plan before building; optionally fold `unique_starts` and the key encode/decode into `cluster_follow` and inline `fit_behind`.
