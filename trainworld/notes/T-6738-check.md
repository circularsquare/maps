VERDICT: simplest
Removing duplicate evaluations of the same distance, piece centre, and rail offset within a single `run_samples` call ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L189-L213), [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L804-L826), [bends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/bends.rs#L61-L81), [drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L166-L171)) is the simplest model: bit-for-bit identical output, no state kept past the call, and no rule changes.

2. edit time ok
No scan is added, no cache is skipped, and no whole-save work is done per edit. Ranged `run_samples` calls during edits ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L96-L105)) get the same per-call reduction.

3. derived state: none
The pre-sampled `Vec<SamplePt>` and `RunSampler`'s `Cell<usize>` entry cursor live only for one `run_samples` call, matching `RunSampler::pairs` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L786-L795)).

4. visible: as asked
Output is bit-for-bit identical (Sterbenz guarantees `d0 + ((k+1)*step).min(len) - d0 == ((k+1)*step).min(len)` for `k >= 1`, and `k == 0` is exact; sharing centre/sin/cos/k when `partner.e == entry.rail.e` performs the exact same arithmetic as [drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L166-L171)). No new player text or visible behaviour change.

4b. limits: ok
All stop rules compare against master's WASM or base dist in the same session ([T-6269-L4-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-L4-plan.md#L58-L66)). No fixed speed/memory threshold is used, and no penalty, rule, or test limit is removed.

5. gaps: two minor omissions and one missing Step 0 gate
- **Readers table**: `run_samples` also has test callers at [answer_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/answer_tests.rs#L497) (`:497, :510`) and [t4116_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/t4116_tests.rs#L21) (`:21, :80`). None break since `run_samples`'s signature and output are unchanged. All other readers (`bends_sided_in`, `run_sampler`, `sample_with_heading`, `Rail::pos_at`) match `git grep`.
- **Step 0 script detail**: pass `0xffffffff` (as in [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L97)) for `MAX` in the JS hash script so `wasm-bindgen`'s `usize` conversion doesn't wrap/fail. Fixtures (`resaved-nyc.save`, `resaved-tokyo.save`, `t6269_laps.mjs`, `profileL3.mjs`) are all present.
- **No Step 0 bail-out gate**: master's `run_samples` cost after T-6480/T-6201 is unknown; if Step 0 shows `run_samples` is too small to matter, the plan has no stop rule telling the worker to stop after Step 0 and hand back the profile.
- **No new mode/option/setting** and **no edit pricing/charging** touched.

6. goal P2 still untrue: NYC's first map still has ~1.5 s to close against v0.4.7.2 (Tokyo ~2.5 s), browser first-map verification against v0.4.7.2 has not run yet, and edits/other saves are outside this landing; held by T-6269, T-6596, T-6260, T-6595 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L125-L137), [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L34)).
goals: none further away

**Is ~2-3% of NYC's first map worth one landing?**
Marginal at 2-3% (0.2-0.25 s of 9.5 s): that sits inside browser `perf_bench --runs 2` noise (earlier spreads were 133-290 ms even in Node, [T-6269.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269.md#L112-L153)), and spending a 45-60 min worker + a 4-core bench builder run for 2-3% is thin against the remaining ~1.5 s NYC / ~2.5 s Tokyo gap. However, because T-6480/T-6201 switched `run_samples` from centre lines to lead-moved rails + partner lookups, master's `run_samples` may now be noticeably larger than the old 0.5-0.6 s `run_bends`, and the edit itself is very low-risk and clean. Fix: add a Step 0 gate (e.g., if `run_samples` is under ~0.5 s in Node on both saves, stop after Step 0 and report the profile so the orchestrator can pick a bigger cut or fold in the straight-interval skip).

CHECK: PASS WITH FIXES
