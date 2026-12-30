VERDICT: simplest

1. **Simpler model:** No simpler model exists for a count-first check plus conditional memo reuse: `Plan.memo` and `Plan::absorb` already exist ([overtake.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake.rs#L124), [overtake.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake.rs#L355-L369)), full `same_as` stays intact for `Arc<Plan>` sharing ([capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L1683-L1706)), and no second cache, saved state, or repair pass is added.
   rule: A rebuilt passing plan keeps its own locations and reuses a previous calculation's answer only when every timing, passing, and rate input to that calculation is unchanged; exceptions: none.

2. **Edit time:** edit time ok
   - The unknown (whether location-only plan misses cause the `sweep_held` cost) is isolated as step 1 before any production code is written.
   - Step 8 runs only for rebuilt plans that already missed `same_as` inside the existing `Capacity::update` loop ([capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L1682-L1706)), copying at most `MEMO = 16` entries (`overtake.rs:37`). Small fix: push `(at, p.clone())` into `kept` after absorbing so `Wait` resources sharing the same `Arc<Plan>` ([capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L1228)) do not repeat the scan per passing station.

3. **Derived state:** derived state: none
   - No new cache or derived table is introduced; step 8 only widens when the existing `Plan::absorb` copies into the existing `Plan.memo` ([overtake.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake.rs#L355-L369)).

4. **Visible extras:** visible: as asked
   - No UI, string, or answer change; capacity, holds, delays, hashes, and trip times stay identical.

5. **Limits / stop rules / refusals:** limits: ok
   - No fixed speed/memory limit, no loosened refusal or test limit, and no track-rule changes. (The unquantified stop rule in steps 6 and 9 is listed under fixes below.)

6. **Gaps:** gaps: 5 small fixes before launch
   - **Worker allowlist:** `node artifacts/trainworld/scratch/t8210/count.mjs ...` ([T-8210-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8210-plan.md#L32)) is refused for Gemini by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L250-L255) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L335-L337), which require the absolute main-tree path `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8210/count.mjs`. The other done commands (`agent_cargo.py`, `edit-work.mjs`, `gates.mjs`) are allowed and fit the Edit speed / Sim budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L120-L121)); note that if step 6 stops with no production change, skip `edit-work.mjs` and `test --full`.
   - **`count.mjs` adaptation bug (steps 1–2):** Removing lines 43–64 of [count.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8125/count.mjs#L43-L65) also deletes line 63, which prints `${g.toFixed(2)} G ${s.toFixed(1)} s`. Also line 65 runs `settle()` *after* `counts()` is read at line 38, so the driver must reset and read `counts()` around `settle()` to count click and settling separately.
   - **Go/no-go gate in steps 6 and 9:** Replace "most costly misses" / "materially reduce" with a concrete threshold, and intersect step 5's location-only class with step 4's warmed rate keys (a location-only miss on a previously unseen or evicted rate key will not be saved by `absorb`).
   - **Drifted line numbers on today's master:** T-8021 and T-7911 landing 6 did not change `overtake.rs` or `capacity.rs`'s plan-reuse block (all cited lines in [overtake.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake.rs#L338-L604) and [capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L1595-L1713) still match), but other citations drifted:
     - `world/history.rs:1738` → [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1783)
     - `service/build.rs:972–992` / `972–980` → [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L986-L1016) / [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L986-L995)
     - `world_tests.rs:453–470` → [world_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world_tests.rs#L481-L499)
     - `overtake/tests.rs:357–389` → [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake/tests.rs#L357-L396)
     - `notes/T-8125.md:92–107` → [T-8125.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8125.md#L122-L129)
   - **`kept` dedup in step 8:** Record absorbed plans in `kept` ([capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L1682-L1706)) so shared `Wait` resources don't rescan `old_plans`/`donor`.
   - Checked readers (`same_as`, `absorb`, `key_into`, `plans_of`), test count (0 new track tests; both extend existing tests in `overtake/tests.rs`), and fixtures (`shinkansen`, `player-big`): all clear.

## Goals

- T-8210 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L83).
- goals: none further away

## On the edge: is step 1 worth an agent's hour?

- **Yes, as a bounded count-first step (steps 1–6).** `sweep_held` has shown up repeatedly as a large chunk of `player-big` edit work, and nobody has yet measured why `Plan::outcome` misses after a crossover edit (location-only metadata vs. 1-ULP/real timing drift vs. new settle rates vs. full rebuilds). Spending ~1 hour to classify the misses prevents guessing blindly or building a useless cache.
- **Best-case share of an edit's wait on `player-big`:**
  - On the four slow crossover-laying waypoint clicks (`227 row 62/63`, `35 row 88/89`, 47.6–54.4 G each; [T-8125.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8125.md#L122-L129), [T-8125-plan-2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8125-plan-2.md#L93)): `sweep_held` is **15–17 G**, so **~28–34% of the click's WASM work at best** (assuming 100% avoidable; `fill_pass`'s ~1.5 G is untouched).
  - On settle work after busy-corridor clicks on `player-big`: `sweep_held` is **~50% of the 2–4 s post-click settle** on an exact stop click ([T-7864.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7864.md#L379-L380)) and **>50% of the ~10 s turnback click** ([track-lead.md](file:///C:/Users/anita/projects/maps/trainworld/notes/track-lead.md#L40)). On clicks that lay no crossover or touch no passing tracks, it saves **0%**.
- **What the count must show to build steps 7–8:**
  - Exact **location-only** mismatches (identical `(fast, slow)`, `start`, `spacing`, `points[i].slow`, `points[i].fast`, `points[i].passing`, `next`, differing only in `Plan::at` or `Point::{stop, node, at, fat}`) **whose requested rate key was already in the old plan's memo** must account for at least **~10% of the total click+settle G** on the slow clicks on today's master (roughly **≥ 5–6 G per slow click**, i.e., a third or more of `sweep_held`'s 15–17 G).
  - If the costly misses are instead mostly **new rates**, **changed `slow`/`fast` times** (even float drift), **genuinely new stretches**, or **`touched == None` full rebuilds**, stop at step 6 and publish the table without touching production code.

CHECK: PASS WITH FIXES
