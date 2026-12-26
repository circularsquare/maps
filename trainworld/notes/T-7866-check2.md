VERDICT: simplest

1. **Simplicity & rule:** Replaces `hop_time`'s per-hop 2 km local-street ends with `BUS_STOP_LOCAL_M` (500 m) while keeping `CAR_LOCAL_M` (2 km) from the line's first and last stop offsets and keeping the existing 10 km highway threshold (`CAR_LOCAL_M + CAR_END_M`). No old model or fallback is kept, and `stale_weekend_lines` drops its weekday-headway fallback and headway/count split.
   - **Checked cases:**
     - *No line gets slower:* for any `first <= a <= b <= last`, `local_a = 500.max(first + 2000 - a) <= 2000` and `local_b = 500.max(b - (last - 2000)) <= 2000`, so the local interval is a subset of master's, the highway interval `[a + 10_000, b - 10_000]` is identical to master's ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L1381-L1387)), and `main_bus_kmh_at >= street_bus_kmh_at` everywhere ([streets.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/streets.rs#L56-L104)).
     - *Stop within 2 km of an end:* e.g. at 500 m from `first`, `[0, 500]` is all local and `[500, 2000]` stays local (`a1 = max(1000, 2000) = 2000`), adding only `BUS_STOP_S` on hops `<= 20 km` and transitioning continuously across 1.5–2.0 km.
     - *Stops closer than 1 km:* `a1 >= a + 500` and `b1 <= b - 500`, so `a1 >= b1` whenever `b - a <= 1000` (all local); 400 m spacing still matches `auto_time` anywhere on the line.
     - *Lines that turn back partway:* buses have no short-turn variants (`turn: vec![false; n]` in [service/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L642-L654)); `first_off` (T-4380) already inserts `0.0` / pushes `len` ([service/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L619-L632)).
   - rule: A bus runs on local streets within 2 km of either end of the line and 500 m of any stop between, on highway beyond 10 km from both of a hop's stops, and on main roads elsewhere; exceptions: automatic stops use `auto_time` (all local, same as 400 m spacing — keep, existing path), busways keep busway speed (keep, existing rule), and a circle's start/closing point acts as a line end so it gets 2 km of local streets on each side ([service/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L676-L681) — keep, avoids a circle-only branch in `hop_time`).

2. **edit time ok**
   `Pace::hop_time` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L1381-L1387)) still integrates at most 5 stretches per hop (1 when all local). `stale_weekend_lines` runs only on load ([world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L408)) and settles a changed save once.

3. **derived state: none**
   `hop_time` is computed on the fly in `run_profile` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L1466)). No new saved field, cache, or table.

4. **visible: as asked**
   Anita approved 500 m for 0.6 and keeping the 20 km highway rule ([T-7866-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7866-plan.md#L6-L7)). No line gets slower; the weekend fix only stops faster headway+count-override lines from running stale weekend rates on load. Changelog and wiki wording are drafted for review with no in-game string changes.

5. **limits: ok**
   Stop rules ([T-7866-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7866-plan.md#L63-L64)) use no fixed speed or memory numbers. No existing expected test result changes (checked all `hop_time` / `spaced_profile` / `profile_cut` tests in [bus/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus/tests.rs#L99-L181) and [L337-L372](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus/tests.rs#L337-L372)). No track rule rows in `docs/track-rules.md` are touched.

6. **gaps: one edge case in the `stale_weekend_lines` rewrite (mixed slots)**
   - **Readers & commands verified:** all callers of `hop_time`, `run_profile`/`profile_cut`, `CAR_LOCAL_M`, `CAR_END_M`, `count_fleet` ([net/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L532), [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1456)), and `stale_weekend_lines` ([world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L408), `tests.rs:1805,1807`, `world_tests.rs:254,263,287`, `wasm/t1071_tests.rs:977,997,999,1003`) match section 3. `settled_line(l)` ([world/settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L399)) already excludes daily lines and lines without `line_trains`. All section 9 commands match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279-L306) and the "Trip figures, sim" budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L120)), and no new test functions are added (three existing tests are extended).
   - **Fix (mixed slots in `stale_weekend_lines`, [world/settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L751-L772)):** On master, headway lines skip mixed slots (`self.net.mixed(l, lev).is_none()`, `:754`) and count lines read `most_at(l, lev, counts)` via `count_fleet` ([net/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L183-L188), [L537](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L537)). In the per-slot rewrite, specify that:
     1. When `mixed(l, lev)` is `Some(w)` and `weekend_auto(l)` has `a[k] > 0` for any place `k` with `w[k] > 0.0`, skip the slot (do not fall through to the count check, which would compare a headway-governed rate against the full train count and falsely flag valid headway lines with spare trains as stale on every load).
     2. For slots that take the count check, read the slot's count with `most_at` (making `most_at` `pub(crate)` or matching its max over `w[k] > 0.0`), not just `counts[place]`, to preserve master's behaviour on mixed count slots.

## Goals

- Task head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L369) names no `GOALS.md` goal.
- goals: none further away (Saves 1 in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L47) holds: existing bus lines keep running and no line slows down).

CHECK: PASS WITH FIXES
