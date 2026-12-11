# T-6124 plan: wrong-way running gets a real price (rules review S4)

Written 12-11 against master 5bbca6aa7. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`.
Nothing here was run. Her 12-11 on S4: "yes patch can go."

**From the plan check (notes/T-6124-check.md, PASS WITH FIXES):** (1) in `build_run`, apply `net.wrong_slow(psegs[i])`
only when `leg.is_none()`: a shunt shares the first piece of a long stub turn and would otherwise be capped to 40 km/h
though it turns within 440 m and is priced at full speed. (2) `StubTurns::slow` holds f64s, so sort and dedup by the
PathEntry key (`sort_unstable_by`, `dedup_by_key`). R62's wording waits for her OK (ask a-2026-12-11-5); launch after it.

## Simplest model and invariant
- **Invariant (one sentence):** a train runs against its track's way at the track's own speed within `THROAT_MAX_M`
  (450 m) of where it turns back, and at `WRONG_WAY_V` (40 km/h) farther out; the router prices exactly the seconds
  that cap adds, read from the same stored stretch the service caps.
- **Stored once:** `compile_stub_turns` already walks every stub turn's W (crossover X to turn point R). It now also stores,
  per wrong-way leg, the chainage window that lies more than 450 m from R (measured along the whole walk), and per W
  the extra seconds that window costs (`StubW::slow_s`). `build_run` caps its speed limits to 40 km/h in that window;
  `wrong_cost` and `stub_steps` add `slow_s`. Nothing is worked out twice.
- **Why it's real:** a terminal throat is signalled both ways, so turning moves inside it run at line speed. Past it the
  track is signalled one way only, and a train against it runs on sight. Rule books cap that at about 40 km/h
  (Germany's "on sight" 40 km/h, North America's restricted speed 20 mph); from memory, not checked in this plan.
  40 km/h is also the game's lowest speed limit (`EDGE_LIMIT_MIN`).
- **What goes:** `wrong_s` (20 s per 450 m, `XO_TIE_S` borrowed from D1 and `THROAT_MAX_M` from capacity) and the
  400 m reuse cap (`NEW_XO_REUSE_MAX_M`, `CycleRuns::fresh`, D6).
- **Shunts need no exception.** A shunt reverses a train length plus 40 m past its switch, at most 440 m. So its
  wrong-way legs always lie within 450 m of the turn, and the rule leaves them at full speed.
- **Why nothing simpler works:**
  - Any time penalty the trains don't actually run is the borrowed price again.
  - Capping only in the router, or only in the service, makes the router's choice disagree with what trains do.
  - Slowing the whole W once it is longer than the throat (the capacity model's `throat()` test) is simpler by one
    window computation. But it adds a cliff: a crossover moved from 440 m to 460 m behind a terminus jumps from free
    to +31 s. It also drops hand-drawn crossovers past 450 m from the game's choices, where today they are kept up to
    about 900 m. Rejected, but it is the fallback if she wants no sharing past the throat (see the ask).

## What the 400 m cap was holding up, and why the real price replaces it
- **What it blocked.** A game-laid crossover costs 20 s (D1), and wrong-way running cost 20 s per 450 m past the throat.
  So on a short line, the crossover the game had just laid for one end could also turn the other end's trains, as
  long as they ran less than about 900 m the wrong way. The line got one crossover, and trains ran most of its length
  the wrong way at full speed for a made-up 10-20 s.
- **The cap** (her 12-04 Option 2): a crossover laid in the same plan may not turn another station's trains from more
  than 400 m away. It held only during the plan that laid the crossover. A hand-drawn crossover in the same spot, or
  the same one on the next reroute, was not limited, so one layout could route two ways depending on who laid the
  crossover and when.
- **Why the real price replaces it:**
  - Sharing a crossover now costs what the train really loses: 0.0675 s for each metre past 450 m on 160 km/h track,
    and the capacity model already counts that stretch as single track.
  - On 160 km/h track that passes D1's 20 s at about 750 m of wrong-way running, so the cap's 900 m case lays its own
    crossover by price alone.
  - Under about 750 m, sharing really is quicker by the game's own crossover price, and the trains really do run it
    slowly. If she wants fewer shared crossovers, D1's 20 s is the setting to change, not a distance cap.

## Changes
- **params.rs:** new `WRONG_WAY_V` (40 km/h), with its basis in the doc comment.
- **stubturn.rs**
  - Module doc: the new rule replaces the `XO_TIE_S`/`wrong_s` sentences.
  - `wrong_s` goes. In its place:
    - `wrong_way_extra_s(m, v)`: m metres at `min(v, WRONG_WAY_V)` minus the same at v.
    - One helper that, given the walk's stretches in order toward R as (metres, wrong-way?), returns each stretch's
      metres farther than `THROAT_MAX_M` from R. `stub_at` and `far_cand` both use it, so "450 m from the turn" has
      one owner.
  - `StubTurns`: new sorted `slow: Vec<(PathEntry, [f64; 2])>`, keyed by each stub leg as the train runs it (the entry
    `legs` holds), with the window in piece chainage. Shunt legs (`push_plain_legs`) get none.
  - `stub_at`:
    - Run the helper over the whole `walk`, two-way pieces included.
    - For each one-way leg with slow metres, push the window at its X end.
    - `StubW::slow_s` is the sum over those windows of `wrong_way_extra_s` per `edge_limits` interval, the same
      intervals `piece_time` reads.
    - Compute limits only for walks longer than 450 m.
  - `StubW`:
    - `single` goes (its only reader is the cap).
    - `len` goes if nothing but tests reads it; `w_len_at` then reads `slow_s`.
  - `compile_stub_turns`: sort and dedup `slow`.
  - `wrong_cost`, `stub_steps`: add `w.slow_s` where they added `wrong_s(w.len)`.
  - New reader `Network::wrong_slow(p) -> Option<[f64; 2]>`: a binary search, like `entry_track`.
- **service/build.rs `build_run`:** after `lims` is computed for seg i, where `net.wrong_slow(psegs[i])` is Some, pass
  `lims` through `geom::cap_limits` with `(a, b, WRONG_WAY_V)`. Its window is in piece chainage, the same frame as
  `lims`.
- **net/propose.rs `far_cand`:** keep each piece's (room, wrong-way?) as it walks. Replace `wrong_s(wrong)` with the
  helper's slow metres times `wrong_way_extra_s` at its `v`.
- **net/cycle.rs:** delete `NEW_XO_REUSE_MAX_M`, the `reused` closure in `next` (and its `.filter` term), and
  `CycleRuns::fresh` with its doc. `next`'s doc loses "and skip the reuse cap".
- **wasm/turns.rs:**
  - `lay_input`: delete `turned_at` and the `fresh` vec, and build `runs` with plain `inp.runs()`.
  - `lay_candidate` returns `Result<(), (u32, u32)>`. The stop it returned fed only `turned_at`.
- **throat.rs:** `THROAT_MAX_M` doc: "where running wrong-way slows to `WRONG_WAY_V` (`stubturn`)". No logic change;
  capacity is untouched.
- **Docs:**
  - `trainworld/docs/track-rules.md`: the price bullet, a new row (next free R number, R62 at writing), and D6 deleted.
    Wording below.
  - `trainworld/DECISIONS.md` line 69: one dated sentence. The 12-03/12-04 price and Option 2 are replaced by the
    40 km/h rule (T-6124), with what it changes.

## Deletes
- `stubturn::wrong_s`; `StubW::single` (and `len` if test-only)
- `cycle.rs` `NEW_XO_REUSE_MAX_M`, the `reused` closure, `CycleRuns::fresh`
- `turns.rs` `turned_at`, the `fresh` vec, `lay_candidate`'s returned stop
- `fresh: &[]` in every `CycleRuns` literal (listed below)
- track-rules.md row D6
- `wrongway_tests.rs` `t5424_new_crossover_not_shared_past_reuse_max` (replaced)

## Readers, from a search
- **`wrong_s`:**
  - Production: stubturn.rs:57 (definition), :286, :300; net/propose.rs:174.
  - Tests: net/cycle_tests.rs:226; wasm/stubturn_tests.rs:333; wasm/wrongway_tests.rs:8, :37, :96.
  - Doc comments: throat.rs:9; stubturn.rs:9-12, :55; wasm/crossover_tests.rs:875; wasm/stubturn_tests.rs:120, :328.
- **`StubW` fields:**
  - `len`: stubturn.rs:166, :286, :300; cycle.rs:584; wrongway_tests.rs:12.
  - `single`: cycle.rs:584 only.
  - `r`: cycle.rs:584; wrongway_tests.rs:12.
- **`NEW_XO_REUSE_MAX_M`:** cycle.rs:287, :336, :584; wrongway_tests.rs:3, :119; track-rules.md:145.
- **`CycleRuns::fresh`:**
  - Production: cycle.rs:152 `runs`, :288, :584, :847 `plain_cycle`, :871 `fixture_path`; wasm/turns.rs:235-236.
  - Tests:
    - net/cycle_tests.rs:171, :203, :258, :376, :425, :479, :543, :596
    - wasm/balloon_tests.rs:216, :282, :330, :360, :416, :594
    - wasm/stubturn_tests.rs:42, :54, :348
    - wasm/wrongway_tests.rs:75
    - wasm/turn_tests.rs:158
    - world/impact_tests.rs:157
    - save/tests.rs:2168
- **`lay_candidate`:** turns.rs:102 (definition), :265 (only caller); `turned_at`: turns.rs:231, :235, :271-272.
- **`StubTurns::legs` (unchanged; `slow` sits beside it):** stubturn.rs:92-93, :132, :172, :178, :243, :318.
- **Speed limits of a run:** service/build.rs:101-118 is the one place a run's limits are made. Everything timed from
  the run (profile, capacity running time, demand) reads them from there.
- **Owner:** `stubturn.rs` owns the slow windows and `slow_s`; `build_run` and the router only read them.

## What the player will see
- **Turns on a far crossover or a long tail get slower.** A train that turns back by running down a track against its
  way, more than 450 m from where it turns, now visibly slows to 40 km/h for the part past 450 m. Its line's round
  trip gets longer by the real time.
- **Hand-drawn crossovers 750-900 m behind a terminus are no longer used** when the game may lay crossovers. On
  160 km/h track it lays one at the platform instead. Up to about 750 m they are still used; on tram track, up to about
  900 m.
- **Short lines may share one game-laid crossover.** A line whose two ends are less than about 900 m apart may now get
  one crossover where the 400 m cap made it lay two. Its trains then run the wrong way slowly, and its capacity shows
  the single-track stretch.
- **No new controls or strings.** One changelog item: trains running against a track's way, far from where they turn,
  slow to 40 km/h.
- **Ack:** this changes how lines route and what track the game lays, so the orchestrator files an ack beside the
  wording approval.

## Rule wording for Anita
- **New row (R62, kind "rule", in "Turnbacks and auto-laid crossovers"):**
  > A train running against its track's way goes at most 40 km/h once it is more than 450 m from where it turns back.
  - 23 words, one condition.
  - Code: `stubturn.rs` `stub_at`, `wrong_cost`; `service/build.rs` `build_run`; `params.rs` `WRONG_WAY_V`.
  - Check: `wasm/wrongway_tests.rs`.
- **Price bullet** (replaces "Wrong-way running costs 20 s per 450 m past a station's throat; it gets a real price later
  (target: T-6124)."):
  > Running against a track's way costs only the time it really takes (`R62`).
- **D6:** deleted.

## Edit time
- No whole-world scan in a loop.
  - `compile_stub_turns` already walks each stub once per compile. It adds `edge_limits` only on walks longer than 450 m.
  - `build_run` adds one binary search per seg into a short sorted vec.
  - The router reads a stored number.
- No cache is skipped. A slow window depends only on the pieces of W, which are on the line's own path, so any change
  to it already rebuilds that line.

## Derived state
- Only `StubTurns::slow` and `StubW::slow_s`. Like the rest of `StubTurns`, both are rebuilt whole at the end of every
  compile, so nothing has to be kept in sync elsewhere.

## Tests (what each must show)
Expected numbers are at 160 km/h, where extra = (metres past 450) x 0.0675 s. Check `v_cap` on `double()` first.
- **wrongway_tests.rs**
  - `t5424_wrong_way_cost_scales_past_throat` (rename t6124_...): d = 300, 450, 650, 800, 1200, 1800 gives `slow_s`
    0, 0, ~13.5, ~23.6, ~50.6, ~91 s. The drawn crossover is used for 300, 450 and 650; a candidate is laid for 800
    and up. 800 flips from master.
  - `t5424_slow_drawn_xo` (Δ ≈ 10 s): 550 m is used (~6.8 s); 800 m is not. 600 sits on the edge, so move it.
  - `t5424_drawn_xo_honoured_on_tram`: still used at 800 m (~14.7 s at 75 km/h). Fix its doc: the price now scales
    with the track's speed.
  - `t5424_two_way_piece_free`: W 1,000 m. Only the one-way 150 m farther than 450 m from E is slow (~10 s). The 700 m
    two-way piece and the 150 m near E are free.
  - `t5424_no_distant_wrong_way_with_tail`: unchanged.
  - New `t6124_shared_crossover_only_while_quicker` (replaces the reuse-cap test), with `double()` and two stations:
    - Where B's W is about 600 m, the line gets one game-laid crossover.
    - Where it is about 1,100 m, each end lays its own.
    - A hand-drawn one between them serves both, as before.
    - Assert each count against `slow_s < XO_TIE_S` read off the net, not a typed distance.
  - New `t6124_train_runs_wrong_way_at_40_past_450`: a built line turning via a crossover about 1,200 m behind its
    terminus (`behind_e`).
    - The run's profile tops out at 40 km/h on the wrong-way stretch farther than 450 m from E (`profile::v_max`).
    - It runs above 40 km/h inside those 450 m.
- **net/cycle_tests.rs `t5424_cost_identity`:** `cost_s` = running + turns + the sum of `slow_s` over the stub turns
  used.
- **stubturn_tests.rs** `t5415_candidates_disabled_are_not_laid` and `t5415_leftover_split_room`: the floor uses
  `slow_s` read off the net. Doc numbers at :120 and :328 change.
- **May move:** crossover_tests.rs `t5228_third_track_bay_turnback_at_through_station` and
  `t5294_no_cross_corridor_auto_xo_and_multi_line_terminus_paired_track`. They changed under T-5424 because an earlier
  line's crossover was reused within about 900 m (notes/T-5424.md "Still changed").
- **Stop rule:** if any test above fails other than as predicted, stop and report it (test, expected, got, W and
  `slow_s`). Don't edit its expectations.

## Production files
- trainworld/sim/src/track/params.rs#WRONG_WAY_V
- trainworld/sim/src/track/stubturn.rs#StubTurns#StubW#wrong_s#compile_stub_turns#stub_at#wrong_cost#stub_steps (module doc; new helpers and `wrong_slow` beside `stub_w`)
- trainworld/sim/src/track/throat.rs#THROAT_MAX_M
- trainworld/sim/src/track/service/build.rs#build_run
- trainworld/sim/src/track/net/propose.rs#far_cand
- trainworld/sim/src/track/net/cycle.rs#CycleRuns#NEW_XO_REUSE_MAX_M#next#runs#plain_cycle#fixture_path
- trainworld/sim/src/track/wasm/turns.rs#lay_candidate#lay_input
- trainworld/sim/src/track/wasm/wrongway_tests.rs#*
- trainworld/sim/src/track/net/cycle_tests.rs#t5424_cost_identity#t5415_circles_carry_on#t5415_settle_cap_per_call#teardrop_cycle#t6021_a_rerouted_balloon_reverses_at_mid_when_quicker#t6021_exact_loops_keep_no_partway#t5672_stand_at_unifies_router_settle_and_cost
- trainworld/sim/src/track/wasm/stubturn_tests.rs#cycle_back#propose_back#t5415_candidates_disabled_are_not_laid#t5415_leftover_split_room
- trainworld/sim/src/track/wasm/balloon_tests.rs#t5695_run_end_turnaround_counted_once#t6027_a_change_of_ends_costs_what_the_train_stands#t5788_balloon_first_stop_stands_at_arrival#t5683_end_walk_after_tail_turn_walks_past_first_stop
- trainworld/sim/src/track/wasm/turn_tests.rs#a_loop_past_the_end_stop_turns_at_the_end_stop
- trainworld/sim/src/track/world/impact_tests.rs#line4_fixture
- trainworld/sim/src/track/save/tests.rs#t5729_balloon_flag_stored_saved_and_migrated
- trainworld/sim/src/track/wasm/crossover_tests.rs (doc comment at :875 only; and t5228/t5294 only if they move as predicted)
- trainworld/docs/track-rules.md, trainworld/DECISIONS.md

## Done command, fixture, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `node trainworld/checks/gates.mjs --change feature`
- **Fixtures:** `wrongway_tests.rs` `behind_e` and `double`/`station`/`draw_xo` (from `stubturn_tests.rs`). No new
  scene.
- **Budget row:** "Trip figures, sim", with `--full`, since this moves routes and train times. No WASM build or game
  check is needed (no app change). The orchestrator runs the NYC figure diff at landing. Watch for lines that turn on
  a crossover more than 450 m out.

## Estimate
- **Similar:** T-6040 (a router rule plus its tests, +164/-71) took 86 min from launch to landing (launches.jsonl:645,
  landings.jsonl:456). T-5424 itself built this machinery.
- **This task:** about +130/-110 lines, about 25 of them mechanical `fresh: &[]` deletions.
- **80-90 min, Gemini Neon** (track work).
- **Overlap with open trees:** t6107 edits `service/build.rs` `build_line`, not `build_run` (merge only). t6111 edits
  track-rules.md row R13 (no clash).

VERDICT: simplest
edit time ok
derived state: StubTurns::slow and StubW::slow_s, rebuilt whole each compile
visible: slower long wrong-way turns; drawn crossovers 750-900 m out no longer kept when auto crossovers are on; short lines under about 900 m may share one game-laid crossover
gaps: the 40 km/h figure is from memory of rule books (no web check); the whole-stretch fallback is ready if she wants no sharing past the throat
