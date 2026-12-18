# T-6932 diagnosis: `track::wasm::tests::reach_tests::t6932_short_crossover_room_refusal_names_stations`

**Premise:** the Express [A, C] is pinned to the no-platform track (key 0), and B at 400 m leaves 30 m either side,
below the proposer's room gate, so `propose_cycle` returns None.

**Observations** (3 runs with temporary prints, all removed):
1. The pins remove the line. `platform_stop` on a stop already at that platform is the Off click (`plan_click`
   step 1): `DIAG2 after pin 2 runs=[[RunStop { node: 3, .. }], []]`, then `DIAG2 after pin 3 runs=[[], []]`. The
   control `add_stop(B)` only set the first stop of an empty line. Step 1 then autofilled [A, B, C] from nothing,
   all Auto, and it closed on key 1 with `DIAG laid []`. The worker's suspicion is right.
2. Pinned properly, the room is still above the gate. Run 3 built the line by clicks on an empty line (as
   exact_tests.rs `t6080_reversed_double_keeps_its_way`), and it ran. `propose_cycle` still closed:
   `Candidate { part: 1, a_key: 0, b_key: 1, s0_dm: 630, s1_dm: 826, short: false }` plus two on part 2, each 19.6 m.
   The gate's `tight` is `s_len(4 m, curve_speed(MIN_RADIUS 25 m))` = 19.6 m. The test's `least` (`S_LEAST_V`,
   42.2 m) is the placer's floor (t6340). A and C sit at x 63 and 637, so room = 287 - 60 - 200 = 27 m, and
   19.6 <= 27 keeps the crossover. The gate does what the code says. 19.6-42.2 m is the placer's `NoRoom` case.
3. `set_tracks_way(.., &[3])` sets both ways (slot 0 already was). No track in the fixture is a one-way express;
   slot 2 is the one-way track.

**Next run (fixture only):**
- Copy t6080: `set_line_with_trains(l, &[], ..)`, then `platform_stop(l, st_a, 1, key)` and
  `platform_stop(l, st_c, 0, key)`. Never click a platform a stop already stands at.
- Assert `room < geom::s_len(TRACK_PITCH_M, geom::curve_speed(MIN_RADIUS))` (19.6 m) and drop `least`/`S_LEAST_V`.
  Read A's and C's node x after placing and put them about 270 m from B. That is 10 m of room at 400 m and 150 m at
  120 m for the control: e.g. `straight(3, 666.0, &[(10.0, "A"), (656.0, "C")])` with B at 333. If 400 m refuses
  there, use the longest length it takes that leaves under 19.6 m.
- Not proved (no run left): that nothing else closes the cycle under 19.6 m. `far_cand`'s room (`len - start_s`)
  runs to the piece end and does not stop at C's platform. It is only reached for turns.

VERDICT: fixture
