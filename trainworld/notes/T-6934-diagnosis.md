# T-6934 diagnosis: why `t6934_platform_filled_part_offers_no_through_crossover` keeps failing

Read-only, 12-18, against the t6934 tree (uncommitted diff on 79255545d). Nothing was built or run.

## Cause (one line)
The fixture is at fault, not production. Five runs failed on fixture setup, each on a different slip. The 6th run,
with the current fixture, was refused by agent_cargo's six-in-a-row limit, so that fixture has never run. On top of that,
the plan's first expected result cannot hold on this fixture, and the last assertion's station order is fragile.

## Evidence
- `target/agent-cargo-runs.jsonl` and the git dir's `tw-test-record.jsonl`: runs 2-6 exit 101 (run_s 0.03-0.06 s, i.e.
  the early setup asserts), run 7 `refused` (RERUN_HARD = 6), then t6932's test passes. `agent-test.log` is the t6932 run.
  T-6934.md "Before rerun 2..6" lists the setup slips: turn/into candidates on `e_mid`, A/C placed mid-piece, island
  NoRoomToSpread, express without a platform at A/C, A/C spreading into `e_mid`. None of them reached the room claim.
- **Production agrees with the plan.** `net/propose.rs build_cands`: for `turn == false` the gate is
  `xo_room(e, d_window(entry_d(p)), slots) >= xo_least(e, slots)`. `wasm/turns.rs lay_on_part` uses the same window
  (`d_window(entry_d(p))`, same part as q) and the same slots. `wasm/crossovers.rs spot_on_piece_ex`'s aggressive pass
  takes `least = xo_least` and returns None when `xo_room < least`. `xo_room`/`xo_least` (net/xo_room.rs) are
  symmetric in slot order. No mismatch for plain straight rails. (The only place they could drift is `want_in` on
  non-plain rails, where the gap varies along the piece. That does not apply here.)
- **The fixture builds the right geometry.** `e_mid` is 210..580 m (370 m). B is a 360 m anchor at 395, so its own-track busy span
  is 3.5..366.5 local, plus SPLIT_ROOM 0..5 and 365..370 at the plain joints. So `xo_room` = 0 for every express pair, and the
  `xo_room < xo_least` loop should pass. A and C are dead-end node stations: `platform_reach` = the full 200 m
  (`net/stations.rs platform_reach`, port_count <= 1). That leaves 3.5 m on the 210 m `e_a`/`e_c` for any pair that includes
  express. So no crossover fits anywhere, and a refusal is the right answer.
- **Plan expectation wrong (assertion 1):** plan 2 says the strict proposer offers "no candidate on that piece". But
  plan 2 also keeps today's gate for turn, far and into candidates. On `e_mid` each part ends at a plain joint, so
  `bounded(u) && bounded(v)` is false and room = `corridor_run(e).len`, which passes `tight` (about 19.6 m). Turn/into
  candidates are therefore offered (rerun 3 saw 4 of them). The worker narrowed the check to "no through crossover",
  which matches the plan's invariant, but did it without asking.
- **Fragile (assertion 2):** the refusal now comes from `lay_input` refusing turn/into candidates. `refused` is
  overwritten each round, so it holds the last one (`turns.rs lay_input`). `no_room_stops` -> `stops_beside` gives the pair
  in travel order, so a candidate on the return run names (C, B) or (B, A). A line-end reversal names (C, C) or (A, A).
  The test (copied from t6932, where the name comes from `name_short`'s first short candidate on the outbound run)
  accepts only (A, B) or (B, C).

## Smallest fix
- Production: none.
- Fixture: none known to be needed. The current fixture should get one run (an orchestrator `--force`, since the worker is
  refused), with `issue_kinds()` and the laid candidates' kinds in the failure messages.
- Expected results, **these need the orchestrator's OK**:
  (a) Accept the narrowed assertion 1, "no through crossover on `e_mid`" in place of "no candidate". The plan's wording
  was wrong for its own scope.
  (b) Assertion 2: accept the adjacent pair in either order, which is what "the stations either side" says. If the
  run shows (C, C) or (A, A), that is a real different result. Report it, don't widen the check to cover it.
