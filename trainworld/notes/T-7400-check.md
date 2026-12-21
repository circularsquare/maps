1.
VERDICT: simplest
Computing the transitive crossover-to-branch move in [`compile.rs`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L656-L786) (`build_node_tracks`) from the crossover's single stored link (`onto`) and the host track's stored joins avoids storing a second pair across four laying paths, repairing old saves, or breaking the ~15 readers that expect a crossover's first/only link (e.g. `host_run` at [`compile.rs:873`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L873)). No old system or fallback is kept.

2. edit time ok
Work is local to the single node being compiled in [`compile.rs:752-770`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L752-L770) and only runs when one end is a crossover end (`onto[port].is_some()`). No whole-world scan, skipped cache, or whole-save work.

3. derived state: none
`NodeTracks` (`dg.nodes[i]`) is already rebuilt by `compile_node` -> `build_node_tracks` ([`compile.rs:648-654`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L648-L654)) whenever a node changes; no new cache, table, or copy is added.

4. visible: as asked
Matches `T-7400` in [`TASKS.md:691-694`](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L691-L694). No new UI, controls, or in-game text; making a branch automatically two-way is explicitly left out.

5. limits: ok
No fixed speed/memory stop rules, no removed penalties/limits/refusals, and 0 track-rule changes for T-7400. For the non-build `T-7401 after this` section: R13, R66, R33, R80, and D1 match [`docs/track-rules.md`](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L54-L158) as cited; the optional alternative D1 wording in [`T-7400-plan.md:157`](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7400-plan.md#L157) is **24 words** (plan says 22), still under the 30-word cap, single sentence, and <=1 condition (`checks/track-rules.mjs:10-12,111-118`).

6. gaps: `checks/gates.mjs` will reject the new test `t7400_crossover_and_branch_at_one_node_connect` as unnamed.
- **Track-rules gate failure (must fix in plan):** [`T-7400-plan.md:102`](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7400-plan.md#L102) claims `wasm/crossover_tests.rs` needs no rule-row change because R13 names the file. That is false: `wasm/crossover_tests.rs` is not in `UNKEYED` ([`checks/track-rules.mjs:153`](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L153)), and `unnamedNewTests` ([`checks/track-rules.mjs:145-147,162-173`](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L145-L173), enforced at [`checks/gates.mjs:188-191`](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L188-L191)) only counts explicitly named test functions, not bare file names. Both R9 ([`docs/track-rules.md:66`](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L66)) and R13 ([`docs/track-rules.md:77`](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L77)) already have 5 named tests (`MAX_TESTS = 5`). **Fix:** either replace one of the 5 named tests in R9 or R13 with `t7400_crossover_and_branch_at_one_node_connect` (and add `trainworld/docs/track-rules.md` to Production files), or fold the assertions into an existing named test in R9 or R13.
- **Verified OK:**
  - Readers of `build_node_tracks` ([`compile.rs:653`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L653), [`derived.rs:221`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L221)), `node_compiled`, and `linked_onto` match the plan's list; `ends.rs:440-476,673-692` (`reached` / `leads_at`) is unaffected for single-to-single moves.
  - All cited files/functions exist (`t7227_crossover_from_joint_to_mid_piece_both_orders` at [`answer_tests.rs:1688`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/answer_tests.rs#L1688), `moves` at [`crossover_tests.rs:32`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossover_tests.rs#L32), `wire_crossover_end` at [`manual_crossover.rs:54`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/manual_crossover.rs#L54), `pair_route_ends` at [`route.rs:1781`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1781)); changelog area `track` and `--fix` exist ([`tools/changelog.py:15,58`](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L15-L58)).
  - Commands (`agent_cargo.py test t7400`, `agent_cargo.py test --full`, `gates.mjs --change fix`, `changelog.py add`) are allowed by [`tools/worker_allowlist.py`](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L83-L88) and match the "Trip figures, sim" budget row ([`CLAUDE.md:188`](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188)).
  - Fixture copy and 2-run stop instruction are present ([`T-7400-plan.md:91-93`](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7400-plan.md#L91-L93)).

## Goals

- Task head tag in [`TASKS.md:691`](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L691) names no goal ids.
- goals: none further away (no new refusal or rollback; Track 3 and Track 7 remain true).

CHECK: PASS WITH FIXES
