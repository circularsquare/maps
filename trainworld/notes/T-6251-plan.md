# T-6251 plan: every move a train takes at a node is drawn joined (her Shanghai node 1943)

Cause: notes/T-6211-diagnosis2.md item 3; save decode: artifacts/trainworld/codex/t6211-review.md. Written against
master 341c7bcf9. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing was run.
For after the v0.5 beta.

## The open point, settled from the code: stub-turn table, and the shunt tables hold the same pairs
- Her two breaks (notes/T-6211.md): line 19 run 1 entry 0 -> 1 (1928 -> 1939), line 20 run 1 entry 79 -> 80 (1933 -> 1928).
  One is a run's **first** step and the other its **last**.
- A shunt step can be neither. `shunt_span` needs `k >= 2` and a way back after the reversal (`[a, h, h back, b]`,
  shunt.rs `shunt_span`). `steps_on_at`'s forward rule needs a reversal after `k`, and its backward rule one at `r >= 2` before it.
  Line 19's step 0 -> 1 could only be a shunt's in-step if path[0] were an own-way switch entry (`shunts_from` needs
  `track_of(p)`), and path[0] runs 1928 against its way.
- So `path_runs` accepts both steps through `steps_on` -> `stub_move_ok`: both legs come from **`stubs.moves`**.
  Line 19 is the arrival flavour's way out, `(flip(walk[0]), out)`. Line 20 is the far flavour's way in, `(inn, walk[0])`
  (stubturn.rs `stub_at`). Both are on node 1943's Y (`compile_stub_turns`' `y` case: a single paired with both tracks of 1928).
- The same `stub_at` call pushes **the identical pairs** into `shunt_out` (`(flip(p0), out)`, p0 = walk[0]) and into
  `shunt_in` (`(inn, p0)`) whenever the ways fit, and they must fit for the stub move to exist. So the fix has to read
  all three tables. A shunt's wrong-way leg at a Y with no stub walk is the same gap without the stub table.
- Not run on the save: no existing ignored test prints which table holds a pair, so a probe would have needed new code.

## Simplest model and invariant
- **Invariant (R9, I5):** every move a train may take between two track ends at a node is drawn joined. That includes
  a node-table move, a stub turn's move, and a shunt's wrong-way first leg.
- **Stored state stays as it is, one owner each.** The compile owns the own-way moves (`NodeTracks.moves`, `compile_node`).
  `compile_stub_turns` owns the wrong-way moves (`StubTurns.moves`, `shunt_in`, `shunt_out`). Both are rebuilt in the same
  derive pass (net/derive.rs: `compile_node` per touched node, then `compile_stub_turns`).
- **The fault is a reader building its own partial union.** `reached(.., None)` reads `nt.moves` only. `end_unusable`
  (R58) hand-builds a second union: `nt.moves` plus `stub_from`/`stub_move_ok`, with no shunt legs.
- **Fix: one function owns the question "which ends does end k exchange trains with at node n".**
  `Network::end_moves(n, k)` (compile.rs, beside `end_unusable`) returns the indices into `node_compiled(n).ends`
  that end k has a move to or from. A move counts if it is in `nt.moves`, or `stub_move_ok`, `stub_shunt_in_ok` or
  `stub_shunt_out_ok` holds between the arriving entry of one end and the leaving entry of the other. The entries are
  built as `end_unusable`'s `end_entry` builds them today: the closure moves into the helper.
- Check both ways for each other end `y != k` of the node: binary searches only. Turn moves stay out: `nt.turns`, and a
  stub turn's turn at R (same end, `y == k`). Neither reader wants them. R58 never looks at a station or a one-sided node, so leaving them out changes nothing there.
- `reached(.., None)` maps `end_moves(n, x)` to `(port, track)` and keeps its across-the-node filter. `end_unusable`
  becomes "used = `end_moves(n, k)` is not empty".
- **Why nothing simpler:** patching only `reached` leaves R58's copy, the one that already drifted (no shunt legs).
  The helper costs the same and folds that copy.
- **Why not one stored table** (wrong-way moves written into `NodeTracks`): the router and the line check need the kinds
  kept apart. Stub moves are steps (`steps_on`). Shunt legs are valid only inside a shunt's shape (`steps_on_at`).
  Facing and trailing legs stay apart so a shunt's way back never exits onto a facing leg (stubturn.rs `StubTurns`).
  Costs are keyed by entry pair (`stub_w`, `wrong_cost`). The stubturn.rs header keeps `track_of` strict on purpose. Merging
  would move the router (net/cycle.rs `next`/`search`), `steps_on_at` and `wrong_cost`: several landings, and the player
  would see no more than this read view gives.

## Readers (grep `\.moves\b` and the `stubs.`/`stub_*` calls in sim/src/track, tests left out), and whether each should see stub and shunt legs
Node-table moves (`NodeTracks.moves`, owner `compile.rs#compile_node`):
| file:line | reader | sees the legs? |
|---|---|---|
| ends.rs:129 | `reached(.., None)`, read by `leads_at` (and its `fan`) | **yes**: the fix |
| compile.rs:1168 | `end_unusable` (R58) | **yes**: reads `end_moves`, its own union goes |
| compile.rs:994 | `table_from` -> `moves_from`, `turns_from`, `move_ok`, `turn_ok` | no: the router's own-way steps. Stub and shunt legs are added by kind where they are priced (`stub_steps`, `shunts_from`) |
| compile.rs:863 | `track_moves` <- `passes_beside_track` (compile.rs:904-905) | no: whether parallel tracks running one way part and meet ahead |
| compile.rs:1098 | `port_moves` <- perdir.rs:98 | no: a two-port node served in one direction, own way |
| compile.rs:1114 | `node_move_places` <- capacity.rs:431 `junction_crosses`, crossing rule | no: which edits are refused and the flat-junction badge. A rule change, not this task |
| net/stations.rs:1614 | spread `Meets` crossing check | no: same crossing rule |
| net/derive.rs:517 | `ends_seen` (what lines read of a node, to find changed nodes) | no: node-table snapshot. A stub move changes with track far along W, so a per-node snapshot could not catch it anyway. Unverified lead, not filed |
| wasm/lines.rs:1297 | `track_steps` <- `hop_reaches` <- `first_blocked` (a refused line's reason) | no: diagnostic text for a refusal |
| compile.rs:572-590, 820 | building the table; `drop_moves` (test only) | n/a |

Stub and shunt tables (`StubTurns`, owner `stubturn.rs#compile_stub_turns`), all staying by kind:
| file:line | reader | sees the legs? |
|---|---|---|
| compile.rs:1171-1172 | `end_unusable` | moves into `end_moves` |
| net/validate.rs:341 | `steps_on` | already does (stub moves; shunt legs on purpose only in `steps_on_at`) |
| compile.rs:1071, 1086, 1092 | `shunts_from`, `shunt_ok`, `free_turn` | already do, by kind |
| shunt.rs:143 | `steps_on_at` | already does |
| net/cycle.rs:603-607 | router `next` (`stub_shunt_out`, `stub_steps`) | already does, priced |
| stubturn.rs:320-322 | `wrong_cost` | already does |
| net/cycle.rs:1154, net/stations.rs:850, net/validate.rs:543 | turns at R (`stub_moves`, `stub_turns_into`, `stub_from`) | turn-backs, not across-node moves: unchanged |
| platgoal.rs:64 `stub_arrivals`; `stub_leg_d` (`throat::section_directed`) | far-flavour arrivals at R; which derived edges carry a leg | unchanged: not moves between ends |
| wasm/polylines.rs:202-214 `lead_ends` | matches a lead by piece, end, the across track (`entry_track`, so wrong-way rows too) and offset | unchanged: picks up the new leads as they are |

## Deletes
- `end_unusable`'s `end_entry` closure and its `nt.moves` / `stub_from` / `stub_move_ok` union (it moves into `end_moves`).
- `reached`'s `nt.moves` filter in its `None` branch.

## What the player will see
Some junctions have a single track splitting onto both tracks of a one-way double, where trains turn back by running
the double the wrong way (her Shanghai node 1943). There, the wrong-way connection is now drawn as a short link from
the single's end across to the other track. The line follows it instead of jumping 4.7 m sideways. At 1943 that makes two links, one from each single, crossing over the double's end like a crossover drawn there.
A one-way single or paired end that trains use only through a shunt's wrong-way leg no longer shows the
unusable-track badge (R58), which matches what trains do. Nothing else changes: no route, timing or capacity reads `end_moves`.

## Edit time
- No whole-world scan in a loop. Per track end of a drawn node, `end_moves` makes up to about 8 binary searches into the
  sorted stub tables per other end at that node. `leads_at` already loops over those ends, and its `fan` closure calls `reached` per candidate.
- Do not use `stub_turns_into` (a full scan of `stubs.moves`). `compile_stub_turns` is untouched. No cache is added or skipped.

## Derived state
None new. `end_moves` reads `NodeTracks` and `StubTurns`, rebuilt together in each derive pass.

## Production files (--files)
- trainworld/sim/src/track/compile.rs#end_moves#end_unusable
- trainworld/sim/src/track/ends.rs#reached
- trainworld/docs/track-rules.md (R9 code column: add `compile.rs` `end_moves`. R58 sentence, 25 words, under the
  30-word cap `checks/track-rules.mjs` holds: "A paired track end or one-way single that no train move uses, either way, at a
  two-sided non-station node shows the converging or diverging badge." Its code column adds `end_moves` (node move,
  stub turn or shunt leg))
- trainworld/sim/src/track/wasm/stubturn_tests.rs#t6141_one_way_crossover_no_train_can_use_keeps_badge (see Tests)
- trainworld/docs/test-scenes.md ("Her saves": a row for `scratch/t6211/fetched/trainsworld-shanghai-dalex-day-8.save`, node 1943's wrong-way Y, T-6211/T-6251)

## Tests and done command
- Her Shanghai save, using the ignored test T-6211 used. It asserts no I1, I2 or I5 break since T-6211.
  Master's figure: two I5 breaks, both at node 1943 (notes/T-6211.md). Must now pass:
  `T6179_SAVE=<maps root>/artifacts/trainworld/scratch/t6211/fetched/trainsworld-shanghai-dalex-day-8.save venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6179_day324_loads_in_time -- --ignored --nocapture`
- The same test with no `T6179_SAVE` (her Asahikawa save, node 2183) still passes. About 205 s load.
- `t5531_real_saves_hold_invariants -- --ignored --nocapture`: NYC and Tallinn stay at 0 breaks and `same=true`.
- **R58 change is decided (orchestrator, 12-11: build it, no ack).** `t6141_one_way_crossover_no_train_can_use_keeps_badge`
  is wrong under it. With both crossovers flipped to way 2, `stub_at` puts `trail_b`'s end in `shunt_out` and `facing_a`'s
  in `shunt_in` (Neon check, notes/T-6251-check.md item 5). A train can then shunt past each switch and use the end.
  Rewrite it as `t6141_one_way_crossover_used_by_shunt_shows_no_badge`: same scene, both `node_unusable` asserts now 0.
  Add one assert that each end's pair is in the shunt table it names, so the test says why.
  The badge-kept case stays covered by `t3164_one_way_pieces_no_train_can_use` and
  `t6081_opposite_ways_join_shows_unusable_badge`.
- The lie `end_moves` tells: a shunt leg counts wherever the table holds it, even if a line's shunt would not fit there.
  Whether a shunt fits depends on the line (`shunt_m` from its stops), so no answer at the node level is truer.
- `agent_cargo.py test --full`. Watch the other R58 tests and the lead-count tests (conns_tests.rs, mend_tests.rs,
  crossover_tests.rs, trackflip_tests.rs `leads_at` asserts). If one changes outcome, stop and ask (CLAUDE.md "A test
  you wrote fails unexpectedly" applies to any test here), with which table's leg made the difference.
- No new unit scene: docs/test-scenes.md has none with a wrong-way Y. A hand-laid one would fight the editor, as T-6211's six runs showed.
- Gates: `node trainworld/checks/gates.mjs --change fix`. Budget row: Rust tests only. No route or capacity moves,
  so no figure diff and no benchmark.
- Changelog: one `--fix` item (lines no longer drawn apart where trains run a double the wrong way into a single). No player strings.

## Estimate and builder
45-60 min, Gemini Neon (track-rework). T-6211 and T-6205 each took about 82 min from launch to landing
(launches.jsonl, landings.jsonl). Most of T-6211's went on six reruns of a hand-made test that this plan does not
have. The code here is one small helper plus two readers. The real-save runs take about 4 min of that.

VERDICT: simplest
