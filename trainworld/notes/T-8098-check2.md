### Status of the four points from [T-8098-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8098-check.md)
1. **Move grouping & deletions:** Settled. Step 4 groups [capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L492-L584) `build_nodes` by `(end_side0, end_side1)`, so step 6 cleanly deletes `move_at`, `d_move_at`, and `node_move_places`.
2. **Edit time (`chord_hits` on branches):** Settled. Case 1 (pieces sharing a starting track) runs zero `chord_hits`, matching master's `together` short-circuit ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L746-L750)).
3. **Derived-state invalidation (`ends_seen`/`same_end`):** Settled. Step 3 adds the pair order to `ends_seen`/`same_end` ([net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L755-L800)); note `built_ends` ([net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L775-L791)) will carry/filter the field too.
4. **Lost crossings & readers:** Partly settled. Case 1 fixes gentle branches and 50 m pieces that share a starting track, and `wasm/kept.rs:937` plus `wasm/conns_tests.rs:509-526` are now included. **Still open:** Case 2's 200 m cap can still lose real crossings against `parts_across`, and two test crossing readers are misclassified or missing (see Q6).

---

1.
VERDICT: simplest
   - Single owner `Network::moves_cross` with pairwise end order in `NodeTracks`, keeping `pos`/`rank` untouched for `net/conns.rs` and straight-on choice while deleting `move_at`, `d_move_at`, `node_move_places`, and all six inline products.
   - rule: Two moves through a junction wait for each other only when their drawn rails swap sides across the junction; exceptions:
     - linked crossover ends (`linked_onto`) compare at the drawn place of the track they leave (keep — their crossing of other tracks is counted as a diamond, [compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1225-L1231));
     - pieces sharing a starting track order whole-piece by the side they part to, falling back to `rank` if they never part or lack shape (keep — preserves crossings on gentle HSR branches and short pieces);
     - 200 m `chord_hits` cap on pieces that start apart (fix in Q6 — can drop real crossings past 200 m where `parts_across` suppresses `find_crossings`).

2. edit time ok
   - Ordinary branches (Case 1) run zero `chord_hits`, only two rail samples; 2-piece sides do the same `chord_hits` work as master ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L746-L761)), and only 3+-piece sides with apart pieces add pairs, verified by step 5's `chord_hits` count and `edit-work.mjs` on typical and big.

3. derived state: pairwise end-order table in `NodeTracks` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L260-L269)) for 3+-port nodes, refreshed in `build_node_tracks` via `compile_node` and compared in `ends_seen`/`same_end` ([net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L755-L800)).
   - Computing it once per compiled node avoids repeating `chord_hits` in all six crossing readers (`junction_crosses`, `build_nodes`, `move_conflicts`, `kept::pairs_at`, `continues_across`, `bp_branch_touches_keys`).

4. visible: as asked.
   - Removes false waits, junction marks, and flyover offers where rails never cross; card text/UI fixes remain deferred.

5. limits: ok.
   - Both stop thresholds (2× `chord_hits` on load, 1% in `edit-work.mjs`) compare against master in the same run; R84 wording in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L68) stays unchanged (22 words ≤ 30) and no refusal or penalty is removed.

6. gaps:
   - **Real crossing still lost in Case 2 (> 200 m) due to `parts_across`:** On a quad or wide throat where Piece A (e.g. tracks 1–2) continues straight and Piece B (e.g. tracks 3–4 or track 4) curves gently left across Piece A, they **start apart** (Case 2) and cross beyond 200 m (320 km/h HSR $R = 7{,}183\text{ m}$ crosses 4/8/12 m at 240/339/415 m; 200 km/h crosses 8 m at 212 m; 160 km/h crosses 12 m at 208 m). Case 2's 200 m cap sees 0 `chord_hits` and reports no crossing, while `find_crossings` ([net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L637-L643)) calls `parts_across` ([net/rail_end.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/rail_end.rs#L102-L114)), which skips the flat crossing assuming the junction counts it. **Fix:** in Case 2, either don't cap `chord_hits` at 200 m (or run a fallback check for apart pieces whose centre lines part across each other past 200 m), or restrict `parts_across` so crossings past 200 m between apart-starting pieces become flat crossings in `find_crossings`.
   - **Fallback & 3-cycles:** Case 3 (`p.rank`, [net/derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L478-L480)) is a well-defined strict total order on ports per side, and `moves_cross` never sorts by pair order so a cycle cannot panic. However, mixing Case 1 (unbounded parting direction) with Case 2 (200 m cap) **does** produce a 3-cycle (`B < A0 < C < B` when `A0` is at −6 m, `C` at 0 m, `A1` & `B` start at +6 m, and `B` curves gently left, crossing `C` at 250 m), which is the same lost-crossing bug on `(C, B)`. Fixing the Case 2 > 200 m hole also eliminates that disagreement.
   - **Case 1 parting measurement unspecified:** State the reference frame for "the side it parts to" at `d = min(len_a, len_b, 200 m)` (rail normal/tangent, not node heading, which flips left/right past 90° on tight tram/metro curves) and how to pick the rail pair when multiple rails start together (e.g. double off double). Also note [compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L729) only populates `drawn[j]` when `count[side] > 1`, so `linked_onto` needs its target's drawn place even when the target's side has 1 piece.
   - **Two test crossing readers:**
     - [wasm/conns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/conns_tests.rs#L124-L132) (`has_crossing_move`) is listed under "`pos`, staying" ([T-8098-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8098-plan.md#L84)), but it computes `(x.0 - y.0) * (x.1 - y.1) < 0.0` ("same check `capacity::move_conflicts` runs") — move it to `moves_cross` (or `junction_crosses`).
     - [wasm/lane_preview_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lane_preview_tests.rs#L473-L488) checks `(q1 - q2) * (e1 - e2) > 0.0` on `ef.pos, et.pos` for quad moves not crossing — missing from Readers and Production files.
   - All production callers of `node_move_places` ([capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L367)), `move_at` ([derived.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L628), [wasm/kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L937)), `d_move_at` ([capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L493-L506), [capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L882)), and inline products ([net/stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1735-L1754), [net/stations/shift.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations/shift.rs#L51-L59)) are accounted for; deleting `node_move_places`, `move_at`, and `d_move_at` leaves no dangling callers. Both extended tests ([connect_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/connect_tests.rs#L39), [flyover_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/flyover_tests.rs#L33)) are already owned by R84.

## Goals

- No goal id is in T-8098's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L543-L544)).
- goals: none further away.

CHECK: PASS WITH FIXES
