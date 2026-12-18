# T-6904 review: snap beside across branch nodes

The join model is the right size: no stored state, one walk, and existing calls get the same answer as before. The plan and the check's fixes are implemented as written. I found one real way for the walk to pick the wrong run, and its fix changes the plan's walk rule. I could not write the plan file because Write is disabled in this session, so the whole review is below.

## Finding 1 (important): the walk can follow the far one of two parallel legs, and the route is laid on top of the other

- **Where:** `trainworld/sim/src/track/wasm/beside.rs:288-300`. The check that misses it is in `trainworld/sim/src/track/wasm/route.rs:212-229`.
- **Shape that triggers it:**
  - A double track splits at a junction J1 into two doubles, A on the north and B on the south, and they rejoin at J2. Fast and slow pairs and station bypasses look like this, and it is the kind of corridor Snap beside itself builds.
  - The player starts beside the trunk west of J1, on the north side, and drags past J2. So `ea` is the trunk west of J1 and `eb` is the trunk east of J2.
- **What goes wrong:**
  - Both legs reach `eb` in the same number of pieces and carry the same number of tracks. The sort at :290 is stable, so the tie goes to whichever port comes first, which is the lower edge id. That is effectively arbitrary.
  - If B wins, the joined run is trunk, B, trunk. The line is drawn on the start's side (north) at `beside_gap` from B, which is 12 m. A double drawn beside B sits at that same 12 m, so the new route lands on A's centre line.
  - The never-across check `crossed` (route.rs:212) only tests the joined run's pieces, so A is never checked. The result is either a route laid over existing track or a refusal further down the edit, instead of the beside route.
  - `beside_bundle` also puts the route in a bundle with B's pieces.
- **The same fault from another angle:** fewest pieces outranks the track-count preference. A bypass made of fewer pieces beats a through track that a station's crossovers have split into several pieces, even when the start and end are both beside the through track.
- **Fix (PLAN CHANGE):**
  - At each node, order the legs on the far side by track count as now. Then break ties by `rank` toward the start's side, so of two parallel legs the walk follows the one nearest the start, and the line is never on the far side of another leg.
  - `beside_pieces` would take the start's side. `beside_start` and `beside_ends` already compute it from `along`.
  - This changes the plan's walk rule ("preferring more tracks"). It adds no refusal and no fallback.
  - The fewer-pieces bypass case is not fully fixed by this tie-break. Whether it is worth weighting the walk by metres instead is a call for the orchestrator.

## On the edge (not counted)

- **The start can move when the end moves (T-5437).** `route_op_placed` (beside.rs:150-151) measures the gap over the whole joined run, as the plan says.
  - Start beside a double and point past a junction beside a quad: the start jumps out about 4-8 m (from 12 m to 16 or 20 m).
  - The same happens if any piece within 400 pieces further along the end's run is wider.
  - The start-only preview and the joined preview then disagree. The new test checks they match only because both runs are doubles.
  - It follows from the plan's "one run" invariant, so I'm leaving it to the orchestrator.
- **The fallback still checks only the end's run.** When the joined beside line fails and the code falls through to the plain route, `BesideNoRoom` checks `beside_run(eb, eb)` only (route.rs:233). A plain route straight through the start's station track is therefore still accepted on that path.
  - That is the plan's deliberate choice to keep Track 4 unchanged, and it is correct for that.
  - It does mean the Leeds symptom can still appear wherever the joined line fails, for example a start on the inside of a curve tighter than the spacing.
- **The disconnected fallback has no test.** `beside_start`'s `.or_else(beside_run(from, from))` and the filter in `route_op_placed` are exactly what the plan check asked for. Nothing tests that a start stays on its own line when `eb` can't be reached. It is low risk, so I'm not counting it.

## Checked clean

- **The walk itself.** The direction encoding is consistent in the walk (`rev`, then `w = rev ? 0 : 1`, and `c & 1 == 1` when entering at b) and in `extend_plain` (`back == rev` picks end b). `extend_plain` gives exactly master's `run_through`.
- **No reversing run.** Only far-side ports are taken, so every joined run is a path a train can run, with no reversal at a node. Flat crossings are worked out separately and are not nodes, so the walk can't turn through one. A U-shaped detour needs a real loop.
- **Cases that worked on master (area 2):**
  - The same piece at both ends, or both pieces on one run: `beside_pieces` returns `run_through(ea)` unchanged. `beside_gap(e, e)` equals the old `beside_gap(e)`.
  - A start on a node, or one that wasn't placed: `beside_from` is cleared before `route_op`, so behaviour is master's.
  - No end beside track, or a route with points (PIs) drawn: `to` falls back to `from`, as on master.
- **Fallbacks when the pieces don't connect (area 3):** the start stays on `from`'s line (beside.rs:150 and :167). `beside_ends` and `beside_gap` fall back to `eb`'s run. The `BesideNoRoom` fallback checks the same pieces as master. `editable()` returns None only for dead pieces, which the walk already skips, so the start and the route can't quietly use different runs.
- **Edit time (area 4):**
  - The walk visits at most 400 pieces and runs only when the two pieces are on different runs.
  - Each preview runs it about 3-5 times, which costs microseconds next to the fits each call already does. Joined runs stay under the same 400-piece cap.
  - `spread_all` is still cached (net/spread.rs:1685).
- **Not checked:** the full suite hasn't run yet, and I couldn't tell from the worker's notes whether the ignored Leeds test passes on her save.

## Verdict lines

- Area 1, wrong run: FAIL. Parallel legs that tie follow edge-id order, and the route can be laid on the other leg (Finding 1).
- Area 2, cases that worked on master: PASS
- Area 3, fallbacks when disconnected: PASS
- Area 4, edit time: PASS

VERDICT: FIX - 1 findings (PLAN CHANGE: break ties between far-side legs by rank toward the start's side)
