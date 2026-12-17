# T-6823 design round: one placement path, or a second one?

Written 12-17 against master f36977f24, code only, nothing run. Plan under review: notes/T-6823-plan.md.

## In plain words
- **For the player, both ways look the same.** Where a double splits into two single tracks right past an end
  station, the game lays the turnback crossover between them, as it does on a double. No new button, text or rule.
- **Your idea (treat two singles side by side like a double's two tracks) is possible, but only part of the way.**
  - The game finds "the other track" by following each track from the platform. That part can ignore pieces.
  - The "bundle" code that lets tram and train sit side by side (T-6318) can't help here. It only counts tracks
    that run parallel at a steady gap. Two singles fanning out after a split never do.
  - Laying the crossover is different work whatever model is used: on a double the game cuts one piece twice, on
    two singles it cuts each single once.
- **Option A, the current plan.** Keep today's code for doubles. Add a second, separate way that only runs where
  the walk out from the platform reaches a split. About 170 lines added, 15 removed. About 2.5-3 hours of Neon,
  in two landings. Low risk: every existing crossover is placed exactly as today.
- **Option B, one path.** Rewrite the walk, the spot finder and the planner so every crossover is "two tracks,
  each on whatever piece". About 180 added, 60 removed, so a little less code in the end. About 4 hours, in three
  landings. High risk: every automatic crossover in the game (turnbacks and mid-line) goes through rewritten
  code, so existing ones can quietly move a few metres or fail.
- **Going all the way** (the route finder also thinks in tracks, so mid-line lane changes between singles get
  automatic crossovers too) is a much bigger job, several landings and most of a day. Nobody has asked for it.
- **Recommendation:** Option A, with one change: the new code shares today's search loop instead of copying it,
  which cuts about 40 lines. B leaves the code tidier but moves every existing crossover to get there, and the
  player gains nothing from it.

## 1. What the placer reads today as "two tracks of one piece"
- `pair_walk.rs` `pair_on` (both tracks step onto the same piece and end) and `connected_pair` (`ea == eb`),
  through `Walk::step` (`pair_past_merge`, `pair_past_junction`).
- `shunt.rs` `walk_turnback_side`: returns at `edge_tracks < 2`; `WalkStep` is one `edge` and its `slots`.
- `wasm/crossovers.rs` `spot_on_piece_ex`: `n < 2` return; gap from `rail(e, k0)` and `rail(e, k1)` in one frame;
  `free_spans_ex(e, slots)`, `split_plan(e, ..)`, `crossover_span_ex(e, ..)`. `TurnbackSpot { edge, span, slots }`.
- `wasm/crossovers.rs` `plan_crossover_ex`: two `Op::Split` on one piece, three halves linked slot to slot.
  `plan_manual_crossover` also needs `n >= 2` on every piece (`:761`).
- `shunt.rs` `far_turn_run`: None on a 1-track piece (`:216`) and steps only onto 2+ track pieces (`:242`).
- Upstream, not the placer: `TurnNeed { edge, slot_in, slot_out }`, router `propose.rs` `Candidate { piece, part,
  a_key, b_key }`, `turns.rs` `lay_on_part`. These are why "all the way" is a much bigger job.

**Could it read "two tracks side by side here" instead?**
- From the bundle and lanes code: no. `lanes_around_in` (net/spread.rs:442) keeps a neighbour only if it stays within
  `LANE_PARALLEL_M` of its offset over the span; `edge_bundle`/`across` hold only pieces drawn with snap beside.
- From links and positions: yes. `track_on_past_crossover` and `tracks_into` already step one track at a time;
  `pair_on` is those two calls plus "same piece". The gap between two singles comes from projecting one onto the
  other (`project`), which on one piece gives the same answer as `rail().off_at`.
- **B deletes:** the same-piece test in the walk step and the `edge_tracks < 2` gates (walk, `far_turn_run`);
  `TurnbackSpot`'s single `edge`; the one-frame gap in `spot_on_piece_ex`.
- **B adds:** walk state of two (piece, slot, chainage); a gap read by projection; busy spans and split checks per
  end piece mapped to the arrival track's distance; a per-end `crossover_span_ex`; a planner shape that cuts each
  piece once (sharing the link and build tail). `far_cand` (propose.rs:171) must stop at a split step, or the router's
  candidates and so routes move.
- **B breaks or risks:** `spot_on_piece_ex` also serves mid-line and far-end crossovers (`lay_on_part`) and the
  placer budget path. Any rounding change in the gap or spans moves placements in tests and in held saves.

## 2. Side by side
| | A: second path (plan) | B: one path in the placer |
|---|---|---|
| Code lines | about +170 / -15 | about +180 / -60 |
| With the shared loop | about +130 / -15 | (already shared) |
| Rule rows | 0 (R80 covers it) | 0 |
| Existing crossovers | unchanged: new code runs only past a split | all go through rewritten code |
| Risk | low; a wrong across spot only affects the new case | high and quiet (spans move a few metres) |
| Landings, Neon | 2: ~50 + ~110 min (2.5-3 h with checks) | 3: ~60 + 90 + 90 min (~4 h), plus a figure diff |
| Mid-line lane changes across singles | no | no (needs the router too) |

## 3. Verdict
- A is simpler to land and to trust. B is a little simpler to read afterwards, at four times the risk.
- **Fix to the plan, either option:** L2's `spot_across` checks `far_turn_run` from the leaving single's far end, but
  `far_turn_run` returns None on any 1-track piece (shunt.rs:216, :242). As written, every far-side across spot fails
  silently. Open that gate the way T-6822 did (`count == 1 && edge_way != 0`, or any single for a run to a bare end),
  or say in the plan that far-side spots across singles are not covered. Her Berlin case is arrival side, so it
  passes either way. This gate is the same piece-count question T-6822 removed from stub turns.
- **Shared loop:** pull `spot_on_piece_ex`'s anchors, 10 m steps and length step-down (crossovers.rs:1221-1274)
  into one helper taking the `valid_in` test; `spot_on_piece_ex` and `spot_across` both call it. Same for the
  planner: `plan_crossover_across` reuses `plan_crossover_ex`'s tail from building the single to the return.

RECOMMEND: build the plan's second path (A) with the search loop and planner tail shared, and open `far_turn_run`'s
1-track gate or name the gap; B's single path is tidier but moves every existing crossover for no gain she'd see.
