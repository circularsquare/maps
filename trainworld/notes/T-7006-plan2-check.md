VERDICT: simplest
Keeping placement's line-key rule ([pair_walk.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/pair_walk.rs#L82-L97)) untouched avoids plan 1's Track 3 regression, folds `crossover_on_side_info`'s loop ([xo_room.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/xo_room.rs#L336-L370)) and `alt_ends_in` Step A's loop ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1321-L1362)) into one `Network::throat_walk`, deletes `pair_through_joint` ([pair_walk.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/pair_walk.rs#L72-L80)) and `throat_crossover_info` ([turn_end.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/turn_end.rs#L107-L111)), and stores the scissors branch once in `EndAlt`.

2. edit time ok
`throat_walk` is DFS over at most 4 pairs at a plain-joint fan, still bounded by `THROAT_MAX_M` (450 m) and `WALK_LEGS` (16), scanning only the line's own two path slices at a fan for lines already being re-serviced or re-laid ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L527-L542), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L485-L500)). `alt_ends_in` Step A loses its walk entirely.

3. derived state: `LineSvc::ends` ([turn_end.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/turn_end.rs#L30-L45), [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L529-L541))
Existing derived field from T-7000 L1, now also holding the scissors branch (fixed-size array `<= WALK_LEGS`, `Copy`) in `EndAlt`; rebuilt with `LineSvc` on the same edits as today, with nothing new to keep in sync.

4. visible: as asked
At a Terminal before a widening, the game sees scissors on whichever pair the line runs (outer pairs included), draws alt trains along that branch, lays the second leg beside the first, and ignores other lines' scissors on pairs the line doesn't run; placement itself is unchanged.

4b. limits: ok
No fixed speed/memory stop rule; no penalty, rule, or test limit removed; 0 track rule rows added or rewritten (D2 stays 18 words and R80 stays 26 words, both `<= 30`, in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L134-L142)).

5. gaps: two fixes needed before launch
- **Readers, done command, fixture, pricing:** `git grep` matches the plan's readers table for `crossover_on_side_info`, `throat_crossover`, `end_turn`, `EndAlt`, `pair_through_joint`, `lay_turn`, `any_steps`, `stored_paths`, and `line_scissors`; the Leeds save exists (`artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save`), no off-by-default setting is added, and no post-edit pricing step is added.
- **Fix 1 (`turn_room` upper-bound soundness, [xo_room.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/xo_room.rs#L435-L440) vs [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L366-L379)):** `turn_room`'s `mate_for` calls `crossover_on_side_info(..., None)` (first hit across all pairs) and filters by `only_host() == Some(mid_e) && host_room(...)` *afterward*, while `lay_turn` passes `line = Some(...)`. If an earlier/nearer non-line pair has a multi-piece or roomless crossover while the line's own pair has a valid mate, `turn_room.mate` returns `false` while `lay_turn` succeeds, breaking `Bound::Check` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L373)). Have `turn_room` call `throat_walk(..., None, ...)` with the `only_host` + `host_room` check inside `hit`.
- **Fix 2 (`lay_candidate` far turns, [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L351-L369)):** Plan item 4 has `lay_candidate` pass `all` unconditionally to `lay_turn`. When `c.far.is_some()`, `all` does not run past the far side of the platform yet (which is why line 351 passes `Walk::PastJunction(c.far.is_none().then_some(&all))`), so passing `Some(all)` would reject every pair past a far-side fan. Pass `c.far.is_none().then_some([all.as_slice(), &[]])` instead.
- *(Builder notes, non-blocking)*: in `ensure_terminal_scissors` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L834-L837)), `self.stored_paths(l)` borrows `&self.w.net` and cannot be held across `&mut self` in `self.lay_turn(...)` (clone into locals); guard pushes into `EndAlt`'s `[_; WALK_LEGS]` array when appending the host piece at a 16-piece throat.

6. goals: none further away
T-7006 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L949-L952). Track 3 and Lines 4 get truer; Track 1, 2, 4, 8, and 9 are unchanged (placement untouched, no new refusal, 0 track rule count change).

CHECK: PASS WITH FIXES
