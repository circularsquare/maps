**Mid-build call 2 (orchestrator 0, 12-13, a-2026-12-13-14, from the plan's invariant that the wrong-way stub walk passes exactly the nodes the search passes):** placement and the stub walk ask one shared step function (`turn_step_clear`, pair_walk.rs) whether a junction may be passed, so placement also refuses a step where a single joins the track, as the stub walk does. This applies to T-6323's merge walk too (the same step), which is intended: one rule for every step. T-5169 passes unchanged.

**Mid-build call (orchestrator 0, 12-13, from artifacts/trainworld/claude-reviews/t6313-review.md):** the stub walk forks onto every leg at a junction with two or more same-count legs across (the same check per fork target), instead of picking the straightest by heading, so it always walks the leg the placer laid the crossover on. This is the plan's own step rule applied at every junction. The Korea test's pinned line_tph values move with the new turns (expected; update them with a one-line comment).

# T-6313 plan: fewer places where a turnback crossover has no room

Written 12-13 against master 48c43f778 (T-6276 landed) and tree t6323's working copy (T-6323 not landed). Sources:
notes/T-6313-survey.md, T-6323-plan.md and its three diagnoses, T-6276.md, T-6299-diagnosis3.md, T-6332-plan.md, the
Korea logs in `.tw-trees/t6323/trainworld/sim/target/` (t6323-base-states.log, t6323-final.log), and the code. Nothing
run. Paths under `trainworld/sim/src/track/`. Rows enforced: R27, R31, R59, D1, R74; shrinks D6. No new divergence.

## Survey line references on master (checked 12-13)
All causes still stand. Moved lines: `lay_candidate` turns.rs:199 (was 219), `spot_on_side_ex` crossovers.rs:1401-1472
(1409-1480), its `least` checks :1297, :1305, :1323, its 450 m walk :1413/:1455, `arrival_side` :563, `busy_spans_aggressive`
:348, `pair_on` :418, `anchor_obstacle_ex` :657, `min_radius_s_len` now throat.rs:10, `track_partner_inner` conns.rs:993.
Unchanged: propose.rs room :86-91 and `far_cand` :128-195 (None at a platform node :178, needs `turn_end` :181,
`Through::Plain` :184-185), `LAY_ROUNDS` turns.rs:38, `RUN_OUT_M` loops.rs:17, `branch_end` draw.rs:1003,
`PLAT_TURNOUT_CLEAR` draw.rs:609. Gone: `PASSING_RUN_OUT` (T-6276 made rebuild cuts read `loops::run_out`,
rebuild.rs:1418-1419, owner `throat.rs` `turn_run_out`). Still there: `PAST_PLATFORM` 2 m for a level change,
rebuild.rs:52, read at :215 and :1418.

## Where it stands (Korea day-1737 save, the T-6179 load)
- Master: 19 lines turn by a legacy turnback (D6), 13 broken. Tree t6323 (merge pass): 10 legacy lines left, at 12
  stations: 24 [1998, 2435], 44 [3768], 60 [10606, 1196], 99 [5574], 104 [6041], 105 [6702, 306], 106 [5574],
  148 [10017], 158 [13292, 9406], 160 [13292]. **Lines 66 and 129 run with real crossovers in tree t6323**: they were the
  merge case, so T-6323 is their fix and they are not this plan's test.
- Known cause of what is left: station 1998 (line 24) has a three-way fork 20 m past its platform end, and both slots
  have no single partner there (T-6299-diagnosis3), survey cause 1b. The rest are not classified (step 0 below).
- Survey cause 2's count (7 of 9 capped) was on lines T-6276 and T-6323 now run; group B's caps (60, 61, 97, 105, 143,
  153, 158, 160) are on the existing-track search too, a budget case (T-6332, owned by T-6333), not room.

## Simplest model and invariant
- **Invariant: a turnback is searched for along the stretch where the line's arriving and leaving tracks run side by
  side, outward from the platform for up to 450 m through any node both tracks pass onto one piece, and the wrong-way
  stub walk passes exactly the nodes that search passes.** T-6323 makes this true at a merge (two pieces, fewer tracks
  ahead). It stays false at a junction (three or more pieces) and a fan-out (more tracks ahead), where today's walk
  (`pair_on` -> `track_partner_inner`) stops because a track runs onto two tracks across.
- At a junction the pair has two legs to choose from. The line's own cycle names the leg: the entries the train
  arrived on. So the placer takes the leg on which both slots land on two different tracks of one piece and the
  cycle uses that piece; no other leg is tried (a spot on a leg the line never runs would cost a refused round).
- Nothing to store: crossovers are laid track, stub turns are rebuilt at each compile (`compile_stub_turns`), and the
  leg is read from the proposal already in hand. Storing "which leg serves this platform" would be a second copy of
  what the walk finds.
- Why nothing simpler: sharper or shorter crossovers buy 3 m at most (survey: 13.5 m needs R 12.4 m, below the 25 m
  tram floor; real main-line turnouts start near R190). Moving forks drawn 5 m past a platform (E29, draw.rs
  `branch_end`) further out only helps new track; saves keep their forks, and moving laid track breaks R32's
  "existing things stay put". Dropping the one-partner check in `track_partner_inner` for every reader changes routing
  and the Terminal scissors finder (T-6323-plan "Why nothing simpler").

## Landings, biggest first
Counts are refusals each removes on Korea. Step 0 decides between L2 and L3 if its counts reverse the order.

**Step 0 (in L1, first 20 min): classify the 12 stations.** After T-6323 lands, one Korea load with temporary prints in
`spot_on_side_ex` for each refused turn: the stop that ended the walk (node piece count, each piece's track count, a
platform obstacle, a ramp, 450 m). Prints removed; the table goes in notes/T-6313.md. Not a test hunt: one print per
already-refused walk.

**L1. Pass a junction or fan-out onto the line's leg (survey 1b; about 130 min plus step 0).** Count: 1998 known; others from step 0.
Leaves: causes 3-5, and junctions where both tracks don't reach one leg (a single-track branch, a flat crossing).

**L2. Turn past the platform on through track (survey 3 and 4; about 120 min, design read first).** `far_cand`
(propose.rs) needs a track end today (:181). On through track it offers a crossover beyond the platform and the train
reverses `shunt_m` past it (R27's "a train length plus 40 m past a switch", shunt.rs), priced with that running and
the reversal. `far_start` and the far flavour in `lay_candidate` already place it. Covers another station's platform
close behind (cause 4) and a junction the line can't use. Leaves: cause 5. Open design point for its planner: one-way
double, where the shunt runs as a stub turn (stubturn.rs), and whether the reversing train holds the running line
(capacity). If its plan is over 90 min, split proposer and placer halves.

**L3. Level change beside a station leaves turnback room (survey 5; about 40 min).** rebuild.rs `windows` (:1418) and
the ramp cut at :215 give a station of 2+ tracks `throat.rs` `turn_run_out` past its platform instead of
`PAST_PLATFORM`. Not through `loops::run_out`: it returns `turn_run_out` only where the track count changes (`here !=
beyond`), and a level change keeps the count, so it would give 20 m. The owner of "room for a turn past a platform"
stays `turn_run_out`; single track keeps `PAST_PLATFORM`, which then has one reader. R74's text gains "or a ramp". New edits only; laid ramps stay (R32). Leaves: ramps already in saves.

**Not planned: survey cause 2** (proposer prices room as the placer does). Its measured count is gone (see above). The
orchestrator files it only if step 0 shows walks that never reach the placer's spot being offered round after round.

## L1 in detail
Changes (on T-6323's code, after it lands):
- **wasm/crossovers.rs:** `Walk` gains a third value carrying the line's tracks (`PastJunction`); a new
  `pair_past_junction(net, e, w, slots, line_tracks)`, where `line_tracks` is the cycle's (edge, key) pairs, not piece
  ids (at a fan-out both slots' targets sit on one quad piece, so only the key tells which two the line runs):
  `pair_past_merge` first; else at a node of 3+ pieces, or a two-piece node with more tracks ahead, each slot by
  `tracks_into`, keeping only the target whose (edge, key) the line runs, both slots onto one piece on different
  slots. `spot_on_side_ex` steps by it under `PastJunction`.
- **wasm/turns.rs:** `lay_turn` tries `PastJunction` (normal, then aggressive) after T-6323's four tries, so every spot
  found today and every past-merge spot stays. `lay_candidate` passes the (edge, key) of `all`'s entries (already
  built there). `ensure_terminal_scissors` keeps `Walk::Throat` (D2's finder walks `pair_on`; T-6323's reason).
- **stubturn.rs:** one rule for `stub_walk` where today's step (`track_step` PastTurnout, then the heading fallback)
  finds nothing: step onto every track `tracks_into` gives, at any node with no platform (T-6323's fan, plus a 3+ piece
  junction and a two-piece merge, both of which give exactly one target walking inward: a trailing move). This replaces
  T-6323's `plain_joint_other` + more-tracks-ahead test with no added branch. **The whole W is capped at
  `THROAT_MAX_M` from X once it takes such a step** (T-6323 caps only the metres up to its fork): the placer never lays
  past 450 m, so no W it needs is longer, every forked W keeps `slow_s` 0, and `compile_stub_turns`'s keep-the-larger
  `slow_s` dedup of `wrong` stays harmless.
- **throat.rs:** `throat`'s `reach_end` becomes a small search instead of a line: at a node of 3+ ports it goes on
  through every port on the side opposite the one it came in on (`node_ports` `side`, as `stub_walk`'s fallback reads
  it), with a `seen` list of pieces, the metres still capped at `THROAT_MAX_M`; a port on the same side is never
  taken (a train can't reach it without reversing). So the wrong-way leg through a junction counts as the station's
  terminal throat, not single track. The lie: a turning train's run through the junction is not charged against the
  branch's trains; DECISIONS.md (track).
- **Docs:** track-rules.md, T-6323's new row (R80 if T-6323 takes it) reworded to "past where a station's tracks
  merge or a junction, onto the leg the line uses, only when none fits nearer"; its code cell gains
  `pair_past_junction` and `throat.rs` `throat`. docs/track-and-service.md "Crossovers": one sentence.

Readers (`git grep` on master 48c43f778 and tree t6323, 12-13):

| Thing | Readers (file:line) | Owner |
|---|---|---|
| `spot_on_side_ex` (crossovers.rs:1401) | turns.rs:286 `lay_turn` | wasm/crossovers.rs |
| `lay_turn` (turns.rs:271) | turns.rs:230 `lay_candidate`, :577 `ensure_terminal_scissors` | wasm/turns.rs |
| `lay_candidate` (turns.rs:199) | turns.rs:359 `lay_input` | wasm/turns.rs |
| `tracks_into` (tree conns.rs:1001) | tree stubturn.rs:291 `stub_walk`, crossovers.rs:435 `pair_past_merge` | net/conns.rs |
| `Walk`, `pair_past_merge` (tree crossovers.rs:425, :427) | tree crossovers.rs:1431 `spot_on_side_ex`, turns.rs:230 `lay_candidate`, :290 `lay_turn`, :577 `ensure_terminal_scissors` (`Walk::Throat`) | wasm/crossovers.rs |
| `StubTurns::wrong` dedup (tree stubturn.rs:112-113) | stubturn.rs `wrong_cost`, `stub_steps` (read by net/cycle.rs) | stubturn.rs |
| `stub_walk` (stubturn.rs:228) | stubturn.rs:167 `stub_at` | stubturn.rs |
| `throat` (throat.rs:74) | throat.rs:34 `turn_holds`, :47, :49 (section kind) | throat.rs |

Deletes (L1): none. `pair_on`, `pair_past_merge` and the one-partner check keep their readers.

What the player will see: a line ending at a station with a junction just behind its platform now gets its turnback
crossover on the line's own route past the junction, up to about 450 m out, instead of turning without a crossover
("v0.4 turning") or a stop edit being refused for no room. Trains turning there run back through the junction against
their track's usual direction. Every crossover that fits nearer still goes where it goes today. Lines running in a
save keep their routes; Korea line 24's end at station 1998 should get a real crossover at load. Changelog, area
track, `--fix`: "Lines ending just before a junction get a turnback crossover past it." Ack: where automatic
crossovers can go.

Edit time: the junction pass runs only after T-6323's four nearer tries fail, over at most 16 pieces and 450 m, no
whole-world scan, no skipped cache. Derived state: none new.

Test first, on master (about 10 minutes, shows the failure only): the existing ignored test
`wasm/mend_tests.rs#t6299_old_save_end_without_room_runs` already isolates each end of Korea line 24; on master it
prints "line 24 end 1998: no crossover fit". Run:
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --save ../../artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save t6299_old_save_end_without_room_runs -- --ignored --nocapture`
(orchestrator under the core hold if the sandbox refuses the load, T-6272). After L1 this test is expected to change
at 1998: it then shows end 1998 lays a crossover on line 24's leg within 450 m of the platform and the line keeps the
mend; its D6 half moves to a station step 0 finds still without room (2435 if it is another cause). Plus a hand fixture
`wasm/turns_tests.rs#t6313_a_line_turns_back_past_a_junction`, copying T-6299-diagnosis3's 1998 shape (200 m platform
anchored at 236.232 on a 356.232 m double, a double fork 20 m past its end, a double branch at the far end so no bare
end is reachable): the crossover lies past the fork on the leg the line uses, the line's turn at B is a stub turn
whose W crosses the fork, that W is at most 450 m long with `slow_s` 0, and no single-track resource covers that
leg (as `mend_tests.rs` t6118 reads `cap.res` kinds).

Done command: `agent_cargo.py test t6313`, `test t6323`, `test t6276`, `test --full`, `node trainworld/checks/gates.mjs
--change fix`; Korea load compared with master by `cmp_load.py` (orchestrator). Stop rules: the fixture passes on
master (shape wrong: stop, no test-only hooks); any line running on master broken after; any other test fails (stop and
ask, except stub-move counts at a crossover just past a junction, each named); a load at least twice master's.
Budget: "Trip figures, sim".

Production files (L1):
- trainworld/sim/src/track/wasm/crossovers.rs#Walk#pair_past_junction#spot_on_side_ex
- trainworld/sim/src/track/wasm/turns.rs#lay_turn#lay_candidate
- trainworld/sim/src/track/stubturn.rs#stub_walk
- trainworld/sim/src/track/throat.rs#throat
- trainworld/sim/src/track/wasm/turns_tests.rs#t6313_a_line_turns_back_past_a_junction
- trainworld/sim/src/track/wasm/mend_tests.rs#t6299_old_save_end_without_room_runs
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/DECISIONS.md

Overlap: tree t6323 owns every function L1 edits except `throat` (conns.rs `tracks_into`, crossovers.rs `Walk`,
`pair_past_merge`, `spot_on_side_ex`, turns.rs `lay_turn`, `lay_candidate`, stubturn.rs `stub_walk`, and mend.rs): L1
starts only after T-6323 lands. Tree t6345 (world.rs `TrackWorld`, load.rs, edits.rs, lines.rs) and t6389
(platpic.rs): no shared function. L2 shares propose.rs `far_cand` with nobody in flight; L3's rebuild.rs `windows` with
nobody.

Estimate: T-6323 planned 110 min and needed three mid-build calls; L1 is the same machinery one step wider, plus the
`throat` search and the W cap from the check: **about 130 min plus 20 for step 0**, one landing (placer, stub walk and
throat can't land apart: T-6323 showed the placer half alone lays a crossover no cycle uses). L2 about 120, L3 about
40. Whole task about 310 min, so three landings, each landing alone. Builder: Astra (`codex_agent.py`) for L1, as
T-6323; L2 needs a planner first.

Filing: file L2 and L3 as their own tasks now, both {L:track-rework}, both after T-6323 lands (L2 edits `lay_candidate`'s
far branch, which T-6323 changes; L3 shares nothing). L3 at P2 (small, new edits only); L2 at P2 with "plan first",
raised to P1 if step 0 counts more than one Korea station for causes 3 or 4. T-6313 itself becomes L1.

## Check findings (notes/T-6313-check.md, Neon, read against master and tree t6323)
- Taken: (edge, key) pairs for `pair_past_junction`. Real: at a 2-onto-4 fan `tracks_into` gives two targets on one
  piece per slot, so piece ids can't choose.
- Taken, reframed: the stub walk at a junction. Neon's mechanism (the heading fallback picks the other leg B) doesn't
  hold walking inward: B is on the same side of the node as the leg W comes in on, and the fallback takes only
  opposite-side ports (tree stubturn.rs:270). The real gap is the same one: T-6323's fork fires only at a two-piece
  node (`plain_joint_other`), so a 3+ piece junction ends W. Folded with the next item into one `tracks_into` step rule.
- Taken: a two-piece merge inward (4 onto 2) ends W today (tree stubturn.rs:285 wants more tracks ahead); a crossover
  on a quad behind a double station needs it.
- Taken: cap the whole W at 450 m once it takes a `tracks_into` step, not only the metres before it, so no forked W is
  slow and the `wrong` dedup by move (larger `slow_s` kept) can't price a short turn as a long one. Residual: two forks
  from one X ending at two different stations within 450 m would share one `r`; the dedup keeps one. Rare; the worker
  names it in DECISIONS.md with the fork's other choices.
- Taken: `throat` as a bounded search over opposite-side ports with a `seen` list.
- Taken: `ensure_terminal_scissors` added to the `Walk` readers row.
- Taken (L3): `loops::run_out` gives 20 m on a level change; L3 reads `turn_run_out`.

Needs Anita: no rule change and no new divergence (R27 already allows L2's turn; L3 extends R74 in standard practice).
Acks, filed by the orchestrator: L1 and L2 change where automatic crossovers can go (past a junction; beyond the
platform with trains running on past it to turn).

VERDICT: simplest
edit time ok (junction pass only after four failed tries, 16 pieces and 450 m; stub walk and throat capped at 450 m)
derived state: none new (stub turns rebuilt each compile; throat computed on demand)
visible: turnbacks past a junction on the line's own leg; every nearer spot stays
gaps: causes 3-5 (L2, L3); two stations within 450 m of one crossover share a stub `r` (named, rare)
