# T-6323 diagnosis: the three t6323 runs (12-12, read-only)

Premise the runs assumed: on master's code this fixture's line A, B has no way to turn at B, so it shows broken
(plan "Test first": with only the placer half it fails at check 2 or 4).

The three runs (codex-1.jsonl run 1, codex.jsonl runs 2 and 3; tree .tw-trees/t6323):
1. Fixture step, untouched code: `set_station_props(b, 164)` refused, `PlatformLength { node: 4 }` (164 m is no 20 m
   step: 120 m + 2 x 42 m run-out = 204 m piece, minus 40). Stop rule 1, correctly taken. Orchestrator then allowed 160 m (22 m each end).
2. Master's code, 160 m: shape checks (4 tracks, unfaced, 22 m within SNAP_SLACK_M) passed; `!line_broken && runs_join`
   PASSED; failed at check 3, `assert_eq!(xs.len(), 1)`: 0 crossovers past the merge. Expected-failure step.
3. Placer half in (conns.rs, crossovers.rs `Walk`/past-merge walk, turns.rs `lay_turn` order), stub walk not yet
   touched: line still not broken, failed at the worker's new assert "no turn at B" (turns_tests.rs:165). Implementing.
So the worker was not spinning: run 2 was the "fails on master" step, run 3 the plan's own "placer half only" step,
and it had just said it would do the stub-walk half next (stubturn.rs is still unchanged in the diff).

Observation that tests the premise: run 3's printed cycle, decoded (edge = raw>>21, key = raw>>1&15). It runs A (edge 0)
-> key 1 east -> B's 4-track piece (edge 2, key 2, straight through B's anchor) -> C's piece (edge 1, both parts, no
stop) -> edges 15, 16 -> reverses on edge 16 (dir 0 then 1, key 1) -> crossover edge 17 to key 0 -> back west through
C and B to A. The only reversals are at A and at the track end beyond C. `scenes::straight` runs the double on to a
bare end at 6000 m, and `turn_end` (net/validate.rs:506, T-3595) lets a train turn there without stopping. So on master
the line is not broken: it turns 1.5-3 km past its last stop. That masks the plan's "broken" symptom; the plan's
check 2 already says "it turns back at B", and the worker's assert is exactly that clause.

What's right: the fixture shape (unfaced B, 4-track piece, 22 m to each cut) reproduces the station; the code half done
follows the plan; the plan's check list is right, but its expectation "broken before the change" is wrong for this
scene (the far bare end gives a fallback turn). Korea's base log also shows lines 66 and 129 already mended on master
(both "with a legacy turnback", stations 1741 and 4184), so stop rule 5's probe has nothing to find.

Next run changes (not a retry): build the stub-walk half as planned (`tracks_into` forks in `stubturn.rs` `stub_walk`,
`stub_at` once per W, `compile_stub_turns` dedup by key keeping the larger `slow_s`). Also make the "no turn at B"
message print `singles(&a)` centres, so a failure there says whether the placer laid (and kept) a crossover past the
merge. If it then still fails at "no turn at B" with no crossover in cut-450..cut, the turn proposer never asked for a
turn at B because the far-end turn exists: stop and report; the shape needed is the same station with no turn point
past B (the double ending at B's far cut, or a stop of the line beyond it).
PLAN CHANGE: the plan's "fails before the change for the planned reason" reads as "no turn at B" (check 2's turn clause),
not "line broken": in this scene the line runs on master by turning at the bare track end past C.
Korea lines 66 and 129 are not a test of this fix: master already runs them.
I ran no test: the tree is unchanged since run 3, so a run would only repeat it.
