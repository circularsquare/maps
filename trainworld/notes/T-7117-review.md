# T-7117 review: a set way on a single carries on past a crossover end (tree t7117)

The change does what the plan says. `single_step` (ways.rs:443-449) is the same code `run_through` used to have inline, moved word for word, so the automatic way is unchanged. `track_trace` uses the same step on single track. I found no correctness bugs. There is one question about the rule itself, at the end.

## 1. One rule: PASS

These are all the callers, from a search of `trainworld/sim` and `trainworld/app`:

- **`single_step`** (ways.rs:443): called by `track_trace` (:290) and `run_through` (:465).
- **`past_crossover`** (:430): called only by `single_step` (:447).
- **`crossover_through`** (:405): called by `flip_reversals` (:155), `past_crossover` (:431) and `single_junction` (:648).
- **`crossover_across`** (:363):
  - ways.rs: `flip_reversals` (:159), `track_trace` (:278 entry guard, :298 step guard), `crossover_through` (:412), `run_through` (:455, :466).
  - tests: oneway_tests.rs:266, :267, :296.
- **`track_trace`** (:271):
  - `agreed_way` (:320).
  - wasm/oneway.rs:230 `trace_track`. The app's double-click pick reaches it through clockQueries.ts:64, blueprintPick.ts:115 and blueprintBox.ts:602.
  - oneway.rs:441 `spread_ways`, which `oneway_plan` (:398), `oneway_reach` (:223) and `track_way_reach` (:89) read.
  - tests: oneway_tests.rs:190, :239; tracksel_tests.rs:46.
- **`run_through`** (ways.rs:454): called by `merged_leg` (:636) and `run_group` (:654, :667). The `run_through` in wasm/beside.rs:363 is a different function.

The crossover-end choice now lives in one place, `crossover_through` → `past_crossover` → `single_step`. Two near-copies are left, and neither is a second decision:

- `track_trace`'s branch for 2+ track (ways.rs:291-292) repeats `single_step`'s 2-end case.
- `flip_reversals` (:151-156) pairs ends per node: the other end at a 2-end node, else `crossover_through`. That is the same rule shaped as a node-by-node merge, and it gives the same answer.

The only intended difference between the two walks stays: `track_trace` also requires `joint_slot` pairing (:301) and equal track counts. Per the plan, this keeps T-6551's behaviour.

`track_on_past_crossover` (net/conns.rs:1620) is a separate "past a crossover" step. It uses `is_crossover_single` (crossovers on a double) and stops at stations. It already existed and is the plan's "Not asked for" item for doubles. The code health review should fold it if that follow-up lands.

## 2. Stops at forks and 3+ end nodes; loops end: PASS

- `crossover_through` only lets a 3-end node through when exactly one end is a `crossover_across` piece and the other two are on opposite sides (:406, :413-425). 4+ end nodes and passing-loop forks stop the walk; passing-loop legs fail `crossover_across` through its rejoin check at :385.
- A stub siding fails `stub_crossover` (stubturn.rs:87, its bare end has no link), so the walk stops there.
- A taper or a double on the far side fails `ok(oe)` (:298).
- Stations at 2-end nodes are passed, as since T-3957. The plan reads the Goal's "station" as a forking station, and says so.
- Loops end: `seen` (:281, :298) stops a ring, and the backward pass breaks at once on already-seen pieces.

## 3. The crossover and the other leg keep their ways: PASS

- Started on a crossover, the trace returns only that piece (the :278 guard; check note Fix 1 is folded in).
- `past_crossover` never returns the crossover's own end, and :298 refuses to step onto a `crossover_across` piece, even at a 2-end node.
- The other leg is never reached: from the host's end, the only step goes to the opposite host end.
- The test asserts this at oneway_tests.rs:108-111 and :118-121. On master its `reach == upper` assertion would fail, so it does test the fix.

## 4. Readers of the result: PASS

- **`agreed_way`** reads only the trace's two end pieces (:325-330). Those are now the true rail ends. The crossover nodes inside the trace are not voted, which is right.
- **`spread_ways` / `oneway_plan`**: same (piece, slot, way) entries, just more pieces, one `Op::Batch`. So undo is still one step, and line checks still refuse and name the line.
- **`oneway_reach`**: the pieces of the asked edge are deduplicated through `have` (oneway.rs:433, :442).
- **The pick** (blueprintPick.ts:114-124): a flat list of edges, so the shape is unchanged.
- **T-7157's "+ add a track along a stretch"**: `pickStretch` (blueprintPick.ts:711-762) only counts picked pieces at each node. A double-click pick that now passes a crossover node gets the + offered. The same pick was already possible by Shift-click before this change. Whether adding a track there is allowed is decided by the sim's add-track dry run (`useAddTrack` → `a.ok`), so nothing can crash. Worth one look in the landing's game run.

## Simplicity: PASS

Nothing is stored and repaired. It is one pure read step shared by two walks, and the plan explains why `track_trace` can't simply call `run_through` (the `joint_slot` check).

## On the edge (a question, not a finding)

`crossover_across` (ways.rs:363-402, T-7112's rule) treats any one-piece connector as a crossover, however long. That covers a connecting curve from single line A to a separate single line B, or to a double main line. The connector's piece count decides what happens:

- **One piece:** setting a way on A now carries on past that junction.
- **Two or more pieces** (drawn in two strokes, or split): the junction stops it.

A player can't see that difference. The automatic way has worked this way since T-7112. This change gives the same behaviour to the set way and the double-click pick. It isn't a regression against the plan, which names `past_crossover` as the rule. Fixing it means changing what counts as a crossover, a rule change for both ways, so it would be **PLAN CHANGE: limit `crossover_across` to real crossovers (short pieces between tracks running beside each other)**. That only applies if Anita counts such a junction as a fork. The new `t7117_set_way_stops_at_a_fork` test covers only a passing loop.

## Watch when the tests run

tracksel_tests.rs's `kerbside` scene turns automatic crossovers on (:31) and reads `track_trace` through `leg_ways`. If an automatic crossover lands between the two legs, `t3662_one_kerbside_piece_switched`'s length assertion at :67 changes. The plan's stop rule (ask before changing an expected result) covers that.

VERDICT: PASS

**For Anita** (to relay)

Questions
- A one-piece connecting curve between two separate lines counts as a crossover since T-7112, so a direction set on the line now carries on past that junction; drawn as two pieces, it stops there. Is that junction a fork to you (the walk should stop), or is it fine as is? If it's a fork, the fix changes what counts as a crossover for both the automatic and the set way.
