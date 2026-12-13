# T-6333 plan: the cycle search's estimate of the rest of the cycle uses the track, so long lines close under the cap at load

Written 12-13 against master 2c2a5979c, read only. Paths under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Sources: notes/T-6332-plan.md (probe and last section), notes/T-6323.md (search budget measurement),
notes/T-6313.md, notes/T-6282-diagnosis.md. No track-rules row changes: the search returns the same cheapest cycle.

## Why the budget runs out (cause, from the code)

`Pass::search` (net/cycle.rs) is an A* search over states (start, entry, layer, lend). It settles every state whose
cost plus `Pass::rest` is below the best cycle's cost before it can stop. `rest` is the straight line to the layer's
next stop, then stop to stop, all at `v_top`, which `Pass::new` sets to the fastest track kind anywhere in the world.
Korea has high-speed track (320 km/h, params.rs) and its lines run regular track (at most 160 km/h), so `rest` is at
most half of the true remaining time, less with curves. The gap adds up over every hop still ahead: at the first
layers of a 60-layer line it is about half the whole cycle, tens of minutes, so the search settles nearly every entry
it can reach in that time, in each early layer, once per start (8 at a quad-track end) and per lend bit, before any
closing cycle can be confirmed. That is why the lines that cap are the long ones in a world with high-speed track
(61: 68 layers, 143: 62, 97: 36, 153: 34; also 46 and 96), and why a 10x cap mends them: the search is correct, just
blind. A turn that costs extra (a crossover, a far reversal) adds its cost to the same gap; that part is real.

Not the cause: repeated states (best_at dedups by the full state; `start` must stay in it because the cycle has to
close onto the entry it left on). Not addressed here: existing-track searches with no cycle at all (no turn without
a crossover) still use their whole 200,000 states, as on master; that load time is T-6324's.

## Simplest model and invariant

- **Invariant:** for each layer k, `aim[k].1` (the least the cycle costs from standing at layer k's stop on) is the
  shortest running time between its remaining stops on the track itself, with direction, turns and dwell ignored,
  plus the turnarounds still to stand. Master's is the straight line at the world's top speed.
- It stays a lower bound (every real step pays `entry_time` of an entry on that graph; candidates cross between
  tracks of one piece, shunts and stub legs come back to their node), so A* returns the same cheapest cycle, only
  settling far fewer states. The term from the current entry to the next stop keeps the straight line (one hop: small gap).
- **Why nothing simpler works.** A 2,000,000 cap: +164 s on Korea (T-6332). A retry after the game shows: the lines
  sit on a legacy turnback or stopped until then, it needs a capped-versus-no-cycle report through propose_cycle and
  retry_legacy (both held by t6336b), and every other long line keeps paying the waste. A per-line top speed: entry
  times are track-only and any line may run on high-speed track, so it would overestimate. Dropping `start` from
  the state: inexact (the close depends on it).

## Changes

1. `net/cycle.rs#Pass::new`: build `aim` from hop bounds instead of `passage_m / v_top` between stops. A hop bound
   is the shortest track time between the two stops' nodes; where a stop is a stand-in (`serves != node`), the
   smaller over its two nodes, at both ends of the hop (master adds nothing after a stand-in; that stays allowed but
   the new bound is tighter and still a lower bound). Keep the turnaround stands exactly as now. A hop with no
   track path between its stops means no cycle: return None (the search would flood and return None anyway).
2. `net/cycle.rs#hop_time` (new, `impl Network`): point-to-point shortest time between two nodes on the track graph,
   undirected, ignoring barred and one-way pieces (still a lower bound), each step costing `entry_time` of the entry.
   A* with the straight line at `v_top` as its own estimate, so it explores only near the hop. Neighbours come from
   the entries leaving a node.
3. `net/cycle.rs#entries_out` (new) taken out of `Network::cycle_starts`: every track leaving a node by a port, or
   both ways along its piece at an anchor. `cycle_starts` calls it and adds the stub first legs as now, so the two
   share one enumeration.
4. `Pass::rest` unchanged in shape (straight line to `aim[k].0` plus `aim[k].1`).

## Readers, from a search (master)

| Thing | Reader (file:line) | Owner |
|---|---|---|
| `aim` | net/cycle.rs:582, :590, :628 (built in `Pass::new`), :658 (`Pass::rest`) | `Pass::new` |
| `Pass::rest` | net/cycle.rs:769, :909 (`Pass::search`, unchanged) | `Pass` |
| `v_top` | net/cycle.rs:580 (`Pass::new`), :659 (`Pass::rest`) | `Pass::new` |
| `Pass::new` | net/cycle.rs:1170 (`search_one`), net/cycle_tests.rs:202, :231 | `Pass` |
| `cycle_starts` | net/cycle.rs:1171 (`search_one`), net/cycle_tests.rs:203, :226 | `Network` |
| `SEARCH_COUNTS` (test counts) | net/cycle.rs:914, :957, :993; wasm/scan_tests.rs:18, :23 | `Pass::search` (read only here) |

`Pass::search`, `next`, `stops`, propose.rs `cands`/`into_cands`/`propose_on` are not edited.

## Deletes

- The `passage_m(s, n) / v_top` hop term in `Pass::new`'s `aim` loop (replaced by the hop bound).
- The port/anchor half of `cycle_starts`' body (moved into `entries_out`).

## What the player will see

Opening an old Korea save, lines 60, 105, 61, 97, 143, 153, 158 and 160 come up running with their crossovers (or,
for 60 and 105, on existing track) from the first frame, instead of a legacy turnback alert or a stopped line, and the
load does not get longer; it should get a little shorter, since searches that closed after 200,000 states now close
sooner. Other big worlds with high-speed track gain the same way on long lines. Routes do not change: every line takes
the same cheapest cycle it did, except where two cycles cost exactly the same. Editing long lines may feel slightly
quicker. Lines 6 and 14 stay as they are (room cases, not budget).

## Edit time and derived state

- Per search: one point-to-point query per stop layer (about 30-70 for these lines), each exploring around one hop.
  No whole-world scan inside a loop over stops, except a hop whose stops are not connected, where the query floods
  that component once and the search then ends at once instead of flooding it in every layer. No cache skipped, no
  whole-save work per edit. Check with the T-5813 scan test (wasm/scan_tests.rs) and `belgrade_stop_probe`'s ms beside
  master; if a preview gets slower, memo hop times per `Pass`-sharing call (same stop pairs recur in the two runs).
- Derived state: none. Hop bounds are computed per `Pass` and dropped with it.

## Tests and done

- `net/cycle_tests.rs#t6333_far_fast_track_leaves_the_bound` (fails on master): copy `t5415_settle_cap_per_pass`'s
  fixture. Build the `Pass`, then add an unconnected high-speed piece far away and build it again. Show `rest` at a
  state standing at stop e on its layer is the same in both and equals the track time back to w plus the terminus
  stand. On master the high-speed piece halves it.
- `net/cycle_tests.rs#t6333_bound_is_a_lower_bound`: on the same fixture and on `t6253_one_pass_all_starts`' fixture,
  `rest` at every start is at most the found cycle's cost minus that start's entry time.
- Existing `t5415_settle_cap_per_pass` and `t6253_one_pass_all_starts` unchanged and passing.
- Done: `python trainworld/tools/agent_cargo.py test --full` (routes: every pinned cycle unchanged), then the Korea
  day-1737 probe `t6332_korea_old_lines` with `--save`, printing `Network::take_search_counts()` after the load and
  the mended/stopped lists, on the tree and on master in the same session.

## Stop rules (Korea, tree against master in the same session)

1. Any line whose cycle cost differs from master's (the full suite, or Korea's digests on lines running in both with
   a cost change): the bound overestimates somewhere; stop and report the line and hop.
2. Any of 60, 105, 61, 97, 143, 153, 158, 160 still not mended, or its candidate search still capped: report settled
   counts per search for it and stop. Then the fallback is a second task (below).
3. Korea load time above master's figure in the same run: report both and stop (memo per change 2's note).

## Fallback, only if stop rule 2 fires (separate task, after t6336b lands)

`propose_cycle` reports a capped search apart from "no cycle", and `retry_legacy` retries a capped line once after the
game shows with a larger cap, candidate search only (T-6332's last section). It edits net/propose.rs `propose_cycle`
and wasm/mend.rs `retry_legacy`/`mend_one`, all held by **t6336b**: that landing waits on t6336b.

## Production files

- trainworld/sim/src/track/net/cycle.rs#Pass::new#hop_time#entries_out#cycle_starts
- trainworld/sim/src/track/net/cycle_tests.rs#t6333_far_fast_track_leaves_the_bound#t6333_bound_is_a_lower_bound

## Order, overlap, estimate

No overlap with open trees: t6336b holds `Pass::search` in net/cycle.rs (this edits `Pass::new` and two new helpers in
the same file, a few hundred lines away; its tree has no changes yet), t6283c and t6314 touch other files. Land
before t6336b's tree rebases if possible. Estimate: about 90 min of one agent (two helpers and an `aim` change, two
small tests, the full suite, two Korea loads of about 4 min each). Builder: Gemini Neon (track work).

VERDICT: simplest
