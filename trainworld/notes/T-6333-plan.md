**Mid-build call (orchestrator 4, 12-13, from notes/T-6333-diag.md):** stop rule 1's cross-build comparison is replaced by a same-network probe: one tree-only Korea load with a temporary flag in `HopBounds` restoring master's straight-line estimate; after the load, run each running line's search with both estimates on the same network and print cost, states settled and whether it capped, plus per-hop times for any line whose costs differ. Pass: every line where neither search capped has equal cost (within float rounding). The flag is removed before the report. In the same load, print `propose_cycle` for line 105 (a follow-up outside this task if a crossover saves more than 20 s).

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

1. `net/cycle.rs#hop_time` (new, `impl Network`): the shortest running time between two node sets on the track
   graph with every direction allowed. It steps over (piece, part), never over tracks: from a node's ports
   (`node_ports[n].ends()`, the part from `enter_part`) and, at an anchor, both parts beside its cut (`cut_at`: k and
   k + 1). Each step costs that part's running time, which is the same on every track of the piece (derived.rs cuts
   all tracks alike): `d_time` of any track's derived edge for the part (`d_of`), or `edge_time` with no cuts. It
   never asks a track's way (no `port_entries`, no `track_of`), so wrong-way legs, stub legs, shunts and one-way
   pieces can't make it overestimate. It is an A* with the straight line at `v_top` as its estimate, so it stays near
   the hop; it returns None only when its open set empties (the stops aren't connected at all).
2. `net/cycle.rs#HopBounds` (new, a plain local value, not stored): built once per `route_cycle_search` call from the
   line's distinct stop pairs (both runs; a pair and its reverse share one entry, the graph being undirected), and
   handed to every `Pass::new` of that call (`search_one`, both passes of `LapMode::Either`, lap 0 and lap 1). Each
   bound is scaled by `1 - 1e-9` so a sum taken in another order than the search's can never round above the true
   cost (see Check findings).
3. `net/cycle.rs#Pass::new`: `aim[k]` becomes (stop node, stand-in node, rest): `rest` sums hop bounds instead of
   `passage_m / v_top` between stops. A hop bound is the least over its end nodes: the stop's node and, for a stand-in
   (`serves != node`), its served station, at both ends. Turnaround stands stay exactly as now. Return None only when
   every pair of some hop is unconnected.
4. `net/cycle.rs#Pass::rest`: the straight line from the current node to the nearer of the layer's two stop nodes at
   `v_top`, plus `aim[k]`'s rest. (Master measures to the stop node only, which overestimates when the train stands
   at the stand-in.)
5. `net/cycle.rs#route_cycle_search`, `#search_one`, `#route_lap`: pass the `HopBounds` through. `cycle_starts` is
   not touched.

## Readers, from a search (master)

| Thing | Reader (file:line) | Owner |
|---|---|---|
| `aim` | net/cycle.rs:582, :590, :628 (built in `Pass::new`), :658 (`Pass::rest`) | `Pass::new` |
| `Pass::rest` | net/cycle.rs:769, :909 (`Pass::search`, unchanged) | `Pass` |
| `v_top` | net/cycle.rs:580 (`Pass::new`), :659 (`Pass::rest`) | `Pass::new` |
| `Pass::new` | net/cycle.rs:1170 (`search_one`), net/cycle_tests.rs:202, :231 | `Pass` |
| `search_one` | net/cycle.rs:1084 (`route_cycle_search`), :1145, :1150 (`route_lap`) | `Network` |
| `route_lap` | net/cycle.rs:1088, :1099 (`route_cycle_search`) | `Network` |
| `SEARCH_COUNTS` (test counts) | net/cycle.rs:914, :957, :993, :1073; wasm/scan_tests.rs:18, :23 | `Pass::search`, `route_cycle_search` (read only here) |
| part time | derived.rs:350 `d_time`, :323 `d_of`, :242 `cut_at`, :215 `enter_part` (read only) | derived.rs |

`Pass::search`, `next`, `stops`, propose.rs `cands`/`into_cands`/`propose_on`, and `cycle_starts` are not edited.

## Deletes

- The `passage_m(s, n) / v_top` hop term in `Pass::new`'s `aim` loop (replaced by the hop bound).
- Master's "nothing after a stand-in" special case in that loop (the least over both nodes covers it).

## What the player will see

Opening an old Korea save, lines 60, 105, 61, 97, 143, 153, 158 and 160 come up running with their crossovers (or,
for 60 and 105, on existing track) from the first frame, instead of a legacy turnback alert or a stopped line, and the
load does not get longer; it should get a little shorter, since searches that closed after 200,000 states now close
sooner. Other big worlds with high-speed track gain the same way on long lines. Routes do not change: every line takes
the same cheapest cycle it did, except where two cycles cost exactly the same. Editing long lines may feel slightly
quicker. Lines 6 and 14 stay as they are (room cases, not budget).

## Edit time and derived state

- **Ok.** Hop bounds are worked out once per `route_cycle_search` call, one small query per distinct stop pair: about
  58 on Belgrade's 58-stop line, where Neon counted 116 per pass. They are shared by every pass of that call: both
  `LapMode::Either` passes, both laps, and `propose_on`'s clash re-searches, which reuse the same `Pass`. A slot
  priced on a stop hover or click still pays them once, but they cost less than that slot's own search ever can. Each
  query pops nodes near one hop, with no successor work, and the search it serves settles at least one full state per
  entry of the cycle, hundreds on such a line. Belgrade slots take about 250 ms and NYC slots about 2.5 ms (T-6342's
  log). On Belgrade the tighter bound should cut the wrong-slot searches that wander to the cap. Gate: `belgrade_stop_probe` (ms,
  settled, capped per phase) and `edit_scans_real_nyc` beside master in the same run, as a stop rule.
- No whole-world scan inside a loop over stops. The one exception is a hop whose stops aren't connected: its query
  floods that component once, and then the pass returns None at once instead of flooding it per layer and per start.
- Considered and rejected: computing the tight bound only for searches that run long. Rerunning a capped search
  doubles the cost of the existing-track searches that can never close (several per long line at load), and switching
  bounds partway through a search means editing `Pass::search` (held by t6336b). Also rejected: once per edit across
  slots, which needs a memo that must follow the track as it changes.
- Derived state: none. `HopBounds` is a local value of one search call, dropped with it; nothing to keep in sync.

## Tests and done

- `net/cycle_tests.rs#t6333_far_fast_track_leaves_the_bound` (fails on master): copy `t5415_settle_cap_per_pass`'s
  fixture. Build the `Pass`, then add an unconnected high-speed piece far away and build it again. Show `rest` at a
  state standing at stop e on its layer is the same in both and equals the track time back to w plus the terminus
  stand. On master the high-speed piece halves it.
- `net/cycle_tests.rs#t6333_bound_is_a_lower_bound`: on the same fixture, on `t6253_one_pass_all_starts`' fixture,
  and on that fixture with E's track set one way and with E as a stand-in (`serves != node`), `rest` at every start is
  at most the found cycle's cost minus that start's entry time.
- Existing `t5415_settle_cap_per_pass` and `t6253_one_pass_all_starts`: only the extra `Pass::new` argument changes,
  every assertion stays, and both pass.
- Done, in order:
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6333`, then `test --full` (every pinned cycle unchanged).
  - Korea, tree and master in the same session: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test
    t6332_korea_old_lines --save ../../artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save
    --ignored --nocapture`. Add a temporary print to it (removed before landing): `Network::take_search_counts()` after
    the load, the mended and stopped lists, and each running line's cycle cost (for stop rule 1).
  - `belgrade_stop_probe` (needs `TW_PROBE_SAVE`) and `edit_scans_real_nyc`, both beside master.
  - `node trainworld/checks/gates.mjs --change fix`.

## Stop rules (Korea, tree against master in the same session)

1. Any line whose cycle cost differs from master's (the full suite, or Korea's digests on lines running in both with
   a cost change): the bound overestimates somewhere; stop and report the line and hop.
2. Any of 60, 105, 61, 97, 143, 153, 158, 160 still not mended, or its candidate search still capped: report settled
   counts per search for it and stop. Then the fallback is a second task (below).
3. Korea load time above master's figure in the same run: report both and stop.
4. `belgrade_stop_probe` hover or click ms above master's in the same run, or `edit_scans_real_nyc` counting more
   scans: report both and stop.

## Fallback, only if stop rule 2 fires (separate task, after t6336b lands)

`propose_cycle` reports a capped search apart from "no cycle", and `retry_legacy` retries a capped line once after the
game shows with a larger cap, candidate search only (T-6332's last section). It edits net/propose.rs `propose_cycle`
and wasm/mend.rs `retry_legacy`/`mend_one`, all held by **t6336b**: that landing waits on t6336b.

## Production files

- trainworld/sim/src/track/net/cycle.rs#Pass::new#Pass::rest#hop_time#HopBounds#route_cycle_search#search_one#route_lap
- trainworld/sim/src/track/net/cycle_tests.rs#t6333_far_fast_track_leaves_the_bound#t6333_bound_is_a_lower_bound#t5415_settle_cap_per_pass#t6253_one_pass_all_starts
- trainworld/sim/src/track/wasm/mend_tests.rs#t6332_korea_old_lines (temporary print only, reverted before landing)

## Check findings (Neon, notes/T-6333-check.md), each checked against master

- **One-way pieces: right, adopted.** `port_entries` (compile.rs:387-392) keeps only tracks whose way runs out of the
  node, and `cycle_starts`' anchor branch keeps only entries with `track_of`. A bound built on them could miss the
  wrong-way legs the search takes (`stub_steps`, `stub_shunt_out`, legacy exits, shunts) and overestimate.
  `hop_time` now steps over (piece, part) with no way check; `entries_out` is dropped and `cycle_starts` untouched.
- **Stand-in in `rest`: right, adopted.** `stand_at` (runs.rs:65) lets a stop stand at `node` or `serves`, but
  master's `rest` measures to `node` only. `aim` keeps both nodes and `rest` takes the nearer.
- **Float rounding: right in principle, adopted.** The search breaks on `f > price` (cycle.rs:777), so a bound equal
  to the true cost but summed in another order could round a hair high and keep a tie a few 1e-12 s dearer, enough
  to fail an exact cost assertion (t5415). The `1 - 1e-9` scale on each hop bound keeps it strictly below.
- **Edit time: right that Pass::new runs per slot.** Answered without a cache: one bound per distinct stop pair per
  search call, shared across its passes, plus stop rule 4 (Edit time above).
- **Table and done command: right.** cycle.rs:1073 added. The Korea test is ignored: `--ignored --nocapture` added,
  with a temporary print. gates added.
- Why this stays a lower bound, step by step (cycle.rs `next` and `search`): every step pays `entry_time` of an existing
  entry, which is never below its part's time. Turn, stand, tie and crossover charges are never negative. A
  same-piece candidate (`cands`, not turning) ends on the same node, and a shunt or stub leg comes back to the node it
  left. The close subtracts only the start entry's time, which it had just added. A waypoint lies on some path
  between its stops, so the stop-to-stop bound still holds.

## Order, overlap, estimate

No overlap with open trees: t6336b holds `Pass::search` in net/cycle.rs, which this leaves alone. It edits
`Pass::new`, `Pass::rest`, the plumbing in `route_cycle_search`/`search_one`/`route_lap`, and two new items in the
same file; t6336b's tree has no changes yet. Orchestrator: confirm "net/cycle.rs search" in t6336b's claim means
`Pass::search` only. t6283c and t6314 touch other files. Land before t6336b's tree rebases if possible. Estimate:
about 100 min of one agent: the helpers and `aim` change, two small tests, the full suite, two Korea loads of about
4 min each, and the Belgrade and NYC edit probes. Builder: Gemini Neon (track work).

Edit time: ok (one bound per stop pair per search call, gated by stop rule 4). Derived state: none.

VERDICT: simplest
