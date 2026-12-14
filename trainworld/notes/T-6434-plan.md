# T-6434 plan: Chengdu line 7 is a ring again (pack line 14)

Written 12-13 against master 28801bcdf, read only. Builder: Astra (codex_agent.py) for the code; the rebuild and
ship are a data step in the same tree (see Done). Scratch evidence: artifacts/trainworld/scratch/planner6434/
(dump14.txt, gap.txt, seams.txt, rings.txt, graph_seam.txt; the .py beside each made it, read only).

## What is wrong (found by reading the shipped pack, not the mend)
- Pack line 14 is Chengdu Metro Line 7, the 31-station ring (32 stops, Cuijiadian at both ends). Real Line 7 is a
  closed loop; Dongpo Road and Cultural Palace are neighbours on it.
- In `data/packs/real/chg.save` (built 11-29, unchanged since) the ring's track is **not closed**: it stops in two
  bare ends, nodes 312 and 438, 9.3 m apart, between Dongpo Road and Cultural Palace (gap.txt).
- So the saved path (188 entries) runs Cuijiadian to Dongpo Road, on 1.1 km to bare end 312, reverses (step 50,
  the T-6336 failure), runs **the whole ring backwards non-stop** past 16 of its own stations, reverses again on a
  100 m stub at 438 past Cultural Palace (step 144), then serves the other 15 stations (dump14.txt). 32 pieces are
  run both ways.
- Only Chengdu has this: across all 44 shipped packs, no other line reverses at a nameless bare end, and the other
  27 ring lines (Beijing 2 and 10, Seoul 2, Madrid 6 and 12, Moscow 5/11/14, Osaka loop...) run no piece both ways
  (seams.txt, rings.txt). The 24 other T-6336 lines reverse at real terminal stations and are mended.
- **Cause, in the pack builder** (`pipeline/realcorridors.py`): OSM maps Line 7 as two twin-bore ways that are each a
  closed chain (junction a = junction b, 38.5 km; graph_seam.txt, chains 168192 and 168193). A route around a closed
  chain crosses its closing point as two legs, (c, s, L) then (c, 0, t) (`realroute.Graph.route`). `line_items` lays
  those on the master by along and `turns()` reads the jump from L to 0 as **two turn-backs**: the run is cut into
  "to the end", "end back to start" (the 30 km backwards run) and "start onwards". The cut points at along 0 and
  along L are never joined, so they become two bare ends, and `realshared.track_model` gives the turn at the
  stop-less node by Cultural Palace its dead-end stub (the T-3790 rule, realshared.py:28-29, :421-433).

## Simplest model and invariant
- **Invariant: a closed corridor master has no ends.** Along it is a ring: a run that crosses its closing point
  continues, it never turns back there, and the master's along 0 and along L are one node.
- **The rule that gives it:** on a closed master (graph.ja == graph.jb), two consecutive alongs of one run more
  than half the master's length apart are a wrap. `line_items` cuts the run there (the sample at the end closes the
  first run, the one at the start opens the next) and applies `turns()` to each wrap-free part. Nothing else
  changes: `build()` already joins a line's consecutive run ends into one node (`prev_end`, realcorridors.py:514-515),
  so the two seam cut points become one node and the ring closes. Half the length is the only figure: no real run
  moves half a ring between two samples STEP apart.
- **Stored once:** the shipped pack then holds Line 7 as a plain ring (path about 94 entries, no reversal), so the
  game has nothing to mend.
- **Why nothing simpler works:**
  - Mending at load (what T-6336 left open): even if a mend were kept, Line 7 would run 30 km non-stop backwards
    around its own ring every lap and turn twice in tunnels. A player would see an obviously wrong line, and the
    mend repairs a wrong store on every load.
  - Welding bare ends at load or in `resave`: needs a distance rule that would also weld real side-by-side platform
    ends (Tianfu Railway Station and Jinxing have bare-end pairs 9 m apart, seams.py), and repairs instead of building
    right.
  - Hand-editing chg.save: the next rebuild brings the seam back.

## Places that change
- **pipeline/realcorridors.py `line_items`**: takes the closed masters' lengths (new argument). Its last stage
  ("runs cut where they turn back") first cuts each run at wraps, then at `turns()` within each part. Stop alongs
  follow their samples into the part they fall in, as now.
- **`build`**: passes `{m: graph.len[m]}` for masters with `graph.ja[m] == graph.jb[m]`.
- **`turns`**: unchanged; it only ever sees wrap-free alongs.
- **Module docstring**: one sentence: a closed chain is a ring whose run across its closing point continues.
- **Data, by the data step:** `pipeline/realauto_keep/chg.json` (`realauto.py keep chg data/packs/real/chg.save`,
  so the rebuild keeps exactly the shipped 23 lines, as Moscow's list does), and the rebuilt `data/packs/real/chg.save`.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `line_items` | realcorridors.py:384 (def), :485 (only caller, `build`) | realcorridors.py |
| `turns` | realcorridors.py:367 (def), :440 (only caller, `line_items`) | realcorridors.py |
| `build` | realnet.py:1531-1532 (`corridors`); realauto.py:755 (build step) | realcorridors.py |
| corridors JSON line paths | realsave.rs:332-351 (`--shared`); realshared.py:76 via realcorridors.py:1042; realauto.py:801 | realcorridors.py |
| turn-back stub, loop piece | realshared.py:421-433 (stub at a stop-less turn: no longer reached for Line 7); :492 (a piece with both ends on one node gets a node halfway: already handles rings) | realshared.py |
| partway-turn log | realsave.rs:565-571 ("turns back partway"; Line 7 should leave it) | realsave.rs |
| `_fake_graph` (fixture) | test_real_tram.py:14 | test_real_tram.py |

## Deletes
- Nothing in code.
- In data: Chengdu's 100 m dead-end stub past Cultural Palace, the two bare ends at the seam, and Line 7's 188-entry
  wrapped path (replaced by the ring).

## What the player will see
Starting Chengdu's real world network, line 7 runs as the ring it is, both ways around, with its 31 stations. On
master it starts stopped (the load can't mend it, and it raises no alert). Nothing else in Chengdu changes: same
lines, stations and stops. Saves already started on the old Chengdu network keep line 7 stopped. Changelog: one fix
item ("Chengdu's real world network: line 7 runs as a ring again"), area sandbox/real networks, `--fix`,
`--note "T-6434"`.

## Not asked for
- Old Chengdu saves keep line 7 stopped (silently). Should a load close the 9 m gap in them? I'd say no: it needs a
  load-time track weld for one city's old saves, and saves are hers to keep loading, not to repair.
- Idea, tooling only: `realauto.py report` could print each city's "turns back at a node it does not stop at" count
  (realshared already counts it), so a wrap like this shows at build time. No question needed if wanted.

## Edit time and derived state
- **Edit time:** untouched (pipeline only). Load time unchanged; Chengdu's first load may get faster (no mend retry).
- **Derived state:** none. The ring is built once into the pack.

## Production files
- trainworld/pipeline/realcorridors.py#line_items#build (and its module docstring)
- trainworld/pipeline/test_realcorridors.py#* (new)
- Data step, at landing: trainworld/pipeline/realauto_keep/chg.json (new), trainworld/data/packs/real/chg.save,
  and whatever `realauto.py ship` rewrites in the app's real-network list.

## Step 0 (worker, about 10 minutes): show the test fails on master
New `pipeline/test_realcorridors.py`, fixture `_fake_graph` imported from test_real_tram.py (no copy). One closed
chain (a ring, about 4 km, junction a = b), a metro line of about 6 stops around it whose closing point lies between
two stops, as Chengdu's does. Hops come from the fake graph's own `route` (so the legs cross the closing point as the
real router's do); then `map_chains` and `line_items`.
- **Test 1, clockwise:** every run's alongs move one way only; consecutive runs on the closed master meet at its two
  ends; the runs cover the ring once (summed along change about one ring length).
- **Test 2:** the same line with its stops reversed (alongs falling across the closing point), same claims.
- Run with `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_realcorridors.py` on master's
  realcorridors. **Stop rule:** both must fail on master with a run from the master's end back to its start. If
  either passes on master, or fails some other way, stop and report: the wrap is not where this plan says.

## Done command, tests, budget
- Worker: both tests pass; `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_real_tram.py` still passes;
  `venv/Scripts/python.exe -m ruff check trainworld/pipeline/realcorridors.py trainworld/pipeline/test_realcorridors.py`;
  `node trainworld/checks/gates.mjs --change fix`.
- **Data step** (workers can't run `realauto.py build`; the orchestrator or a Sonnet data builder on the same tree,
  rules at the top of docs/world-run.md, a cores claim, nothing written to data/packs until ship):
  1. `realgraph.py cn --lines <scratch>/graph --lines-only` (the lines graph realcorridors reads is not on disk).
  2. `realauto.py keep chg trainworld/data/packs/real/chg.save "shipped 11-29"`.
  3. `REALNET_OUT=<scratch>/out REALGRAPH_DIR=<scratch>/graph realauto.py build chg` with the tree's pipeline.
  4. Compare with the shipped chg.save in the same run: `seams.py <scratch>/out` and `rings.py <scratch>/out`
     (planner6434 scratch). Chengdu: 0 bare-end reversals; line 7: 0 pieces both ways, 0 reversals; `dump14.py 14 <scratch>/out/chg_real.save`
     shows the ring closing with no SAME-PIECE-BACK step at a bare end. The same 23 line names and stop-name lists
     as the shipped save; auto_chg.json `pass`; auto_chg.log has no "turns back partway" for line 7.
  5. T-6336's pack probe (artifacts/trainworld/scratch/t6336c/probe.rs, included in load_timing_tests.rs only while
     it runs, `T6179_SAVE` = a folder holding only the new save): no STRICT line, nothing broken, load_stopped empty.
  6. `T3225_UNTIL=drawn SHOTS=0 node trainworld/checks/t3225-real-load.mjs http://localhost:<port>/ chg` on the
     tree's Vite with the new save staged: 23 lines drawn, no page errors.
  - **Stop rule:** any other line's name or stops differ, any line stops, or line 7 still reverses: don't ship, report.
  7. At landing: back up chg.save to data/work/pre-T6434/, then `realauto.py ship chg` (refuses any lost route or
     station).
- Budget: no sim change, so no Rust suite and no NYC figure diff; the probe and one browser load are this task's own
  done condition.

## Estimate
- Code: about +25/-5 in realcorridors.py plus a 60-line test. Nearest Astra runs: T-6439 8.6 min, T-6336c 13.7 min,
  T-6336 20.5 min (agent-tokens.jsonl). **Worker about 20-25 min including Step 0.**
- Data step: lines graph and one city build (T-3769: four cities in about 2 min, plus the cn lines graph, unmeasured),
  the probe's build and run, one browser load: **about 30-40 min, Sonnet.** One landing.

VERDICT: simplest
