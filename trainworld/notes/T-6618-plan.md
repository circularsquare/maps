# T-6618 plan: old saves load without fake diagonal joins

Read-only plan, 12-16, on master 95f3030b0. Probed in Node with master's WASM (built 04:48 at 5e156dc5b; only a
scissors change landed since) on her held saves, with a scratchpad script not kept. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. **One landing, Astra, about 60 min.**

## What is left (the nodes T-6604's note did not list)
16 at T-6604's close; **12 on master now**, all one kind: a 1-to-1 stored join between two pieces of 2+ tracks whose
drawn rails end 1.5-6 m apart at a plain joint, so `leads_at` draws a thin diagonal. Helsinki days 75 and 77 have none
any more (cause not checked). Gaps in metres:

| Save (level) | Node | Pieces (tracks) | Gap | Why the rails miss | Line over it |
|---|---|---|---|---|---|
| helsinki-day-95 (82) | 542 | e686 (2, station 543's platform reaches the node) / e442 (2, 5 m) | 3, 3 | e442 laid at +-5, e686 drawn +-2 | 36 |
| helsinki-day-95 / day-97 (82) | 623 | e533/e534 (4, station 624 pushes the outer track 6 m to the node) / e528/e529 (2) | 6 | the double is not pushed | 23 (day 97) |
| boblovespi-day-506 (87) / 511 (90) | 4874 | e4075 (2, station 4875 pushes +-3 to the node) / e4073 (2, 10 m) | 3, 3 | push stops at the joint | 91 |
| boblovespi-day-506 / 511 | 4914 | e4108 (2, 20 m) / e4106 (2, 58 m), both pushed by station 4911 | 1.5, 1.5 | laid +-2 against +-3.5 | 1 |

`settle_old_joins` step 3 keeps these joins on purpose (no rail across meets, and dropping them stops the line). The
joins are right; the rail ends are what is wrong.

## Simplest model and invariant
**Invariant: a stored join between tracks of two pieces of 2+ tracks meets on the drawn rails (within `LEAD_M`), so no
lead is ever drawn between two such pieces.** Old saves reach it once on load, by storing an end ramp: the joined end
with more room to a platform is eased onto the rail it joins, with `end_eases(.., EndFrame::Drawn)`, the call edits
(`end_ops`), T-6576's station re-ease and `store_missing_ends` already use. Joins never change, so routes don't.
Same shape as T-6580's `store_linked_ends`: a one-time load step below a new save level, its result stored in the
track's own `TrackEase` records.

**Why nothing simpler works.**
- Re-pairing: no rail across meets at any of the 4 places (settle's step 2 already looked).
- Dropping the joins: lines 36, 23, 91 and 1 stop.
- Drawing leads full width: a drawing rule recomputed every frame over a dead rail stub, with no stored rail under it.
- Storing the lead's own path on its host (T-6580's exact-copy way): the host is the station's piece at 3 of 4
  places, so its platform track would bend away from the platform over the last 40 m.
- Re-solving the station spreads so the push carries across: moves whole stations' tracks; T-6518 decided loads keep
  pushes as saved.
- Gating on `conns_old` (level below 94) alone: saves written by 0.5.0.3/0.5.0.4 after their own conversion carry the
  gaps at 94 and up. Hence a new level.

**Track rules (goal T8): 0 rows added, 0 removed, 0 reworded.** R9 ("Tracks meet end to end at nodes...") is the rule
this makes true for old saves: its Code cell gains `ends.rs` `meet_old_leads`, its Check cell the new test. Count stays.

## Changes
1. **ends.rs, new `Network::meet_old_leads`.** Every lead `leads_at` gives over all live pieces where both `piece`
   and `single` hold 2+ tracks; for each, its two rail ends as `LaidEnds::tracks`: the source end (`single`'s end at the
   node, `track`'s key) and the one rail of `piece` that `joined_rails(node)` pairs with it. One `end_eases(Drawn)`
   over all of them; store each result with `set_eases`, touch the piece, derive the touched pieces, clear the flag
   (as `store_linked_ends` does). `end_eases` already eases the end with more room first and leaves the other.
2. **save.rs**: `MEETING_JOINS_LEVEL` (master's level plus one), its doc line and `LEVEL >=` assert;
   `trainworld/sim/save-levels/T-6618.level` (no new bytes). **save/decode.rs `decode_read_at`**: `leads_old`.
   **net.rs `Network`**: the `leads_old` field ("never saved"), set false in **net/store.rs `Network::new`**.
3. **wasm/saves.rs `load`**: after the `conns_old` settle block (joins final there), `meet_old_leads` when `leads_old`.
   **wasm/copy.rs `paste`**: the same after its `conns_old` block, so an old clip converts the one way.
4. **trainworld/checks/held-saves.mjs**: `extract` counts leads between two 2+ pieces (`track_rows`' lead rows and
   `edges_info`' track counts) and fails the save with their nodes; a failure without a line id can't be pinned, which
   is right. `loadName` gains `meet_old_leads|leads_old`.
5. **wasm/mend_tests.rs**: new ignored `t6618_old_saves_draw_no_diagonal_links` (`--save`): no lead between two 2+
   pieces; `load_stopped` and `load_stopped_links` empty. `t6518_held_saves_keep_station_pushes`, **expected change
   on purpose**: its eases check on the loaded net skips an end where that net's joined rails now meet and `saved`'s
   same rails were over `LEAD_M` apart (Helsinki 95 and 97 are level 82, inside its 73-87 window).
6. **Docs.** track-rules.md R9 cells; docs/track-and-service.md, the plain joint paragraph's last sentence becomes:
   "Load keeps one-to-one hand links, crossover hosts included; where the joined rails of two pieces of 2+ tracks
   don't meet, the end with more room is eased onto the rail it joins once (`meet_old_leads`, below
   `MEETING_JOINS_LEVEL`)." Changelog: one item, track, `--fix`.

## Stop rules
- A held save still draws a lead between two 2+ pieces after the step (new test, or the count script on master's and
  the tree's WASM in the same run: 12 -> 0): stop, report the node and what `end_target` returned.
- An eased end ramps beside a platform (room below the ramp): stop, report the piece.
- Any expected result changes other than t6518's eases check: stop and report.

## Readers, from a search (owner first)
```
leads_at        ends.rs:428 (owner)  wasm/polylines.rs:136 446 663  wasm/service.rs:753  wasm/snapshot.rs:129  (drawing; unchanged)
end_eases       ends.rs:301 (owner)  world/load.rs:221 (store_missing_ends)  world/reroute.rs:415 (end_ops)  save/tests.rs:1977
joined_rails    ends.rs:100 (owner)  ends.rs:120 129       rail_gap_at_join  ends.rs:108 (owner)  ends.rs:120 130
settle_old_joins  net/conns.rs:798 (owner)  wasm/saves.rs:258  wasm/copy.rs:168
links_old (the pattern leads_old copies)  save/decode.rs:69 (sets)  drawn.rs:330 (clears)  net.rs:1463  net/store.rs:223
                wasm/copy.rs:163  world/load.rs:158
STORED_JOINS_LEVEL  save.rs:465 (owner) 473  decode.rs:68
held-saves.mjs  checks/agent-tree.mjs:50 688  checks/held-saves.test.mjs:9 38
t6518 eases check  wasm/mend_tests.rs:901 (in :869)
```
Owners after: a rail's shape at a joint, its piece's `TrackEase` list; `leads_old`, decode sets it and
`meet_old_leads` alone clears it.

## Deletes
Nothing in code. Checked: `settle_old_joins` step 1 still keeps the hand-linked join (now drawn meeting); `stale_ends`
still keeps single leads open. After T-6718, I6 checks crossings and diagonals with `off_track_pairs` and allows
stored fans at plain joints and between equal counts at junctions, regardless of lead length. One doc sentence is replaced (item 6).

## What the player will see
In old saves, a thin diagonal link between two double or quad pieces becomes a short bend in the track, on the piece
away from the station; station tracks stay put. In her held saves that is 4 places: Helsinki days 95 and 97, and
boblovespi's New York days 506 and 511. Lines 36 (Helsinki 95), 23 (Helsinki 97), 91 and 1 (New York) run along the
bend; expected: no line changes route or stops (held-saves checks it). Two bends are likely tight (3 m over the 5 and
10 m pieces). No strings.

## Not asked for (out of the build)
- Should the edit-time track check (I6) also flag a single join between two multi-track pieces whose rails don't
  meet? Today it flags only ends with two joins; edits laid the game's way make none.

## Goals
T3 true for the held saves after this. **T1 tension:** the load moves 4 rail ends by 1.5-6 m, the kind of load move
close checks counted against T1 (T-6628). Every other choice breaks T3 or stops a line; orchestrator's call, or an ack.

## Edit time and derived state
Edit time: none. Once per load or paste below the level: one `leads_at` over the live pieces, `end_eases` on about 4
ends per save, a derive of the touched pieces. No whole-save work per edit or preview. Service reads no rail offsets
(service/build.rs, lattice.rs), so nothing rebuilds. **Derived state: none**; the ramps are stored records, saved at
the new level; `leads_old` is never saved.

## Production files
```
trainworld/sim/src/track/ends.rs#meet_old_leads
trainworld/sim/src/track/save.rs#MEETING_JOINS_LEVEL
trainworld/sim/src/track/save/decode.rs#decode_read_at
trainworld/sim/src/track/net.rs#Network
trainworld/sim/src/track/net/store.rs#new
trainworld/sim/src/track/wasm/saves.rs#load
trainworld/sim/src/track/wasm/copy.rs#paste
trainworld/sim/src/track/wasm/mend_tests.rs#t6618_old_saves_draw_no_diagonal_links#t6518_held_saves_keep_station_pushes
```
Other files: trainworld/sim/save-levels/T-6618.level, trainworld/checks/held-saves.mjs (`extract`, `loadName`),
trainworld/docs/track-rules.md (R9), trainworld/docs/track-and-service.md.

## Done command, saves, tests
Saves to copy to `artifacts/trainworld/scratch/<worker>/fetched/`: trainsworld-helsinki-day-95.save,
trainsworld-helsinki-day-97.save, trainsworld-new-york-boblovespi-day-511.save (97 and 511 also sit, same bytes, at
scratch/bastioni/fetched and scratch/t6238/fetched, which t6098 and t6431 read).
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6618_old_saves_draw_no_diagonal_links --save <fetched>/<each of the 3> -- --ignored --nocapture
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6431_boblovespi_joins_meet -- --ignored
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6098_bastioni_last_stop_round_trips -- --ignored
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/gates.mjs --change fix
```
At landing (orchestrator, held folder): `node trainworld/checks/held-saves.mjs` (agent-tree runs it: 0 failures, 0
leads), and `t6518_held_saves_keep_station_pushes`, `t6580_held_saves_keep_linked_ends` with `-- --ignored`. Budget:
"Trip figures, sim" without `--full` (no route or capacity change); no figure diff, no benchmarks.

## Overlap and order
- **T-6603** edits wasm/saves.rs `load` too (service rebuild): a rebase, one call. Also mend.rs, world/load.rs,
  service/build.rs: not touched here.
- **T-6617** (loops.rs, wasm/stations.rs): no shared file, but it lays Polska's passing tracks on load, which could
  add or remove leads there.
- **Order: T-6603 and T-6617 first (either order), T-6618 last**, so its lead count and held-saves run see their load.
  If either adds a save level first, renumber `MEETING_JOINS_LEVEL`. T-6625 (ends.rs `EndFrame`) is not running.

## Estimate
T-6580 (same one-time load ease plus level, Astra) 31 worker min; T-6611 (level plus load recovery) 54; T-6604 82.
This: method 15, level and flag and paste 10, held-saves.mjs 10, tests 10, runs 15: **about 60 min**, Astra.

VERDICT: simplest
