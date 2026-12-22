# T-7350 plan: 0.4 saves where single track splits into double convert whole

**Calls made after the code review, 12-21 21:05 (orchestrator, to t7350; they win over the steps below):**
- `ran` holds the lines on every piece that meets a station of the group, not only on the pieces being widened: a line that turns at the station from the double side must not be stopped.
- One refused piece should not hold back other stations. If laying one station per edit (windows worked out again at each) is simpler and deletes `loop_groups`, do that. If it isn't, keep the groups: none of the 42 saves has a station held back by another's refusal, and such a station only stays as it is today.
- `passing_loop_end` should also see a loop laid on the single-track approach when the station's own piece is the double beyond it, if the code confirms the review's finding 1. No line in a 0.5 save may change by it.

**From the check (12-21, T-7350-check.md, passed with these fixes; they win over the steps below):** the Middle Village rule and the smoother platform ends act only on saves a 0.4 build wrote (`level <= save::LEGACY_04_LEVEL`, 41), not on every save below level 73. Read it from the flag T-7360 adds to `Network` in `save/decode.rs`; T-7360 lands first. The test loads at that level and shows nothing is laid one level above. `ran` collects the lines of every piece in a station's group once each, and `laid` counts pieces.

**Call made mid-build, 12-21 09:39 (orchestrator, to t7350):** Anita just made the case by hand: a 0.4 save with single track turning into double, and the same save converted by 0.5. They are the first thing to probe, before the other held saves. Files, readable by you, in artifacts/trainworld/scratch/t7350/fetched/: new-york-2-0.4.save, new-york-2-converted.save (tell from the save level which is which: the names are from the download order), and her pictures of the converted one, 48th-av.png and middle-village.png. Her words: 'these stations look very wonky'. In the pictures the track change falls inside the station: at 48th Av the line swings off the straight track in the middle of the platforms and back, with the single drawn on one side and a sharp corner at each end; at Middle Village the two lines pinch together in the middle of the station and then stand apart again with a gap in the join. So look first at a station standing over the node where one track becomes two: where the converter puts the node, the platforms and the ease between them, against how 0.4 laid it. The fix must leave both stations with straight track along the platforms and the change of track count outside them, or say why that can't be. The two saves become the test for the fix.

# Landing 1 of 2: stations on single track convert with straight track

Rewritten 12-21 from the probe's plan, its check (T-7350-check.md) and the three quick reads. Landing 2 (split singles, stopped
lines) is `T-7360-plan.md`. Paths are under `trainworld/sim/src/track/` unless noted. Nothing was built or run for this plan;
"measured" means the probe worker's runs.

**This differs from the call above in one way:** a save already converted by 0.5 stays as it is (see "Saves already converted").
Opening the 0.4 original again gives the straight stations.

## The fault (measured, and checked in the code)

- **48th Av (`n8`) and Fresh Pond Road (`n5`):** a node station with single track both sides. `lay_old_loops` widens one piece per
  edit, so each new double meets a single across the station and closes onto it, then the second closes onto the first. Both
  halves end at one point in the middle of the platforms.
- **Middle Village (`n3`):** double `e2` one side, two-way single `e3` the other. `wants_loop` asks for single track on every
  side when the station's home piece is the double, so no loop is laid and the double closes to a point at the station's middle.
- **Every loop laid from a save below level 73:** the load still has `ends_state == None`, so `end_eases` uses `old_ramp`: straight,
  40 m, from the piece's end, blind to platforms. A loop's run-out is 25 m (rail) or 35 m (high speed), so the last 15 m (5 m)
  of the platforms narrow at both ends of every such station, with a corner.

## The model

**Invariant: a station whose loop is laid on load has all its loop pieces laid in one edit, and their tracks change spacing only past the platform ends.**

- The batch exists: `with_loops` splits all pieces, widens all parts and links them together. Its middle moves into `loops.rs`
  as one helper that both callers use.
- Nothing simpler works. Batching alone leaves the straight 40 m ramps and Middle Village. Smooth ramps alone still pinch the
  station's middle, because the first piece always meets a single.
- No offset matching is needed at Middle Village. `loop_tracks` lays the approach at 0 and 4 m. The double's ends are not laid
  by this edit, so `end_target` moves the approach's two tracks onto the double's +2/-2 m, and `end_eases` (in its current mode)
  holds that along the platform and closes in the run-out. The old plan's "match a plain-joint neighbour" step is dropped:
  `plain_joint_other` returns nothing at a node with a platform.
- Track rules: 0 rows added, 0 removed. Serves R89, R9, R13. R3 is not touched: it is about edits, and this is a conversion.
- Goals: none less true. Track 1 ("A placed track stays exactly where it is unless you edit that track or its own station") is the
  reason for the old-saves-only gate and for leaving converted saves alone.

## What changes

1. **`loops.rs`, new shared helper on `TrackWorld`** (plans in; splits, edges with their links merged in, parts and fresh ids
   out): the part of `with_loops` from the `loop_splits` loop to the merged `loop_link_ops`, moved as it is. It takes the `free` test
   `loop_edges` takes today.
2. **`wasm/stations.rs#with_loops`** keeps its sketch of the edit, its `wants_loop` filter and its return value, and calls the
   helper. Same ops in the same order.
3. **`loops.rs#lay_old_loops`**:
   - Group the plans: two plans are in one group when a node station that wants a loop stands between their pieces. An anchor's
     piece is a group of its own.
   - Per group: apply the splits, then the edges, each through `apply_rerouted` as now. If a line that ran can't, or either is
     refused, put the whole group back and release its ids; its stations keep the drawn loop, as today.
   - Read `ends_state`, set it to `PushFree` while loops are laid, and put it back before returning on every path. `settle_net`
     then still runs `store_missing_ends` for the rest of the old track.
   - Rates kept as now.
4. **`loops.rs`, Middle Village's shape, old saves only.** A second test used by `lay_old_loops` alone, true when `wants_loop` is, or when all of these hold:
   - the save has no stored ends yet (`ends_state` was `None` on entry);
   - the station has two platforms, is not one-track, and has exactly two ports on opposite sides;
   - one port is a two-way single (not a crossover or busway), the other a double;
   - station and both pieces are built alike with no planned track, so a blueprint double never causes free built track.

   `loop_plans` and `loop_stations` take the test as an argument, so live callers keep passing `wants_loop`.

`wants_loop` itself does not change. That matters: a 0.5 player who draws a single on from a double's end station makes exactly
Middle Village's shape, and it must not get a free loop at the next load.

## The live platform switch

`wasm/onetrack.rs#station_one_op` (the panel's switch to both platforms) and the station tool both go through `with_loops`. Their
result and price must not change: neither shows the fault, since they already batch and already use smooth ramps. Proof: the
existing `passloop_tests.rs` pass unedited, and one new test compares the switch's charge with `station_tracks_cost` before it.

## Saves already converted

**Decision: leave them.** `lay_old_loops` runs on every load, but both new parts act only while a save has no stored ends (level
below 73). Of the 40 held saves, 12 are below 73 (Korea, day-212, day-324, Polska, sandbox day-73, Helsinki 5, 6, 50, 75 and 77,
both New York day-1) and 28 are not touched.

- Repairing them would move placed track in a save nobody edited, against goal Track 1, and can't be undone once saved.
- Leaving them can be changed later. The shape stays recognisable: only the conversion writes straight ramps (`Shape::Linear` from
  `old_ramp`), and an edit that lays that end again replaces them. The later repair would be: at a two-platform node station
  where a double's two tracks are drawn at one point by straight ramps, drop those ramps, then lay the missing loop.
- What a player sees: stations converted before this update keep the pinch, Anita's converted save included. Opening the 0.4
  original again gives straight ones (T-7333 keeps the original).
- **The builder's first step, before any code:** count that shape in all 40 held saves and `new-york-2-converted.save`, as loaded on
  master, and put the count in the report. Expected: 3 stations in her converted save. The count is only for the later choice.

## Readers, from a search

| Thing | Owner | Readers |
|---|---|---|
| `wants_loop` | `loops.rs:56` | `loops.rs:300, 327, 521`; `wasm/stations.rs:971`; `wasm/passloop_tests.rs:49, 90, 128` |
| `loop_plans` | `loops.rs:320` | `loops.rs:525`; `wasm/stations.rs:972` |
| `loop_stations` | `loops.rs:299` | `loops.rs:546` |
| `loop_splits` | `loops.rs:477` | `loops.rs:532`; `wasm/stations.rs:975, 1783`; `addtrack.rs:633` |
| `loop_edges` | `loops.rs:501` | `loops.rs:546`; `wasm/stations.rs:985` |
| `loop_link_ops` | `loops.rs:372` | `loops.rs:568`; `wasm/stations.rs:989` |
| `with_loops` | `wasm/stations.rs:968` | `wasm/stations.rs:888` (station tool); `wasm/onetrack.rs:154` (platform switch) |
| `lay_old_loops` | `loops.rs:520` | `world/load.rs:140`; `overtake/tests.rs:375` |
| `ends_state` | `net.rs:1463` | `ends.rs:476`; `save/decode.rs:59`; `world/load.rs:222, 309` |

## Deletes

- `lay_old_loops`' one-piece-at-a-time widening, and its link pass after the loop (links are in each group's edges).
- The copy of the batch inside `with_loops`.
- From the old plan, not built: `convert_network` (the app and held-saves convert the frame before `load`, so it would do
  nothing), the `stationPinches` check, and every `pair_window` change (landing 2).

## What the player will see

Opening a 0.4 save, a station on two-way single track with a platform each way has straight track along its whole platforms, and
the tracks come together in a smooth curve past the platform ends. That includes a station where double track becomes single:
its single side gets a second track for half the platform plus the run-out, free (about 135 m on high speed, 125 m on rail), with
that track's normal upkeep. Lines keep their stops and routes.

Beyond her two pictures: **every** single-track station in a 0.4 save gets the straighter platform ends, not only pinched ones.

## Not asked for

None. Known gaps, both rare and as today: passing tracks laid from old saves (`lay_old_passing`) still use the straight 40 m
ramps; a save of level 18 or lower whose single only becomes two-way late in the load misses the Middle Village case.

## Edit time and derived state

- Edit time: load only. No new scan; the group's edits replace one edit pair per piece. `with_loops` does the same work as now.
- Derived state: none stored. `ends_state` is put back before `settle_net`.

## Production files

- `trainworld/sim/src/track/loops.rs#loop_stations#loop_plans#lay_old_loops` (and the new helper and old-save test)
- `trainworld/sim/src/track/wasm/stations.rs#with_loops`
- `trainworld/sim/src/track/wasm/mend_tests.rs#t7350_her_single_to_double_stations`
- `trainworld/docs/track-and-service.md` (the "passing loop" paragraph in "Station templates")
- `trainworld/docs/test-scenes.md` ("Her saves": the two New York saves)
- One changelog item, area track, fix: "0.4 saves: stations on single track open with straight platforms"

## Tests

New tests go in wasm/passloop_tests.rs, after its last test about old loops and not at the end of the file: T-7403 adds a test there and lands first (12-21).

- **Real saves** (ignored test, `artifacts/trainworld/scratch/t7350/fetched/`): load `new-york-2-0.4.save` at level 41. At 48th Av, Fresh
  Pond Road and Middle Village, both pieces are double and their tracks are 4 m apart at every 5 m along the 200 m platforms and
  meet one to one at the station. `L0` runs with the same stops. Load `new-york-2-converted.save` on master and here: same rail
  length, same track positions.
- **Synthetic** (from `single_run` and `drawn_loops`): a node station between two singles, drawn the same way and drawn opposite ways;
  a node station between a double and a single. Each loaded below level 73, asserting straight along the platforms. The
  double and single one loaded at the current level lays nothing.
- **Switch**: price and pieces as above.

If the opposite-ways case isn't straight along the platforms, stop and report rather than adding a side rule.

## Done command

    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7350_her_single_to_double_stations -- --ignored --nocapture
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
    node trainworld/checks/held-saves.mjs --landing --new trainworld/app/src/wasm/track
    node trainworld/checks/held-saves.mjs --new trainworld/app/src/wasm/track
    node trainworld/checks/gates.mjs --change fix

- The full held set is needed too: `--landing` runs 10 saves and leaves out day-324, sandbox day-73, Korea and Polska.
  T-7286 ran only `--landing`, so **run the full set on master first**; only failures master doesn't have count against this.
- Stop rule: a stopped line, lost rail or changed route that master doesn't have is reported, not pinned. The count
  `lay_old_loops` returns, now stations or pieces laid, must not be lower than master's on any of the 12 saves.
- The orchestrator adds `new-york-2-0.4.save` to the held saves after landing (a tree can't pin).

## Estimate and builder

75-95 minutes, Gemini Neon (T-6574, the same code, took about 70). Lands before T-7360, which reuses nothing from it but touches
the same load order.

VERDICT: simplest
