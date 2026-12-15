# T-6579 plan: passing tracks part from the line with one shape (rework task D)

Read-only plan, 12-15, on master 3584e6e65 (T-6576 landing 1 in) plus T-6577 and T-6634 as notes/T-6577-plan.md
writes them. Paths under `trainworld/sim/src/track/` unless they start with `trainworld/`. Rework:
artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md sections 2, 3 (D); diagnosis
notes/passing-tracks-shape-2026-12-14.md; reviews t6570-code.md, t6570-code2.md, t6571-code.md. Replaces T-6570.
Nothing was run. **One landing, Astra, about 75 min. Local**: passing.rs only, plus tests and docs.

## Model and invariant
**Passing tracks run the same reach past each platform end at every station: the longest of the turnback run
(`run_out`, R74), the stored curve's reach plus clearance, and the parting a new track 10 m out beside a platform edge
needs (`passing_parting`). That reach crosses plain joints (`passing_joint`) as if they weren't there, and the part
past the last joint crossed holds the whole parting. A junction, crossover end or track-count change inside the reach
refuses with `PassingHere`.** So the parting never bends to fit a joint, and the line's own rails are never touched: past
the station's curve no push lies where the passing tracks rejoin (fault 2 of the diagnosis can't happen).
- Two cases keep today's rule: a loose track end inside the reach ends the passing tracks there (nothing to part
  from); another station's platform or a slope at a cut inside the reach shortens it, whole metres, down to master's
  run (`run_out` or curve plus clearance), as `station_passing_windows` does today, else `PassingHere`. Both keep her
  12-14 "no new refusals" outside the branch and crossover exception.
- A node station (no anchor) takes the same reach on each of its pieces.
**Why nothing simpler works.** Stopping at the first joint is today's fault (the parting squeezed into what's left).
Running on with no rule for the last part repeats T-6571 finding 3 (a 20 m last piece bends under the least radius).
Refusing at every joint would refuse most stations; her exception names only branches and crossovers.

## Changes
1. **passing.rs**
   - New `passing_reach(net, n, e, l)`: the one length (today's `want`: `passing_run` max spread max `passing_parting`).
   - New `passing_stretch(net, n, reach)`: from the anchor's piece both ways, across nodes where `passing_joint` holds,
     to `half + reach` from the anchor's middle; a loose end stops it; any other node before the reach is
     `Err(PassingHere)`; the cut past the last joint crossed moves out to at least `passing_parting` past that joint.
     Returns the windows per piece (each `snap_window`ed), as `anchor_stretch` does today.
   - `station_passing_windows` anchor case: `passing_stretch(reach)`; only where `crowded` or a cut's `split_plan` fails,
     the existing whole-metre search down to `base` (now also judging splits), one clearance (0 m, T-6554's close-check
     rule). The `want > base` / `try_run(.., 1.0)` split goes. Node-station case: `passing_reach` per piece.
   - `passing_quote`: unchanged (it prices `passing_windows`; T-6554's copied-push price stays).
2. **Docs.** track-rules.md R74 code column adds `passing.rs` `passing_stretch`; a new row under it: "Passing tracks run
   the same reach past their platforms across plain joints, and a junction or crossover inside it refuses." (rule,
   `passing.rs` `passing_stretch`, the new tests). track-and-service.md passing paragraph: the cut runs "past its
   platforms by the turnback run, the curve plus clearance or the parting, whichever is longest, across plain joints";
   "a junction or end" becomes "a junction or crossover within that reach". wiki/read/station-upgrades.md, after "up to
   sixteen tracks": "Not where a junction or crossover is close past the platforms; lay your own there."

## Depends on
- T-6577 / T-6634: the station edit that adds the passing platforms is today a track-only change (`track_only_diff`:
  platforms gained on new tracks), so no re-solve runs. T-6634 replaces that test with `own_station_edit` after the
  edit; this plan assumes it still classes those platforms as track-only (its stop rule: suite equal to master). If it
  re-solves instead, "0 placed moved" needs T-6578's `spread_delta`; then this lands after T-6578.
- T-6606 (the 96 passing rows in edit_table_tests.rs): this lands after it and clears its rows held to T-6579 ("too
  close beside the platform", "made longer after", "branch near the platforms").

## Deletes
- The `want > base` branch with `try_run(want, 1.0)` and the 1.0 m clearance variant; `anchor_stretch`'s passing
  caller (`anchor_stretch` stays for loops.rs). About 25 lines out, 50 in.

## Readers (search of master 3584e6e65)
```
station_passing_windows  passing.rs:74 (owner) 49
passing_windows          passing.rs:48 (owner) 250 283
passing_run              passing.rs:23 (owner) 114 147
passing_parting          passing.rs:32 (owner) 115
passing_joint            passing.rs:166 (owner) 117 143
anchor_stretch           net/stations.rs:1543 (owner) passing.rs:90 117  loops.rs:191 229
spread_room              passing.rs:334 (owner) 282
passing_quote            passing.rs:243 (owner) wasm/upgrades.rs:132  overtake/tests.rs:512  spread_tests.rs:6301 6332 6362
passing_ops              passing.rs:281 (owner) 697 718  wasm/upgrades.rs:272  offset_tests.rs:2380  spread_tests.rs:6364
lay_old_passing / passing_batch  passing.rs:622 692 (owners)  world/load.rs:118
```
Owner after: the passing reach and stretch, `passing_reach` and `passing_stretch`.

## What the player will see
Add passing tracks lays the same shape at every station: a full spacing beside the whole platform, parting in the
room past it, across plain joints, and the line's own rails stay where they are. Where a junction or crossover lies
closer past the platforms than that room, the button is refused with its usual message, and players can lay their own
(her 12-14 exception). Next to another station, or with a slope at the cut, it still fits in less room, as now.
Old saves with passing tracks get them laid with this shape on load. Changelog (track, fix): "Passing tracks part from
the line with the same shape at every station and no longer squeeze in beside the platform near a joint". No new text;
the wiki sentence above.

## Not asked for
- Next to another station's platform the parting still shortens to fit (today's rule, kept for "no new refusals").
  Refuse there too, so every station gets one shape? I'd keep it as is.
- Idea: T-6195 (lay the crossovers locals need) gets simpler once the reach is fixed: the crossover's place is known.

## Edit time and derived state
`passing_stretch` walks at most the reach (about 80-230 m) per side, one node check per joint; the fallback search
is today's (about 7 steps), now with a `split_plan` per cut. Only on the button and its quote, never per edit. No
whole-world scan, no cache skipped. Derived state: none.

## Tests (wasm/offset_tests.rs beside the t6571 passing tests; fixtures: `t6571_passing_tracks_with_branch_keep_spacing_along_platform`'s
layout (`api_rich`, a double with a joint `dist` m past a 200 m platform), the diagnosis's rebuilt Paulstrasse
(tram, island, 80 m platform, plain joints 28 and 45 m past) laid with the tools; `snapshot_rails`, `assert_rails_kept`)
- **New, failing today**: tram and rail, side and island, plain joints 15, 30, 45 and 60 m past: laid; gap 4 m (10 m
  side) at every 5 m along the platform to 1 cm; every placed rail kept to 1 mm; no I5 link; the last part past a
  joint holds the parting (no curve under the kind's least radius).
- **New**: Paulstrasse rebuilt: the same three asserts.
- **New**: a branch (junction) 30 and 50 m past, and a crossover's end 30 m past: `PassingHere`; at 250 m past: laid
  as on a plain line.
- **New, from the T-6579 task's landing check**: island platforms used on both sides with a joint 30-37 m past: the
  line's own tracks' least speed (`track_limits`) equal to before the click. A 30 m piece a platform runs onto: no new
  track bends under its kind's least radius. If this second one still fails, it is `ramp_lens` (T-6571 finding 4): report it.
- **Changed on purpose** (her 12-14 exception): `t6571_passing_tracks_with_branch_keep_spacing_along_platform` (branch
  30 and 50 m past) now expects `PassingHere` and no change to the network.
- **Kept as written**: `t6554_passing_tracks_keep_old_rails_and_quote_equals_charge`,
  `t6554_passing_tracks_side_platform_close_neighbor_accepted`, `t6554_passing_window_half_m_from_neighbor_platform_accepted`,
  `t6276_a_line_turns_back_at_a_passing_station`, overtake/tests.rs:512's refusal, quote equals charge everywhere.
- **Edit table** (after T-6606): the 96 passing rows: 0 placed rails moved, 0 line rails apart, 0 too close beside a
  platform, 0 loose new ends. List every refused row with what lies in its reach; any refusal not at a junction or
  crossover: stop and report.
- **Old saves**: `node trainworld/checks/held-saves.mjs`, since `lay_old_passing` uses this rule on load: no held save
  may lay passing tracks at fewer stations than master in the same run. Any fewer: stop and report the stations.
- No Berlin rows: edits on old saves are out (CLAUDE.md, her 12-14). The orchestrator's game run may count her
  save's 20 stations (16 accept today) for information.
- **Stop rule**: any other expectation change: stop and report the test, expected, got.

## Done commands
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table_tests
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/held-saves.mjs
node trainworld/checks/gates.mjs --change fix
```
Budget: "Trip figures, sim"; no figure diff in the tree, no benchmarks.

## Production files
```
trainworld/sim/src/track/passing.rs#passing_reach#passing_stretch#station_passing_windows#passing_windows
trainworld/sim/src/track/wasm/offset_tests.rs#t6579_passing_tracks_part_past_plain_joints#t6579_paulstrasse_rebuilt#t6579_a_branch_or_crossover_close_past_refuses#t6579_the_line_keeps_its_speed#t6571_passing_tracks_with_branch_keep_spacing_along_platform
trainworld/sim/src/track/wasm/edit_table_tests.rs   (held marks of the passing rows)
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
trainworld/wiki/read/station-upgrades.md
```

## Goals, order, estimate
- T4: passing tracks part with one shape after this; still untrue: ramps while spread (T-6534), stops across street
  tram (T-6497), platforms per track (T-6492).
- After T-6577, T-6634 and T-6606. Runs beside T-6578 and beside T-6580 (no shared function with either).
- About 75 worker min (reach and stretch 25, fallback 10, tests 25, runs and held saves 15). Nearest: T-6571 121
  and T-6604 114 launch to land; the rework's estimate 75. Builder: Astra.

VERDICT: simplest

**Settled 12-15 (orchestrator 8, from the goals):** a passing-track station whose reach runs into another station's platform is refused (GOALS Track 4 allows refusing track that runs into a platform; shortening it would change what the player drew, against Track 6 and the precedence rule's player act first).
